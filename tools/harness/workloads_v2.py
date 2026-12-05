"""Workload families of the v2 run: the batches cut from the 250-unit selection
(inputs/expert_corpus_a100/top250/batches_v2.json). They are added to tools/harness/workloads.py's
FAMILIES at the end of that file; no family defined there is changed.

Same interface as workloads.py: per family a torch module (what XLA compiles, exported by
harness/export.py), inputs(shape, kind, seed), ref64 (float64 oracle on the CPU), out_spec(shape),
check(outs, refs, inp, extra), arg_names, optional extra (the torch same-dtype error that the
FlashAttention tolerance rule needs, computed on the GPU at case creation).

Why new families: the v1 contracts fix one dtype and one head size (fp16, D = 128, non-causal), while
the v2 batch-1 units are FlashAttention-2/3 instantiations for head sizes 32 to 256, fp16 and bf16,
causal or not, with softcap, grouped-query heads, a paged or slotted KV cache and split-KV. Each
unit's workload sets exactly those parameters, so the unit's own kernel is the one the expert side
runs (inputs/expert_corpus_a100/top250/round_workloads_v2.json maps units to workloads).

Attention conventions of every v2 attention family (all sides, the oracle included):
- tensors [B, H, S, D] in the contract; the scale is 1/sqrt(D);
- grouped-query heads: query head h reads key/value head h // (Hq / Hkv);
- causal masks are aligned to the bottom right (FlashAttention's rule when Sq != Sk): query row i
  sees key j iff j <= i + Sk - Sq;
- softcap c > 0: logits s become c * tanh(s / c) before the mask and the softmax;
- the module is the reference composition (harness/export.py, SDPAReference): logits in the input
  dtype, rounded once, softmax in f32, probabilities rounded to the input dtype, then @ v.
"""
import math

import torch

from harness import workloads as W

DEV = W.DEV
LOWP = {"f16": torch.float16, "bf16": torch.bfloat16}


# ---------------------------------------------------------------- attention (batch B1)
def repeat_kv(x, g):
    """[B, Hkv, S, D] -> [B, Hkv * g, S, D]: the expand + reshape that model code uses for grouped-query attention."""
    if g == 1:
        return x
    B, H, S, D = x.shape
    return x[:, :, None, :, :].expand(B, H, g, S, D).reshape(B, H * g, S, D)


def causal_keep(Sq, Sk, device):
    i = torch.arange(Sq, device=device)[:, None]
    j = torch.arange(Sk, device=device)[None, :]
    return j <= i + (Sk - Sq)


def attn_compose(q, k, v, causal, softcap, key_keep=None):
    """o = softmax(mask(cap((q / sqrt(D)) @ k^T))) @ v with GQA, in the input dtype except the f32 softmax.
    key_keep: optional [B, 1, 1, Sk] boolean mask of valid keys (variable-length batches)."""
    g = q.shape[1] // k.shape[1]
    k, v = repeat_kv(k, g), repeat_kv(v, g)
    s = torch.matmul(q / math.sqrt(q.shape[-1]), k.transpose(-1, -2))
    if softcap:
        s = torch.tanh(s / softcap) * softcap
    s = s.float()
    if causal:
        s = s.masked_fill(~causal_keep(q.shape[2], k.shape[2], s.device), float("-inf"))
    if key_keep is not None:
        s = s.masked_fill(~key_keep, float("-inf"))
    return torch.matmul(torch.softmax(s, dim=-1).to(v.dtype), v)


def attn_lowp_ref(q, k, v, causal, softcap, key_keep=None):
    """FlashAttention's attention_ref(upcast=False) for the tolerance rule: everything in the input dtype
    (torch's softmax computes in f32 inside and returns the input dtype)."""
    g = q.shape[1] // k.shape[1]
    k, v = repeat_kv(k, g), repeat_kv(v, g)
    s = torch.matmul(q / math.sqrt(q.shape[-1]), k.transpose(-1, -2))
    if softcap:
        s = torch.tanh(s / softcap) * softcap
    if causal:
        s = s.masked_fill(~causal_keep(q.shape[2], k.shape[2], s.device), float("-inf"))
    if key_keep is not None:
        s = s.masked_fill(~key_keep, float("-inf"))
    return torch.matmul(torch.softmax(s, dim=-1).to(v.dtype), v)


def attn64(q, k, v, causal, softcap, lens=None, qblk=512):
    """float64 on the CPU, one (batch, head) at a time, query blocks of <= qblk rows."""
    B, Hq, Sq, D = q.shape
    Hkv, Sk = k.shape[1], k.shape[2]
    g = Hq // Hkv
    o = torch.zeros(B, Hq, Sq, D, dtype=torch.float64)
    sc = 1.0 / math.sqrt(D)
    for b in range(B):
        nk = Sk if lens is None else int(lens[b])
        nq = Sq if lens is None else int(lens[b])
        for h in range(Hq):
            kk = k[b, h // g, :nk].double()
            vv = v[b, h // g, :nk].double()
            for i in range(0, nq, qblk):
                qq = q[b, h, i:min(i + qblk, nq)].double()
                s = qq @ kk.t() * sc
                if softcap:
                    s = torch.tanh(s / softcap) * softcap
                if causal:
                    rows = torch.arange(i, i + qq.shape[0])[:, None]
                    s = s.masked_fill(torch.arange(nk)[None, :] > rows + (nk - nq), float("-inf"))
                o[b, h, i:i + qq.shape[0]] = torch.softmax(s, dim=-1) @ vv
    return o


def _qkv(B, Hq, Hkv, Sq, Sk, D, kind, g, dtype):
    q = torch.randn(B, Hq, Sq, D, generator=g)
    k = torch.randn(B, Hkv, Sk, D, generator=g)
    v = torch.randn(B, Hkv, Sk, D, generator=g)
    if kind == "scaled":
        q = q * 100.0
    return q.to(dtype), k.to(dtype), v.to(dtype)


def lowp_extra(fn):
    """extra(inp, refs): the error of the same-dtype torch reference against the oracle (on DEV, one batch
    element at a time), for the FlashAttention rule max|out - ref64| <= 2 * that error + 1e-5."""
    def extra(inp, refs):
        err = 0.0
        for b in range(inp[0].shape[0]):
            o = fn([t[b:b + 1].to(DEV) for t in inp], b).double().cpu()
            err = max(err, float((o - refs[0][b:b + 1]).abs().max()))
        return dict(torch_fp16_max_abs_err=[err])
    return extra


# --- v2a_prefill_<dt>: [B, Hq, Hkv, S, D, causal, softcap]; q [B,Hq,S,D], k, v [B,Hkv,S,D] -> o [B,Hq,S,D]
class PrefillModule(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.causal, self.softcap = bool(shape[5]), float(shape[6])

    def forward(self, q, k, v):
        return attn_compose(q, k, v, self.causal, self.softcap)


def prefill_inputs(dt):
    def f(shape, kind, seed):
        B, Hq, Hkv, S, D = shape[:5]
        return list(_qkv(B, Hq, Hkv, S, S, D, kind, torch.Generator().manual_seed(seed), LOWP[dt]))
    return f


def prefill_family(dt):
    return dict(module=PrefillModule, module_takes_shape=True, inputs=prefill_inputs(dt),
                ref64=lambda inp, s: [attn64(*inp[:3], bool(s[5]), float(s[6]))], ref_takes_shape=True,
                extra=lambda inp, refs, s: lowp_extra(lambda t, b: attn_lowp_ref(*t, bool(s[5]), float(s[6])))(inp, refs),
                extra_takes_shape=True, check=W.fa_rule_check, arg_names=["q", "k", "v"],
                out_spec=lambda s: [([s[0], s[1], s[3], s[4]], LOWP[dt])])


# --- v2a_dec_<dt>: decode over a slotted KV cache, [B, Hq, Hkv, Sq, Sk, D, causal, softcap, Bc]:
# q [B,Hq,Sq,D], k_cache, v_cache [Bc,Hkv,Sk,D], slot [B] int32 (the cache row of each sequence) -> o [B,Hq,Sq,D].
# The new tokens' keys are already in the cache (Sq <= Sk); causal is bottom-right aligned.
class DecModule(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.causal, self.softcap = bool(shape[6]), float(shape[7])

    def forward(self, q, k_cache, v_cache, slot):
        idx = slot.long()
        return attn_compose(q, k_cache[idx], v_cache[idx], self.causal, self.softcap)


def dec_inputs(dt):
    def f(shape, kind, seed):
        B, Hq, Hkv, Sq, Sk, D, _, _, Bc = shape
        g = torch.Generator().manual_seed(seed)
        q, kc, vc = _qkv(Bc, Hq, Hkv, Sq, Sk, D, kind, g, LOWP[dt])
        slot = torch.randperm(Bc, generator=g)[:B].to(torch.int32)
        return [q[:B].contiguous(), kc, vc, slot]
    return f


def dec_gather(inp):
    q, kc, vc, slot = inp
    idx = slot.long().cpu()
    return q, kc[idx], vc[idx]


def dec_family(dt):
    return dict(module=DecModule, module_takes_shape=True, inputs=dec_inputs(dt),
                ref64=lambda inp, s: [attn64(*dec_gather(inp), bool(s[6]), float(s[7]))], ref_takes_shape=True,
                extra=lambda inp, refs, s: lowp_extra(lambda t, b: attn_lowp_ref(t[0], *[x.to(DEV) for x in dec_gather(
                    [inp[0][b:b + 1], inp[1], inp[2], inp[3][b:b + 1]])[1:]], bool(s[6]), float(s[7])))(inp, refs),
                extra_takes_shape=True, check=W.fa_rule_check, arg_names=["q", "k_cache", "v_cache", "slot"],
                out_spec=lambda s: [([s[0], s[1], s[3], s[5]], LOWP[dt])])


# --- v2a_paged_<dt>: paged KV cache, [B, Hq, Hkv, Sq, Sk, D, causal, softcap, page]:
# q [B,Hq,Sq,D], k_pages, v_pages [P, page, Hkv, D] (the cache layout of paged serving systems), page_table
# [B, Sk/page] int32 (a random permutation of the P = B*Sk/page pages) -> o [B,Hq,Sq,D]; every page is full.
class PagedModule(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.causal, self.softcap = bool(shape[6]), float(shape[7])

    def forward(self, q, k_pages, v_pages, page_table):
        idx = page_table.long()
        B, npp = idx.shape
        P, page, Hkv, D = k_pages.shape
        k = k_pages[idx].reshape(B, npp * page, Hkv, D).transpose(1, 2)
        v = v_pages[idx].reshape(B, npp * page, Hkv, D).transpose(1, 2)
        return attn_compose(q, k, v, self.causal, self.softcap)


def paged_inputs(dt):
    def f(shape, kind, seed):
        B, Hq, Hkv, Sq, Sk, D, _, _, page = shape
        if Sk % page:
            raise ValueError("Sk must be a multiple of the page size")
        g = torch.Generator().manual_seed(seed)
        q, k, v = _qkv(B, Hq, Hkv, Sq, Sk, D, kind, g, LOWP[dt])
        npp = Sk // page
        P = B * npp
        perm = torch.randperm(P, generator=g)
        table = perm.reshape(B, npp).to(torch.int32)
        kp = torch.empty(P, page, Hkv, D, dtype=k.dtype)
        vp = torch.empty(P, page, Hkv, D, dtype=v.dtype)
        kb = k.transpose(1, 2).reshape(B, npp, page, Hkv, D)
        vb = v.transpose(1, 2).reshape(B, npp, page, Hkv, D)
        kp[perm] = kb.reshape(P, page, Hkv, D)
        vp[perm] = vb.reshape(P, page, Hkv, D)
        return [q, kp, vp, table]
    return f


def paged_logical(inp):
    q, kp, vp, table = inp
    idx = table.long().cpu()
    B, npp = idx.shape
    P, page, Hkv, D = kp.shape
    k = kp.cpu()[idx].reshape(B, npp * page, Hkv, D).transpose(1, 2)
    v = vp.cpu()[idx].reshape(B, npp * page, Hkv, D).transpose(1, 2)
    return q, k, v


def paged_family(dt):
    return dict(module=PagedModule, module_takes_shape=True, inputs=paged_inputs(dt),
                ref64=lambda inp, s: [attn64(*paged_logical(inp), bool(s[6]), float(s[7]))], ref_takes_shape=True,
                extra=lambda inp, refs, s: lowp_extra(lambda t, b: attn_lowp_ref(
                    t[0], *[x[b:b + 1].to(DEV) for x in paged_logical([inp[0], inp[1], inp[2], inp[3]])[1:]], bool(s[6]), float(s[7])))(
                    inp, refs), extra_takes_shape=True, check=W.fa_rule_check, arg_names=["q", "k_pages", "v_pages", "page_table"],
                out_spec=lambda s: [([s[0], s[1], s[3], s[5]], LOWP[dt])])


# --- v2a_varlen_f16: a batch of sequences of different lengths, padded: [B, H, Smax, D, causal]:
# q, k, v [B,H,Smax,D] fp16, lens [B] int32 (drawn from the seed, each in [Smax/4, Smax], the first is Smax) ->
# o [B,H,Smax,D] fp16 with the rows of each sequence beyond its length set to zero. Keys beyond a length are masked.
class VarlenModule(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.causal = bool(shape[4])

    def forward(self, q, k, v, lens):
        S = q.shape[2]
        pos = torch.arange(S, device=q.device)
        valid = pos[None, :] < lens[:, None].long()            # [B, S]
        o = attn_compose(q, k, v, self.causal, 0.0, key_keep=valid[:, None, None, :])
        return o * valid[:, None, :, None].to(o.dtype)


def varlen_inputs(shape, kind, seed):
    B, H, S, D, _ = shape
    g = torch.Generator().manual_seed(seed)
    q, k, v = _qkv(B, H, H, S, S, D, kind, g, torch.float16)
    lens = torch.randint(max(1, S // 4), S + 1, (B,), generator=g)
    lens[0] = S
    return [q, k, v, lens.to(torch.int32)]


def varlen_ref64(inp, s):
    q, k, v, lens = inp
    o = attn64(q, k, v, bool(s[4]), 0.0, lens=lens)
    return [o]


def varlen_extra(inp, refs, s):
    q, k, v, lens = inp
    err = 0.0
    for b in range(q.shape[0]):
        n = int(lens[b])
        o = attn_lowp_ref(q[b:b + 1, :, :n].to(DEV), k[b:b + 1, :, :n].to(DEV), v[b:b + 1, :, :n].to(DEV), bool(s[4]), 0.0)
        err = max(err, float((o.double().cpu() - refs[0][b:b + 1, :, :n]).abs().max()))
    return dict(torch_fp16_max_abs_err=[err])


FAMILIES_V2 = {}
for _dt in ("f16", "bf16"):
    FAMILIES_V2[f"v2a_prefill_{_dt}"] = prefill_family(_dt)
    FAMILIES_V2[f"v2a_dec_{_dt}"] = dec_family(_dt)
    FAMILIES_V2[f"v2a_paged_{_dt}"] = paged_family(_dt)
FAMILIES_V2["v2a_varlen_f16"] = dict(module=VarlenModule, module_takes_shape=True, inputs=varlen_inputs, ref64=varlen_ref64,
                                     ref_takes_shape=True, extra=varlen_extra, extra_takes_shape=True, check=W.fa_rule_check,
                                     arg_names=["q", "k", "v", "lens"], out_spec=lambda s: [([s[0], s[1], s[2], s[3]], torch.float16)])


# ---------------------------------------------------------------- transformer-block fusions (batch B1)
def _randn(shape, g, scale=1.0, dtype=torch.float16):
    return (torch.randn(*shape, generator=g) * scale).to(dtype)


def lowp_extra_fn(torch_fn):
    """extra(inp, refs): error of the same-dtype torch composition on DEV against the oracle (FlashAttention-style rule)."""
    def extra(inp, refs):
        o = torch_fn(*[t.to(DEV) for t in inp])
        return dict(torch_fp16_max_abs_err=[float((o.double().cpu() - refs[0]).abs().max())])
    return extra


# --- v2_swiglu_bf16 (CUTLASS example 45, dual GEMM): [M, N, K]; x [M,K], w0 [N,K], b0 [N], w1 [N,K], b1 [N] bf16
#     -> y [M,N] bf16 = silu(x @ w0^T + b0) * (x @ w1^T + b1)   (the gated MLP of current LLMs)
def swiglu(x, w0, b0, w1, b1):
    return torch.nn.functional.silu(torch.nn.functional.linear(x, w0, b0)) * torch.nn.functional.linear(x, w1, b1)


class SwigluModule(torch.nn.Module):
    def forward(self, x, w0, b0, w1, b1):
        return swiglu(x, w0, b0, w1, b1)


def swiglu_inputs(shape, kind, seed):
    M, N, K = shape
    g = torch.Generator().manual_seed(seed)
    x = _randn((M, K), g, 100.0 if kind == "scaled" else 1.0, torch.bfloat16)
    return [x, _randn((N, K), g, K ** -0.5, torch.bfloat16), _randn((N,), g, 1.0, torch.bfloat16),
            _randn((N, K), g, K ** -0.5, torch.bfloat16), _randn((N,), g, 1.0, torch.bfloat16)]


def swiglu64(inp):
    x, w0, b0, w1, b1 = (t.double() for t in inp)
    a = x @ w0.t() + b0
    return [a * torch.sigmoid(a) * (x @ w1.t() + b1)]


# --- v2_ln_gemm_f16 (CUTLASS example 37, GEMM + LayerNorm + GEMM): [T, H, F]; x [T,H], w0 [H,H], gamma [H], beta [H],
#     w1 [F,H] fp16 -> y [T,F] fp16 = LayerNorm(x @ w0^T; gamma, beta, eps 1e-6) @ w1^T   (a transformer block's
#     projection, LayerNorm and FFN up-projection; eps is the example's, gemm_with_layernorm.h:226-228)
def ln_gemm(x, w0, gamma, beta, w1):
    y0 = torch.nn.functional.linear(x, w0)
    n = torch.nn.functional.layer_norm(y0.float(), (y0.shape[-1],), gamma.float(), beta.float(), eps=1e-6).to(x.dtype)
    return torch.nn.functional.linear(n, w1)


class LnGemmModule(torch.nn.Module):
    def forward(self, x, w0, gamma, beta, w1):
        return ln_gemm(x, w0, gamma, beta, w1)


def ln_gemm_inputs(shape, kind, seed):
    T, H, F = shape
    g = torch.Generator().manual_seed(seed)
    x = _randn((T, H), g, 100.0 if kind == "scaled" else 1.0)
    return [x, _randn((H, H), g, H ** -0.5), (1.0 + 0.1 * torch.randn(H, generator=g)).half(), (0.1 * torch.randn(H, generator=g)).half(),
            _randn((F, H), g, H ** -0.5)]


def ln_gemm64(inp):
    x, w0, gamma, beta, w1 = (t.double() for t in inp)
    y0 = x @ w0.t()
    mu = y0.mean(-1, keepdim=True)
    var = ((y0 - mu) ** 2).mean(-1, keepdim=True)
    return [((y0 - mu) / torch.sqrt(var + 1e-6) * gamma + beta) @ w1.t()]


# --- v2_bmm_merge_f16 (CUTLASS example 39, batched GEMM with permuted output, Tensor4DPermuteBMM0213):
#     [Bt, H, M, N, K]; a [Bt*H, M, K], b [Bt*H, K, N] fp16 -> d [Bt, M, H, N] fp16 = (a @ b) viewed [Bt, H, M, N],
#     permuted to [Bt, M, H, N]  (attention's P @ V with the heads merged back into the token rows)
class BmmMergeModule(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.shape = shape

    def forward(self, a, b):
        Bt, H, M, N, K = self.shape
        return torch.matmul(a, b).reshape(Bt, H, M, N).transpose(1, 2).contiguous()


def bmm_merge_inputs(shape, kind, seed):
    Bt, H, M, N, K = shape
    g = torch.Generator().manual_seed(seed)
    return [_randn((Bt * H, M, K), g, 100.0 if kind == "scaled" else 1.0), _randn((Bt * H, K, N), g, K ** -0.5)]


def bmm_merge64(inp, shape):
    Bt, H, M, N, K = shape
    return [(inp[0].double() @ inp[1].double()).reshape(Bt, H, M, N).transpose(1, 2).contiguous()]


# --- v2_gather_gemm_f16 (CUTLASS example 36, gather + GEMM + scatter in one kernel): [N, K, M, I];
#     x [N,K] fp16, w [K,M] fp16, c [N,M] f32, idx [I] int32 (distinct rows) -> d [N,M] f32 with
#     d[idx] = x[idx] @ w + c[idx] (f32 accumulate) and d = 0 elsewhere   (the example's beta = 1 and its zeroed D,
#     gather_scatter_fusion.cu:331-332, 375-388; the token-routing pattern of mixture-of-experts layers)
class GatherGemmModule(torch.nn.Module):
    def forward(self, x, w, c, idx):
        i = idx.long()
        y = torch.matmul(x[i].float(), w.float()) + c[i]
        return torch.zeros_like(c).index_copy(0, i, y)


def gather_gemm_inputs(shape, kind, seed):
    N, K, M, I = shape
    g = torch.Generator().manual_seed(seed)
    x = _randn((N, K), g, 100.0 if kind == "scaled" else 1.0)
    idx = torch.randperm(N, generator=g)[:I].to(torch.int32)
    return [x, _randn((K, M), g, K ** -0.5), torch.randn(N, M, generator=g), idx]


def gather_gemm64(inp):
    x, w, c, idx = inp
    i = idx.long()
    d = torch.zeros(c.shape, dtype=torch.float64)
    d[i] = x[i].double() @ w.double() + c[i].double()
    return [d]


def gather_gemm_torch(x, w, c, idx):
    i = idx.long()
    y = torch.matmul(x[i].float(), w.float()) + c[i]
    return torch.zeros_like(c).index_copy(0, i, y)


# ---------------------------------------------------------------- attention backward (batch B2)
# --- v2b_bwd_<dt>: [B, Hq, Hkv, S, D, causal, softcap]; q [B,Hq,S,D], k, v [B,Hkv,S,D], do [B,Hq,S,D] ->
#     dq [B,Hq,S,D], dk, dv [B,Hkv,S,D] (the gradients of o = attention(q, k, v) against do; grouped-query heads sum their
#     gradients into their key/value head). The forward is recomputed from q, k, v inside every side, as a training step
#     that does not keep the probabilities does: the module is the backward of the reference composition, op by op
#     (v1's fam20, Amendment 3 A3.2, extended with grouped-query heads, the bottom-right causal mask and softcap):
#       s = cap((q / sqrt(D)) @ k^T) in the input dtype; p = softmax(mask(s)) in f32; dv = p.to(dtype)^T @ do;
#       dp = (do @ v^T) in f32; ds = p * (dp - rowsum(dp * p)), times 1 - tanh^2 under softcap, rounded to the input dtype;
#       dq = ds @ k / sqrt(D); dk = ds^T @ q / sqrt(D).
def attn_bwd_compose(q, k, v, do, causal, softcap):
    g = q.shape[1] // k.shape[1]
    ke, ve = repeat_kv(k, g), repeat_kv(v, g)
    sc = 1.0 / math.sqrt(q.shape[-1])
    s = torch.matmul(q * sc, ke.transpose(-1, -2))
    t = None
    if softcap:
        t = torch.tanh(s / softcap)
        s = t * softcap
    s = s.float()
    if causal:
        s = s.masked_fill(~causal_keep(q.shape[2], k.shape[2], s.device), float("-inf"))
    p = torch.softmax(s, dim=-1)
    dv = torch.matmul(p.to(q.dtype).transpose(-1, -2), do)
    dp = torch.matmul(do, ve.transpose(-1, -2)).float()
    ds = p * (dp - (dp * p).sum(dim=-1, keepdim=True))
    if softcap:
        ds = ds * (1.0 - t.float() * t.float())
    ds = ds.to(q.dtype)
    dq = torch.matmul(ds, ke) * sc
    dk = torch.matmul(ds.transpose(-1, -2), q) * sc
    if g > 1:
        B, Hq, S, D = dk.shape
        dk = dk.reshape(B, Hq // g, g, S, D).sum(2)
        dv = dv.reshape(B, Hq // g, g, S, D).sum(2)
    return dq, dk, dv


class AttnBwdV2Module(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.causal, self.softcap = bool(shape[5]), float(shape[6])

    def forward(self, q, k, v, do):
        return attn_bwd_compose(q, k, v, do, self.causal, self.softcap)


def attn_bwd64(q, k, v, do, causal, softcap):
    """float64 on the CPU, one (batch, query head) at a time over the whole sequence; the exact gradients."""
    B, Hq, S, D = q.shape
    Hkv = k.shape[1]
    g = Hq // Hkv
    sc = 1.0 / math.sqrt(D)
    dq = torch.zeros(B, Hq, S, D, dtype=torch.float64)
    dk = torch.zeros(B, Hkv, S, D, dtype=torch.float64)
    dv = torch.zeros(B, Hkv, S, D, dtype=torch.float64)
    keep = causal_keep(S, S, "cpu") if causal else None
    for b in range(B):
        for h in range(Hq):
            qq, kk, vv, dd = q[b, h].double(), k[b, h // g].double(), v[b, h // g].double(), do[b, h].double()
            s = qq @ kk.t() * sc
            t = None
            if softcap:
                t = torch.tanh(s / softcap)
                s = t * softcap
            if causal:
                s = s.masked_fill(~keep, float("-inf"))
            p = torch.softmax(s, dim=-1)
            dv[b, h // g] += p.t() @ dd
            dp = dd @ vv.t()
            ds = p * (dp - (dp * p).sum(-1, keepdim=True))
            if softcap:
                ds = ds * (1.0 - t * t)
            dq[b, h] = ds @ kk * sc
            dk[b, h // g] += ds.t() @ qq * sc
    return [dq, dk, dv]


def attn_bwd_lowp_ref(q, k, v, do, causal, softcap):
    """FlashAttention's test reference for gradients: torch.autograd through attention_ref(upcast=False), the same-dtype
    forward (attn_lowp_ref), on the GPU."""
    qg, kg, vg = (t.clone().requires_grad_(True) for t in (q, k, v))
    o = attn_lowp_ref(qg, kg, vg, causal, softcap)
    return torch.autograd.grad(o, (qg, kg, vg), do)


def bwd_inputs(dt):
    def f(shape, kind, seed):
        B, Hq, Hkv, S, D = shape[:5]
        gen = torch.Generator().manual_seed(seed)
        q, k, v = _qkv(B, Hq, Hkv, S, S, D, kind, gen, LOWP[dt])
        do = torch.randn(B, Hq, S, D, generator=gen).to(LOWP[dt])
        return [q, k, v, do]
    return f


def bwd_extra(inp, refs, s):
    """Per output, the error of the same-dtype torch gradients against the oracle (one batch element at a time)."""
    errs = [0.0, 0.0, 0.0]
    for b in range(inp[0].shape[0]):
        gs = attn_bwd_lowp_ref(*[t[b:b + 1].to(DEV) for t in inp], bool(s[5]), float(s[6]))
        for i, gr in enumerate(gs):
            errs[i] = max(errs[i], float((gr.double().cpu() - refs[i][b:b + 1]).abs().max()))
    return dict(torch_fp16_max_abs_err=errs)


def bwd_family(dt):
    return dict(module=AttnBwdV2Module, module_takes_shape=True, inputs=bwd_inputs(dt),
                ref64=lambda inp, s: attn_bwd64(*inp, bool(s[5]), float(s[6])), ref_takes_shape=True,
                extra=bwd_extra, extra_takes_shape=True, check=W.fa_rule_check, arg_names=["q", "k", "v", "do"],
                out_spec=lambda s: [([s[0], s[1], s[3], s[4]], LOWP[dt]), ([s[0], s[2], s[3], s[4]], LOWP[dt]),
                                    ([s[0], s[2], s[3], s[4]], LOWP[dt])])


for _dt in ("f16", "bf16"):
    FAMILIES_V2[f"v2b_bwd_{_dt}"] = bwd_family(_dt)


# ---------------------------------------------------------------- convolution gradients (batch B2)
# --- v2c_<op><nd>d_<dt>, op dgrad or wgrad, nd 2 or 3; channels-last tensors as the CUTLASS units use them:
#     2-D shape [N, H, W, C, K, R, S, stride, pad], 3-D shape [N, D, H, W, C, K, T, R, S, stride, pad]; dilation 1, cross-correlation;
#     the forward convolution is y[N, out..., K] = conv(x[N, in..., C], w[K, filt..., C]) with out = (in + 2 pad - filt) // stride + 1.
#     dgrad: dy [N, out..., K], w [K, filt..., C] -> dx [N, in..., C]   (the data gradient)
#     wgrad: dy [N, out..., K], x [N, in..., C]  -> dw [K, filt..., C]  (the weight gradient)
#     dt: f16 (fp16 in and out), f16f32 (fp16 in, f32 out), f32 (f32 in and out).
# The module writes each gradient as the convolution that computes it, in the input dtype (a mixed-precision model's fp16 math;
# the library accumulates in f32), the f16f32 result widened afterwards: dgrad = conv_transpose(dy, w) with the output padding that
# restores the input size; wgrad = conv(x with channels as batch, dy with batch as channels, dilation = stride), cropped to the
# filter size. The oracle is torch.nn.grad.conv{2,3}d_{input,weight} in float64 on the CPU (a different formulation).
CONV_DT = {"f16": (torch.float16, torch.float16), "f16f32": (torch.float16, torch.float32), "f32": (torch.float32, torch.float32)}


def conv_geom(shape, nd):
    if nd == 2:
        N, H, W, C, K, R, S, st, pd = shape
        sp, fl = (H, W), (R, S)
    else:
        N, D, H, W, C, K, T, R, S, st, pd = shape
        sp, fl = (D, H, W), (T, R, S)
    out = tuple((x + 2 * pd - f) // st + 1 for x, f in zip(sp, fl))
    return N, sp, C, K, fl, st, pd, out


def _cf(t, nd):  # channels-last -> channels-first
    return t.permute(0, nd + 1, *range(1, nd + 1))


def _cl(t, nd):  # channels-first -> channels-last
    return t.permute(0, *range(2, nd + 2), 1)


def conv_dgrad(dy, w, shape, nd):
    N, sp, C, K, fl, st, pd, out = conv_geom(shape, nd)
    opad = tuple(x - ((o - 1) * st - 2 * pd + f) for x, o, f in zip(sp, out, fl))
    f = torch.nn.functional.conv_transpose2d if nd == 2 else torch.nn.functional.conv_transpose3d
    return _cl(f(_cf(dy, nd), _cf(w, nd), stride=st, padding=pd, output_padding=opad), nd)


def conv_wgrad(dy, x, shape, nd):
    N, sp, C, K, fl, st, pd, out = conv_geom(shape, nd)
    f = torch.nn.functional.conv2d if nd == 2 else torch.nn.functional.conv3d
    r = f(_cf(x, nd).transpose(0, 1), _cf(dy, nd).transpose(0, 1), padding=pd, dilation=st)   # [C, K, filt'...]
    r = r[(slice(None), slice(None)) + tuple(slice(0, k) for k in fl)]
    return r.permute(1, *range(2, nd + 2), 0)                                                  # [K, filt..., C]


class ConvGradModule(torch.nn.Module):
    def __init__(self, shape, op, nd, odt):
        super().__init__()
        self.shape, self.op, self.nd, self.odt = list(shape), op, nd, odt

    def forward(self, dy, b):
        y = (conv_dgrad if self.op == "dgrad" else conv_wgrad)(dy, b, self.shape, self.nd)
        return y.contiguous().to(self.odt)


def conv_inputs(op, nd, dt):
    idt = CONV_DT[dt][0]

    def f(shape, kind, seed):
        N, sp, C, K, fl, st, pd, out = conv_geom(shape, nd)
        g = torch.Generator().manual_seed(seed)
        nfl = math.prod(fl)
        if op == "dgrad":
            dy = torch.randn(N, *out, K, generator=g)
            w = torch.randn(K, *fl, C, generator=g) * (K * nfl) ** -0.5
            if kind == "scaled":
                dy = dy * 100.0
            return [dy.to(idt), w.to(idt)]
        dy = torch.randn(N, *out, K, generator=g) * (N * math.prod(out)) ** -0.5
        x = torch.randn(N, *sp, C, generator=g)
        if kind == "scaled":
            x = x * 100.0
        return [dy.to(idt), x.to(idt)]
    return f


def conv_ref64(op, nd):
    def ref(inp, shape):
        N, sp, C, K, fl, st, pd, out = conv_geom(shape, nd)
        dy = _cf(inp[0].double(), nd)
        G = torch.nn.grad
        if op == "dgrad":
            w = _cf(inp[1].double(), nd)
            fn = G.conv2d_input if nd == 2 else G.conv3d_input
            return [_cl(fn((N, C, *sp), w, dy, stride=st, padding=pd), nd).contiguous()]
        x = _cf(inp[1].double(), nd)
        fn = G.conv2d_weight if nd == 2 else G.conv3d_weight
        return [_cl(fn(x, (K, C, *fl), dy, stride=st, padding=pd), nd).contiguous()]
    return ref


def conv_family(op, nd, dt):
    odt = CONV_DT[dt][1]

    def extra(inp, refs, shape):
        o = ConvGradModule(shape, op, nd, odt)(*[t.to(DEV) for t in inp])   # torch's own kernels (cuDNN; its TF32 default for f32)
        return dict(torch_fp16_max_abs_err=[float((o.double().cpu() - refs[0]).abs().max())])

    def out_spec(s):
        N, sp, C, K, fl, st, pd, out = conv_geom(s, nd)
        return [([N, *sp, C] if op == "dgrad" else [K, *fl, C], odt)]

    return dict(module=lambda shape: ConvGradModule(shape, op, nd, odt), module_takes_shape=True, inputs=conv_inputs(op, nd, dt),
                ref64=conv_ref64(op, nd), ref_takes_shape=True, extra=extra, extra_takes_shape=True, check=W.fa_rule_check,
                arg_names=["dy", "w" if op == "dgrad" else "x"], out_spec=out_spec)


for _op in ("dgrad", "wgrad"):
    for _nd in (2, 3):
        for _dt in ("f16", "f16f32", "f32"):
            if _nd == 3 and _dt == "f16":
                continue
            FAMILIES_V2[f"v2c_{_op}{_nd}d_{_dt}"] = conv_family(_op, _nd, _dt)


FAMILIES_V2.update({
    "v2_swiglu_bf16": dict(module=SwigluModule, inputs=swiglu_inputs, ref64=swiglu64, extra=lowp_extra_fn(swiglu), check=W.fa_rule_check,
                           arg_names=["x", "w0", "b0", "w1", "b1"], out_spec=lambda s: [([s[0], s[1]], torch.bfloat16)]),
    "v2_ln_gemm_f16": dict(module=LnGemmModule, inputs=ln_gemm_inputs, ref64=ln_gemm64, extra=lowp_extra_fn(ln_gemm), check=W.fa_rule_check,
                           arg_names=["x", "w0", "gamma", "beta", "w1"], out_spec=lambda s: [([s[0], s[2]], torch.float16)]),
    "v2_bmm_merge_f16": dict(module=BmmMergeModule, module_takes_shape=True, inputs=bmm_merge_inputs, ref64=bmm_merge64, ref_takes_shape=True,
                             extra=lambda inp, refs, s: lowp_extra_fn(lambda a, b: torch.matmul(a, b).reshape(s[0], s[1], s[2], s[3]).transpose(1, 2))(inp, refs),
                             extra_takes_shape=True, check=W.fa_rule_check, arg_names=["a", "b"],
                             out_spec=lambda s: [([s[0], s[2], s[1], s[3]], torch.float16)]),
    "v2_gather_gemm_f16": dict(module=GatherGemmModule, inputs=gather_gemm_inputs, ref64=gather_gemm64, extra=lowp_extra_fn(gather_gemm_torch),
                               check=W.fa_rule_check, arg_names=["x", "w", "c", "idx"], out_spec=lambda s: [([s[0], s[2]], torch.float32)]),
})


# ---------------------------------------------------------------- convolution forward (batch B3, written 2026-11-29)
# --- v2d_fprop<nd>d_<dt> and v2d_deconv2d_<dt>: shape [N, (D,) H, W, C, K, (T,) R, S, stride, pad, epi]; channels-last as the
#     CUTLASS units use them; dilation 1, cross-correlation; out = (in + 2 pad - filt) // stride + 1 (conv_geom).
#     fprop:  x [N, in..., C], w [K, filt..., C] -> c [N, out..., K]
#     deconv: CUTLASS's Operator::kDeconv convention (include/cutlass/conv/conv2d_problem_size.h): x [N, out..., K],
#             w [C, filt..., K] -> c [N, in..., C], the adjoint of the forward convolution whose [K, C, filt...] filter is
#             w permuted (last axis first), i.e. torch's conv_transpose with that weight and the output padding that gives in...
#     epi 0: y = c; 1: y = relu(c + bias); 2: y = relu(c + bias + residual), in the output dtype (bias [channels of y];
#     residual: y's shape for epi 2, a 1-element placeholder otherwise, which no side reads).
# The module computes c with torch's convolution in the input dtype (the f16f32 result widened afterwards) and the epilogue in
# the output dtype; the oracle is float64 on the CPU, deconv through torch.nn.grad.conv{nd}d_input (a different formulation).
def fwd_geom(shape, nd):
    return conv_geom(shape[:-1], nd) + (shape[-1],)


def _deconv_weight(w, nd):  # [C, filt..., K] -> [K, C, filt...]
    return w.permute(nd + 1, 0, *range(1, nd + 1))


def fwd_conv(x, w, shape, nd, op):
    N, sp, C, K, fl, st, pd, out, epi = fwd_geom(shape, nd)
    F = torch.nn.functional
    if op == "fprop":
        f = F.conv2d if nd == 2 else F.conv3d
        return _cl(f(_cf(x, nd), _cf(w, nd), stride=st, padding=pd), nd)
    opad = tuple(s - ((o - 1) * st - 2 * pd + f_) for s, o, f_ in zip(sp, out, fl))
    f = F.conv_transpose2d if nd == 2 else F.conv_transpose3d
    return _cl(f(_cf(x, nd), _deconv_weight(w, nd), stride=st, padding=pd, output_padding=opad), nd)


def fwd_epi(c, epi, bias, res):
    if epi >= 1:
        c = c + bias
    if epi == 2:
        c = c + res
    return torch.relu(c) if epi >= 1 else c


def fwd_out_shape(shape, nd, op):
    N, sp, C, K, fl, st, pd, out, epi = fwd_geom(shape, nd)
    return [N, *out, K] if op == "fprop" else [N, *sp, C]


class FwdConvModule(torch.nn.Module):
    def __init__(self, shape, op, nd, odt):
        super().__init__()
        self.shape, self.op, self.nd, self.odt = list(shape), op, nd, odt

    def forward(self, x, w, bias, residual):
        c = fwd_conv(x, w, self.shape, self.nd, self.op).to(self.odt)
        return fwd_epi(c, self.shape[-1], bias, residual).contiguous()


def fwd_inputs(op, nd, dt):
    idt, odt = CONV_DT[dt]

    def f(shape, kind, seed):
        N, sp, C, K, fl, st, pd, out, epi = fwd_geom(shape, nd)
        g = torch.Generator().manual_seed(seed)
        nfl = math.prod(fl)
        if op == "fprop":
            x = torch.randn(N, *sp, C, generator=g)
            w = torch.randn(K, *fl, C, generator=g) * (C * nfl) ** -0.5
            ch = K
        else:   # each output element sums about K * filt / stride^nd products
            x = torch.randn(N, *out, K, generator=g)
            w = torch.randn(C, *fl, K, generator=g) * max(1.0, K * nfl / st ** nd) ** -0.5
            ch = C
        if kind == "scaled":
            x = x * 100.0
        bias = torch.randn(ch, generator=g) * 0.5
        res = torch.randn(*fwd_out_shape(shape, nd, op), generator=g) if epi == 2 else torch.zeros(1)
        return [x.to(idt), w.to(idt), bias.to(odt), res.to(odt)]
    return f


def fwd_ref64(op, nd):
    def ref(inp, shape):
        N, sp, C, K, fl, st, pd, out, epi = fwd_geom(shape, nd)
        x, w, bias, res = [t.double() for t in inp]
        if op == "fprop":
            c = fwd_conv(x, w, shape, nd, op)
        else:
            G = torch.nn.grad
            fn = G.conv2d_input if nd == 2 else G.conv3d_input
            c = _cl(fn((N, C, *sp), _deconv_weight(w, nd), _cf(x, nd), stride=st, padding=pd), nd)
        return [fwd_epi(c, epi, bias, res).contiguous()]
    return ref


def _torch_err_extra(make_module):
    def extra(inp, refs, shape):
        o = make_module(shape)(*[t.to(DEV) for t in inp])   # torch's own kernels (cuDNN; its TF32 default for f32)
        return dict(torch_fp16_max_abs_err=[float((o.double().cpu() - refs[0]).abs().max())])
    return extra


def fwd_family(op, nd, dt):
    odt = CONV_DT[dt][1]
    mk = lambda shape: FwdConvModule(shape, op, nd, odt)  # noqa: E731
    return dict(module=mk, module_takes_shape=True, inputs=fwd_inputs(op, nd, dt), ref64=fwd_ref64(op, nd), ref_takes_shape=True,
                extra=_torch_err_extra(mk), extra_takes_shape=True, check=W.fa_rule_check,
                arg_names=["x", "w", "bias", "residual"], out_spec=lambda s: [(fwd_out_shape(s, nd, op), odt)])


for _op, _nd, _dt in (("fprop", 2, "f16"), ("fprop", 2, "f16f32"), ("fprop", 2, "f32"), ("fprop", 3, "f16f32"), ("fprop", 3, "f32"),
                      ("deconv", 2, "f32"), ("deconv", 2, "f16")):
    FAMILIES_V2[f"v2d_{_op}{_nd}d_{_dt}"] = fwd_family(_op, _nd, _dt)


# --- v2d_group2d_<dt>: shape [N, H, W, C, K, R, S, stride, pad, groups]; x [N, H, W, C], w [K, R, S, C/g] -> y [N, P, Q, K]
#     (output channel k reads input channels of group k // (K/g)); v2d_depthwise2d_f16: [N, H, W, C, R, S, stride, pad], the
#     grouped convolution with K = groups = C (w [C, R, S, 1]).
def _group_out(s):
    N, H, W_, C, K, R, S, st, pd, gr = s
    return [N, (H + 2 * pd - R) // st + 1, (W_ + 2 * pd - S) // st + 1, K]


class GroupConvModule(torch.nn.Module):
    def __init__(self, shape, odt):
        super().__init__()
        self.shape, self.odt = list(shape), odt

    def forward(self, x, w):
        st, pd, gr = self.shape[7], self.shape[8], self.shape[9]
        return _cl(torch.nn.functional.conv2d(_cf(x, 2), _cf(w, 2), stride=st, padding=pd, groups=gr), 2).contiguous().to(self.odt)


def group_inputs(dt):
    idt = CONV_DT[dt][0]

    def f(shape, kind, seed):
        N, H, W_, C, K, R, S, st, pd, gr = shape
        g = torch.Generator().manual_seed(seed)
        x = torch.randn(N, H, W_, C, generator=g)
        w = torch.randn(K, R, S, C // gr, generator=g) * (C // gr * R * S) ** -0.5
        if kind == "scaled":
            x = x * 100.0
        return [x.to(idt), w.to(idt)]
    return f


def group_ref64(inp, shape):
    st, pd, gr = shape[7], shape[8], shape[9]
    return [_cl(torch.nn.functional.conv2d(_cf(inp[0].double(), 2), _cf(inp[1].double(), 2), stride=st, padding=pd, groups=gr),
                2).contiguous()]


def _dw_shape(s):
    N, H, W_, C, R, S, st, pd = s
    return [N, H, W_, C, C, R, S, st, pd, C]


for _dt in ("f16", "f16f32"):
    _odt = CONV_DT[_dt][1]
    _mk = (lambda odt: lambda shape: GroupConvModule(shape, odt))(_odt)
    FAMILIES_V2[f"v2d_group2d_{_dt}"] = dict(module=_mk, module_takes_shape=True, inputs=group_inputs(_dt), ref64=group_ref64,
                                             ref_takes_shape=True, extra=_torch_err_extra(_mk), extra_takes_shape=True,
                                             check=W.fa_rule_check, arg_names=["x", "w"],
                                             out_spec=(lambda odt: lambda s: [(_group_out(s), odt)])(_odt))
_dw_mk = lambda shape: GroupConvModule(_dw_shape(shape), torch.float16)  # noqa: E731
FAMILIES_V2["v2d_depthwise2d_f16"] = dict(
    module=_dw_mk, module_takes_shape=True, inputs=lambda shape, kind, seed: group_inputs("f16")(_dw_shape(shape), kind, seed),
    ref64=lambda inp, shape: group_ref64(inp, _dw_shape(shape)), ref_takes_shape=True, extra=_torch_err_extra(_dw_mk),
    extra_takes_shape=True, check=W.fa_rule_check, arg_names=["x", "w"],
    out_spec=lambda s: [(_group_out(_dw_shape(s)), torch.float16)])


# --- v2d_b2b2d_f16 (CUTLASS example 13): [N, H, W, C, K0, K1]; h = relu(conv3x3(x, w0, pad 1) + b0); y = relu(conv1x1(h, w1) + b1),
#     fp16 throughout (h rounded to fp16, as the model writes it); x [N,H,W,C], w0 [K0,3,3,C], b0 [K0], w1 [K1,1,1,K0], b1 [K1]
def b2b(x, w0, b0, w1, b1):
    F = torch.nn.functional
    h = torch.relu(_cl(F.conv2d(_cf(x, 2), _cf(w0, 2), padding=1), 2) + b0)
    return torch.relu(_cl(F.conv2d(_cf(h, 2), _cf(w1, 2)), 2) + b1).contiguous()


class B2bModule(torch.nn.Module):
    def forward(self, x, w0, b0, w1, b1):
        return b2b(x, w0, b0, w1, b1)


def b2b_inputs(shape, kind, seed):
    N, H, W_, C, K0, K1 = shape
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(N, H, W_, C, generator=g)
    if kind == "scaled":
        x = x * 100.0
    w0 = torch.randn(K0, 3, 3, C, generator=g) * (C * 9) ** -0.5
    w1 = torch.randn(K1, 1, 1, K0, generator=g) * (K0 / 2) ** -0.5      # h is a ReLU output: about half of it is 0
    b0, b1 = torch.randn(K0, generator=g) * 0.5, torch.randn(K1, generator=g) * 0.5
    return [t.half() for t in (x, w0, b0, w1, b1)]


FAMILIES_V2["v2d_b2b2d_f16"] = dict(module=B2bModule, inputs=b2b_inputs, ref64=lambda inp: [b2b(*[t.double() for t in inp])],
                                    extra=lowp_extra_fn(b2b), check=W.fa_rule_check, arg_names=["x", "w0", "b0", "w1", "b1"],
                                    out_spec=lambda s: [([s[0], s[1], s[2], s[5]], torch.float16)])


# --- v2d_ssr_fprop<nd>d_f16 (CUTLASS example 25): [N, (D,) H, W, C, K, (T,) R, S, stride, pad]; a = relu(x * scale + shift) per
#     input channel (fp16, as torch computes it), y = conv(a, w) in fp16 widened to f32. v2c_ssr_wgrad2d_f16 (example 26):
#     [N, H, W, C, K, R, S, stride, pad]; the r02 weight-gradient composition of dy and a, fp16 widened to f32.
def ssr(x, scale, shift):
    return torch.relu(x * scale + shift)


class SsrFpropModule(torch.nn.Module):
    def __init__(self, shape, nd):
        super().__init__()
        self.shape, self.nd = list(shape), nd

    def forward(self, x, w, scale, shift):
        return fwd_conv(ssr(x, scale, shift), w, list(self.shape) + [0], self.nd, "fprop").contiguous().float()


class SsrWgradModule(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.shape = list(shape)

    def forward(self, dy, x, scale, shift):
        return conv_wgrad(dy, ssr(x, scale, shift), self.shape, 2).contiguous().float()


def _ss(C, g):
    return (torch.rand(C, generator=g) + 0.5).half(), (torch.randn(C, generator=g) * 0.5).half()


def ssr_fprop_inputs(nd):
    def f(shape, kind, seed):
        N, sp, C, K, fl, st, pd, out = conv_geom(shape, nd)
        g = torch.Generator().manual_seed(seed)
        x = torch.randn(N, *sp, C, generator=g)
        if kind == "scaled":
            x = x * 100.0
        w = torch.randn(K, *fl, C, generator=g) * (C * math.prod(fl) / 2) ** -0.5
        return [x.half(), w.half(), *_ss(C, g)]
    return f


def ssr_fprop_ref64(nd):
    def ref(inp, shape):
        x, w, scale, shift = [t.double() for t in inp]
        return [fwd_conv(ssr(x, scale, shift), w, list(shape) + [0], nd, "fprop").contiguous()]
    return ref


def ssr_wgrad_inputs(shape, kind, seed):
    N, sp, C, K, fl, st, pd, out = conv_geom(shape, 2)
    g = torch.Generator().manual_seed(seed)
    dy = torch.randn(N, *out, K, generator=g) * (N * math.prod(out)) ** -0.5
    x = torch.randn(N, *sp, C, generator=g)
    if kind == "scaled":
        x = x * 100.0
    return [dy.half(), x.half(), *_ss(C, g)]


def ssr_wgrad_ref64(inp, shape):
    N, sp, C, K, fl, st, pd, out = conv_geom(shape, 2)
    dy, x, scale, shift = [t.double() for t in inp]
    a = ssr(x, scale, shift)
    return [_cl(torch.nn.grad.conv2d_weight(_cf(a, 2), (K, C, *fl), _cf(dy, 2), stride=st, padding=pd), 2).contiguous()]


for _nd in (2, 3):
    _mk = (lambda nd: lambda shape: SsrFpropModule(shape, nd))(_nd)
    FAMILIES_V2[f"v2d_ssr_fprop{_nd}d_f16"] = dict(
        module=_mk, module_takes_shape=True, inputs=ssr_fprop_inputs(_nd), ref64=ssr_fprop_ref64(_nd), ref_takes_shape=True,
        extra=_torch_err_extra(_mk), extra_takes_shape=True, check=W.fa_rule_check, arg_names=["x", "w", "scale", "shift"],
        out_spec=(lambda nd: lambda s: [(fwd_out_shape(list(s) + [0], nd, "fprop"), torch.float32)])(_nd))
FAMILIES_V2["v2c_ssr_wgrad2d_f16"] = dict(
    module=lambda shape: SsrWgradModule(shape), module_takes_shape=True, inputs=ssr_wgrad_inputs, ref64=ssr_wgrad_ref64,
    ref_takes_shape=True, extra=_torch_err_extra(lambda shape: SsrWgradModule(shape)), extra_takes_shape=True,
    check=W.fa_rule_check, arg_names=["dy", "x", "scale", "shift"],
    out_spec=lambda s: [([s[4], s[5], s[6], s[3]], torch.float32)])


# ---------------------------------------------------------------- dense GEMM (batch B4, written 2026-11-30)
# --- v2e_gemm_<dt>: shape [M, N, K, ta, tb, tc] (v2e_gemm_s8: + s); the operands as stored: a [M, K] if ta else [K, M],
#     b [K, N] if tb else [N, K]; the logical A [M, K], B [K, N] are those or their transposes; d = A @ B, stored [M, N] if tc
#     else [N, M] (tools/corpus/make_v2_round_inputs.py: the units' CUTLASS layouts as flags). alpha 1, beta 0 (no C operand).
#     The module: torch.matmul in the input dtype (the 16-bit result widened for the f32-result families); the s8 families upcast
#     to int32 first (torchax has no lowering for torch._int_mm; an int8 matmul exports with a wrapping int8 result).
GEMM_DT = {"f16": (torch.float16, torch.float16), "f16f32": (torch.float16, torch.float32), "bf16": (torch.bfloat16, torch.bfloat16),
           "bf16f32": (torch.bfloat16, torch.float32), "f32": (torch.float32, torch.float32), "f64": (torch.float64, torch.float64),
           "s8s32": (torch.int8, torch.int32), "s8f16": (torch.int8, torch.float16), "s8": (torch.int8, torch.int8)}


def gemm_logical(a, b, ta, tb):
    return (a if ta else a.t()), (b if tb else b.t())


def gemm_store(d, tc):
    return (d if tc else d.t()).contiguous()


def gemm_dims(shape):
    return [int(x) for x in shape[:6]]


def gemm_compose(a, b, shape, dt):
    M, N, K, ta, tb, tc = gemm_dims(shape)
    A, B = gemm_logical(a, b, ta, tb)
    odt = GEMM_DT[dt][1]
    if dt.startswith("s8"):
        acc = torch.matmul(A.to(torch.int32), B.to(torch.int32))
        if dt == "s8s32":
            d = acc
        elif dt == "s8f16":
            d = acc.to(torch.float16)
        else:
            d = torch.clamp(torch.round(acc.to(torch.float32) * 2.0 ** -int(shape[6])), -128, 127).to(torch.int8)
    else:
        d = torch.matmul(A, B).to(odt)
    return gemm_store(d, tc)


class GemmModule(torch.nn.Module):
    def __init__(self, shape, dt):
        super().__init__()
        self.shape, self.dt = [int(x) for x in shape], dt

    def forward(self, a, b):
        return gemm_compose(a, b, self.shape, self.dt)


def gemm_inputs(dt):
    idt = GEMM_DT[dt][0]

    def f(shape, kind, seed):
        M, N, K, ta, tb, tc = gemm_dims(shape)
        g = torch.Generator().manual_seed(seed)
        sa, sb = ((M, K) if ta else (K, M)), ((K, N) if tb else (N, K))
        if dt.startswith("s8"):
            lo, hi = (-8, 8) if dt == "s8f16" else (-128, 128)
            return [torch.randint(lo, hi, sa, generator=g).to(torch.int8), torch.randint(lo, hi, sb, generator=g).to(torch.int8)]
        a = torch.randn(*sa, generator=g)
        b = torch.randn(*sb, generator=g) * K ** -0.5
        if kind == "scaled":
            a = a * 100.0
        return [a.to(idt), b.to(idt)]
    return f


def gemm_ref64(dt):
    def ref(inp, shape):
        M, N, K, ta, tb, tc = gemm_dims(shape)
        A, B = gemm_logical(inp[0].double(), inp[1].double(), ta, tb)
        d = A @ B      # exact for the s8 families (|d| < 2^53)
        if dt == "s8f16":
            d = d.to(torch.float16).double()
        elif dt == "s8":
            d = torch.clamp(torch.round(d * 2.0 ** -int(shape[6])), -128, 127)
        return [gemm_store(d, tc)]
    return ref


def _torch_err_multi(make_module):
    """extra(inp, refs, shape): per output, the error of the module's composition on torch's own GPU kernels (cuBLAS)."""
    def extra(inp, refs, shape):
        o = make_module(shape)(*[t.to(DEV) for t in inp])
        o = list(o) if isinstance(o, (tuple, list)) else [o]
        return dict(torch_fp16_max_abs_err=[float((x.double().cpu() - r).abs().max()) for x, r in zip(o, refs)])
    return extra


def int_exact_check(outs, refs, inp=None, extra=None):
    per = []
    for o, r in zip(outs, refs):
        od = o.double().cpu()
        per.append(dict(n_mismatch=int((od != r).sum()), numel=od.numel(), max_abs_err=float((od - r).abs().max()),
                        finite=bool(torch.isfinite(od).all())))
    return dict(passed=all(p["n_mismatch"] == 0 and p["finite"] for p in per), per_output=per,
                n_mismatch=sum(p["n_mismatch"] for p in per))


def f32_frob_check(outs, refs, inp=None, extra=None):
    """The f32 GEMM rule of the v1 contract families fam04/fam05 (workloads.rel_frob_rule): relative Frobenius error <= 1e-4 per
    output, all finite. Full-f32 and 3xTF32 kernels pass it in any summation order; TF32 math does not (relative error ~2^-11).
    Adopted for the B4 f32-result families on 2026-11-30, before the r04 intake, after the smoke test showed that the
    library-style rule (2 x torch's cuBLAS error) rejects correct full-f32 kernels: its reference is one sample of f32
    rounding, not a bound (rounds/r04 ledger contract_fix)."""
    per = [W.rel_frob_rule(o, r, 1e-4) for o, r in zip(outs, refs)]
    return dict(passed=all(p["passed"] for p in per), per_output=per, max_ratio_to_bound=max(p["rel_frobenius"] / 1e-4 for p in per))


def _gemm_out(s, dt):
    M, N, K, ta, tb, tc = gemm_dims(s)
    return [([M, N] if tc else [N, M], GEMM_DT[dt][1])]


def gemm_family(dt):
    mk = lambda shape: GemmModule(shape, dt)  # noqa: E731
    fam = dict(module=mk, module_takes_shape=True, inputs=gemm_inputs(dt), ref64=gemm_ref64(dt), ref_takes_shape=True,
               arg_names=["a", "b"], out_spec=lambda s: _gemm_out(s, dt))
    if dt.startswith("s8"):
        fam.update(check=int_exact_check)
    else:
        fam.update(extra=_torch_err_multi(mk), extra_takes_shape=True, check=f32_frob_check if dt == "f32" else W.fa_rule_check)
    return fam


for _dt in GEMM_DT:
    FAMILIES_V2[f"v2e_gemm_{_dt}"] = gemm_family(_dt)


# --- v2e_grouped_<dt>: shape [G, Mmax, N, K, ta, tb, tc]; m_i = 8 * ceil(Mmax * (i + 1) / (8 G)); a [sum m_i, K] if ta else
#     [K, sum m_i] (A_i its rows, or columns, off_i .. off_i + m_i), b [G, K, N] if tb else [G, N, K]; D_i = A_i @ B_i, packed
#     along M: d [sum m_i, N] if tc else [N, sum m_i]. The module: one torch.matmul per group on slices, torch.cat.
GROUPED_DT = {"f16": torch.float16, "f32": torch.float32, "f64": torch.float64}


def grouped_ms(G, Mmax):
    return [8 * math.ceil(Mmax * (i + 1) / (8 * G)) for i in range(G)]


def grouped_compose(a, b, shape):
    G, Mmax, N, K, ta, tb, tc = [int(x) for x in shape]
    outs, off = [], 0
    for i, m in enumerate(grouped_ms(G, Mmax)):
        Ai = a[off:off + m] if ta else a[:, off:off + m].t()
        outs.append(torch.matmul(Ai, b[i] if tb else b[i].t()))
        off += m
    return gemm_store(torch.cat(outs, 0), tc)


class GroupedGemmModule(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.shape = [int(x) for x in shape]

    def forward(self, a, b):
        return grouped_compose(a, b, self.shape)


def grouped_inputs(dt):
    def f(shape, kind, seed):
        G, Mmax, N, K, ta, tb, tc = [int(x) for x in shape]
        Mt = sum(grouped_ms(G, Mmax))
        g = torch.Generator().manual_seed(seed)
        a = torch.randn(*((Mt, K) if ta else (K, Mt)), generator=g)
        b = torch.randn(*((G, K, N) if tb else (G, N, K)), generator=g) * K ** -0.5
        if kind == "scaled":
            a = a * 100.0
        return [a.to(GROUPED_DT[dt]), b.to(GROUPED_DT[dt])]
    return f


def _grouped_out(s, dt):
    G, Mmax, N, K, ta, tb, tc = [int(x) for x in s]
    Mt = sum(grouped_ms(G, Mmax))
    return [([Mt, N] if tc else [N, Mt], GROUPED_DT[dt])]


for _dt in GROUPED_DT:
    FAMILIES_V2[f"v2e_grouped_{_dt}"] = dict(
        module=GroupedGemmModule, module_takes_shape=True, inputs=grouped_inputs(_dt),
        ref64=lambda inp, shape: [grouped_compose(inp[0].double(), inp[1].double(), shape)], ref_takes_shape=True,
        extra=_torch_err_multi(GroupedGemmModule), extra_takes_shape=True,
        check=f32_frob_check if _dt == "f32" else W.fa_rule_check, arg_names=["a", "b"],
        out_spec=(lambda dt: lambda s: _grouped_out(s, dt))(_dt))


# --- v2e_gemm_bias_gelu_f16 (CUTLASS GemmWithBroadcast unit test): [M, N, K, ta, tb, tc]; a, b as v2e_gemm, bias [N];
#     t = A @ B + bias, z = gelu_tanh(t) (CUTLASS GELU_taylor = torch approximate="tanh"); outputs z and t, fp16.
def bias_gelu(a, b, bias, shape):
    M, N, K, ta, tb, tc = gemm_dims(shape)
    A, B = gemm_logical(a, b, ta, tb)
    t = torch.matmul(A, B) + bias
    return gemm_store(torch.nn.functional.gelu(t, approximate="tanh"), tc), gemm_store(t, tc)


class BiasGeluGemmModule(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.shape = [int(x) for x in shape]

    def forward(self, a, b, bias):
        return bias_gelu(a, b, bias, self.shape)


def _bias_inputs(n_res):
    base = gemm_inputs("f16")

    def f(shape, kind, seed):
        a, b = base(shape, kind, seed)
        M, N, K, ta, tb, tc = gemm_dims(shape)
        g = torch.Generator().manual_seed(seed + 7)
        out = [a, b, (torch.randn(N, generator=g) * 0.5).half()]
        return out + [torch.randn(*((M, N) if tc else (N, M)), generator=g).half() for _ in range(n_res)]
    return f


FAMILIES_V2["v2e_gemm_bias_gelu_f16"] = dict(
    module=BiasGeluGemmModule, module_takes_shape=True, inputs=_bias_inputs(0),
    ref64=lambda inp, shape: list(bias_gelu(*[t.double() for t in inp], shape)), ref_takes_shape=True,
    extra=_torch_err_multi(BiasGeluGemmModule), extra_takes_shape=True, check=W.fa_rule_check, arg_names=["a", "b", "bias"],
    out_spec=lambda s: _gemm_out(s, "f16") * 2)


# --- v2e_gemm_kreduce_bf16 (CUTLASS example 23): [M, N, K, ta, tb, tc]; d = A @ B (bf16, stored as tc says), r[m] = sum_k A[m, k]
def kreduce(a, b, shape):
    M, N, K, ta, tb, tc = gemm_dims(shape)
    A, B = gemm_logical(a, b, ta, tb)
    return gemm_store(torch.matmul(A, B), tc), A.sum(dim=1).contiguous()


class KReduceGemmModule(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.shape = [int(x) for x in shape]

    def forward(self, a, b):
        return kreduce(a, b, self.shape)


FAMILIES_V2["v2e_gemm_kreduce_bf16"] = dict(
    module=KReduceGemmModule, module_takes_shape=True, inputs=gemm_inputs("bf16"),
    ref64=lambda inp, shape: list(kreduce(inp[0].double(), inp[1].double(), shape)), ref_takes_shape=True,
    extra=_torch_err_multi(KReduceGemmModule), extra_takes_shape=True, check=W.fa_rule_check, arg_names=["a", "b"],
    out_spec=lambda s: _gemm_out(s, "bf16") + [([int(s[0])], torch.bfloat16)])


# --- v2e_gemm_bias_res2_f16 (CUTLASS example 47, epilogue-visitor tree): [M, N, K, ta, tb, tc]; bias [N]; c1, c2 in d's stored
#     shape; d = ((A @ B + bias) + c1) + c2 in fp16
def bias_res2(a, b, bias, c1, c2, shape):
    M, N, K, ta, tb, tc = gemm_dims(shape)
    A, B = gemm_logical(a, b, ta, tb)
    return ((gemm_store(torch.matmul(A, B) + bias, tc) + c1) + c2).contiguous()


class BiasRes2GemmModule(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.shape = [int(x) for x in shape]

    def forward(self, a, b, bias, c1, c2):
        return bias_res2(a, b, bias, c1, c2, self.shape)


FAMILIES_V2["v2e_gemm_bias_res2_f16"] = dict(
    module=BiasRes2GemmModule, module_takes_shape=True, inputs=_bias_inputs(2),
    ref64=lambda inp, shape: [bias_res2(*[t.double() for t in inp], shape)], ref_takes_shape=True,
    extra=_torch_err_multi(BiasRes2GemmModule), extra_takes_shape=True, check=W.fa_rule_check,
    arg_names=["a", "b", "bias", "c1", "c2"], out_spec=lambda s: _gemm_out(s, "f16"))


# ---------------------------------------------------------------- beyond dense GEMM (batch B5, written 2026-12-01)
# Layout flags as batch B4 (ta 1 = A stored [M, K], 0 = [K, M]; tb 1 = B stored [K, N], 0 = [N, K]; tc 1 = D stored [M, N], 0 =
# [N, M]); alpha 1 and beta 0 unless a family says otherwise. tools/corpus/make_v2_round_inputs.py holds the contract texts.

def _b5_out(shape2, tc, dt):
    M, N = shape2
    return ([M, N] if tc else [N, M], dt)


# --- v2f_mixed_<dt>: [M, N, K, ta, tb, tc, qa, qs]: one operand is 8-bit integer (qa 1: A, 0: B; qs 1: s8, 0: u8), the other
#     16-bit float; D = A @ B with the integer operand converted exactly to the float type (CUTLASS's mixed-input upcast).
#     The module: .to(float dtype) on the integer operand, torch.matmul in the 16-bit type (the result widened for bf16f32).
MIXED_DT = {"bf16": (torch.bfloat16, torch.bfloat16), "bf16f32": (torch.bfloat16, torch.float32), "f16": (torch.float16, torch.float16)}


def mixed_compose(a, b, shape, dt):
    M, N, K, ta, tb, tc, qa, qs = [int(x) for x in shape[:8]]
    fdt, odt = MIXED_DT[dt]
    A, B = gemm_logical(a, b, ta, tb)
    if qa:
        A = A.to(fdt)
    else:
        B = B.to(fdt)
    return gemm_store(torch.matmul(A, B).to(odt), tc)


class MixedGemmModule(torch.nn.Module):
    def __init__(self, shape, dt):
        super().__init__()
        self.shape, self.dt = [int(x) for x in shape], dt

    def forward(self, a, b):
        return mixed_compose(a, b, self.shape, self.dt)


def mixed_inputs(dt):
    fdt = MIXED_DT[dt][0]

    def f(shape, kind, seed):
        M, N, K, ta, tb, tc, qa, qs = [int(x) for x in shape[:8]]
        g = torch.Generator().manual_seed(seed)
        sa, sb = ((M, K) if ta else (K, M)), ((K, N) if tb else (N, K))

        def q(sz):
            return (torch.randint(-128, 128, sz, generator=g).to(torch.int8) if qs
                    else torch.randint(0, 256, sz, generator=g).to(torch.uint8))

        def fl(sz):   # ~ unit-variance results: the integer operand's standard deviation is about 74
            x = torch.randn(*sz, generator=g) * (K ** -0.5 / 74.0)
            return (x * 100.0 if kind == "scaled" else x).to(fdt)
        return [q(sa), fl(sb)] if qa else [fl(sa), q(sb)]
    return f


def _mixed_ref64(inp, shape):
    M, N, K, ta, tb, tc = [int(x) for x in shape[:6]]
    A, B = gemm_logical(inp[0].double(), inp[1].double(), ta, tb)
    return [gemm_store(A @ B, tc)]


for _dt in MIXED_DT:
    _mk = (lambda dt: lambda shape: MixedGemmModule(shape, dt))(_dt)
    FAMILIES_V2[f"v2f_mixed_{_dt}"] = dict(
        module=_mk, module_takes_shape=True, inputs=mixed_inputs(_dt), ref64=_mixed_ref64, ref_takes_shape=True,
        extra=_torch_err_multi(_mk), extra_takes_shape=True, check=W.fa_rule_check, arg_names=["a", "b"],
        out_spec=(lambda dt: lambda s: [_b5_out((int(s[0]), int(s[1])), int(s[5]), MIXED_DT[dt][1])])(_dt))


# --- v2f_sparse_<dt>: [M, N, K, ta, tb, tc]; A has the structured sparsity of the A100's sparse tensor cores along K: in every row,
#     each group of 4 consecutive K elements holds at most 2 nonzeros (fp16, s8), each pair at most 1 (f32); the operand is passed
#     dense (zeros stored). D = A @ B; v2f_sparse_s8s32 adds C (s32, D's stored shape): D = A @ B + C (the units' beta 1 or
#     auxiliary-load epilogue). The modules are the dense composition (the frontend has no sparse operand).
SPARSE_DT = {"f16": (torch.float16, torch.float16), "f16f32": (torch.float16, torch.float32), "f32": (torch.float32, torch.float32),
             "s8s32": (torch.int8, torch.int32)}


def sparse_mask(M, K, f32, g):
    """[M, K] bool: 2 of every 4 consecutive K positions kept (1 of every 2 for f32), positions uniform per group."""
    if f32:
        keep = torch.randint(0, 2, (M, K // 2), generator=g)
        m = torch.zeros(M, K // 2, 2, dtype=torch.bool)
        m.scatter_(2, keep.unsqueeze(2), True)
        return m.reshape(M, K)
    pairs = torch.tensor([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])
    sel = pairs[torch.randint(0, 6, (M, K // 4), generator=g)]
    m = torch.zeros(M, K // 4, 4, dtype=torch.bool)
    m.scatter_(2, sel, True)
    return m.reshape(M, K)


def sparse_compose(a, b, c, shape, dt):
    M, N, K, ta, tb, tc = gemm_dims(shape)
    A, B = gemm_logical(a, b, ta, tb)
    if dt == "s8s32":
        return gemm_store(torch.matmul(A.to(torch.int32), B.to(torch.int32)), tc) + c
    return gemm_store(torch.matmul(A, B).to(SPARSE_DT[dt][1]), tc)


class SparseGemmModule(torch.nn.Module):
    def __init__(self, shape, dt):
        super().__init__()
        self.shape, self.dt = [int(x) for x in shape], dt

    def forward(self, a, b, *c):
        return sparse_compose(a, b, c[0] if c else None, self.shape, self.dt)


def sparse_inputs(dt):
    idt = SPARSE_DT[dt][0]

    def f(shape, kind, seed):
        M, N, K, ta, tb, tc = gemm_dims(shape)
        g = torch.Generator().manual_seed(seed)
        mask = sparse_mask(M, K, dt == "f32", g)
        if dt == "s8s32":
            A = torch.randint(-128, 128, (M, K), generator=g) * mask
            b = torch.randint(-128, 128, (K, N) if tb else (N, K), generator=g).to(torch.int8)
            c = torch.randint(-(1 << 20), 1 << 20, (M, N) if tc else (N, M), generator=g).to(torch.int32)
            return [(A if ta else A.t()).contiguous().to(torch.int8), b, c]
        A = torch.randn(M, K, generator=g) * mask
        if kind == "scaled":
            A = A * 100.0
        b = torch.randn(*((K, N) if tb else (N, K)), generator=g) * (K / 2) ** -0.5
        return [(A if ta else A.t()).contiguous().to(idt), b.to(idt)]
    return f


def _sparse_ref64(dt):
    def ref(inp, shape):
        M, N, K, ta, tb, tc = gemm_dims(shape)
        A, B = gemm_logical(inp[0].double(), inp[1].double(), ta, tb)
        d = gemm_store(A @ B, tc)
        return [d + inp[2].double() if dt == "s8s32" else d]
    return ref


for _dt in SPARSE_DT:
    _mk = (lambda dt: lambda shape: SparseGemmModule(shape, dt))(_dt)
    _fam = dict(module=_mk, module_takes_shape=True, inputs=sparse_inputs(_dt), ref64=_sparse_ref64(_dt), ref_takes_shape=True,
                arg_names=["a", "b", "c"] if _dt == "s8s32" else ["a", "b"],
                out_spec=(lambda dt: lambda s: [_b5_out((int(s[0]), int(s[1])), int(s[5]), SPARSE_DT[dt][1])])(_dt))
    if _dt == "s8s32":
        _fam.update(check=int_exact_check)
    else:
        _fam.update(extra=_torch_err_multi(_mk), extra_takes_shape=True, check=f32_frob_check if _dt == "f32" else W.fa_rule_check)
    FAMILIES_V2[f"v2f_sparse_{_dt}"] = _fam


# --- v2f_ell_f16 (CUTLASS example 43, blocked-ELL): [M, N, K, ta, tb, tc, ell_cols, block]; A [M, K] is block sparse: each of its
#     M / block row blocks holds ell_cols / block nonzero block x block blocks (columns drawn without replacement), every other
#     element 0; passed dense. D = A @ B, fp16, f32 accumulation.
def ell_mask(M, K, ell_cols, block, g):
    nb = ell_cols // block
    cols = torch.stack([torch.randperm(K // block, generator=g)[:nb].sort().values for _ in range(M // block)])
    m = torch.zeros(M // block, K // block, dtype=torch.bool)
    m.scatter_(1, cols, True)
    return m.repeat_interleave(block, 0).repeat_interleave(block, 1)


def ell_inputs(shape, kind, seed):
    M, N, K, ta, tb, tc, ec, bs = [int(x) for x in shape[:8]]
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(M, K, generator=g) * ell_mask(M, K, ec, bs, g)
    if kind == "scaled":
        A = A * 100.0
    b = torch.randn(*((K, N) if tb else (N, K)), generator=g) * ec ** -0.5
    return [(A if ta else A.t()).contiguous().half(), b.half()]


_mk_ell = lambda shape: SparseGemmModule(shape[:6], "f16")  # noqa: E731
FAMILIES_V2["v2f_ell_f16"] = dict(
    module=_mk_ell, module_takes_shape=True, inputs=ell_inputs, ref64=lambda inp, shape: _sparse_ref64("f16")(inp, shape[:6]),
    ref_takes_shape=True, extra=_torch_err_multi(_mk_ell), extra_takes_shape=True, check=W.fa_rule_check, arg_names=["a", "b"],
    out_spec=lambda s: [_b5_out((int(s[0]), int(s[1])), int(s[5]), torch.float16)])


# --- v2f_cgemm_<c64|c128>: [M, N, K, ta, tb, tc, ca, cb]; complex operands; D = op(A) @ op(B), op = conjugate where ca / cb is 1.
#     The module: torch.conj and torch.matmul on complex tensors (exported as a complex dot_general). Checked on the real and
#     imaginary parts (torch.view_as_real): c64 by the f32 rule, c128 by the library-style rule. The oracle is kept as its real and
#     imaginary parts ([..., 2] float64), as the case files hold float64 references (tools/harness/make_case.py).
CPLX_DT = {"c64": torch.complex64, "c128": torch.complex128}


def cplx_compose(a, b, shape):
    M, N, K, ta, tb, tc, ca, cb = [int(x) for x in shape[:8]]
    A, B = gemm_logical(a, b, ta, tb)
    return gemm_store(torch.matmul(A.conj() if ca else A, B.conj() if cb else B).resolve_conj(), tc)


class CplxGemmModule(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.shape = [int(x) for x in shape]

    def forward(self, a, b):
        return cplx_compose(a, b, self.shape)


def cplx_inputs(dt):
    def f(shape, kind, seed):
        M, N, K, ta, tb, tc, ca, cb = [int(x) for x in shape[:8]]
        g = torch.Generator().manual_seed(seed)
        sa, sb = ((M, K) if ta else (K, M)), ((K, N) if tb else (N, K))
        a = torch.complex(torch.randn(*sa, generator=g), torch.randn(*sa, generator=g)).to(torch.complex128)
        b = torch.complex(torch.randn(*sb, generator=g), torch.randn(*sb, generator=g)).to(torch.complex128) * (2 * K) ** -0.5
        if kind == "scaled":
            a = a * 100.0
        return [a.to(CPLX_DT[dt]), b.to(CPLX_DT[dt])]
    return f


def _real_view(fn):
    """A check on complex outputs: the real and imaginary parts as one real tensor each (extra errors are computed the same way)."""
    def check(outs, refs, inp=None, extra=None):
        rv = lambda t: torch.view_as_real(t.resolve_conj()) if t.is_complex() else t  # noqa: E731
        return fn([rv(o) for o in outs], [rv(r) for r in refs], inp, extra=extra) if extra is not None else \
            fn([rv(o) for o in outs], [rv(r) for r in refs], inp)
    return check


def _torch_err_cplx(make_module):
    """extra for complex outputs: torch's error on the GPU, on the real and imaginary parts (as the check reads them)."""
    def extra(inp, refs, shape):
        o = make_module(shape)(*[t.to(DEV) for t in inp])
        o = list(o) if isinstance(o, (tuple, list)) else [o]
        rv = lambda t: (torch.view_as_real(t.resolve_conj()) if t.is_complex() else t).double().cpu()  # noqa: E731
        return dict(torch_fp16_max_abs_err=[float((rv(x) - rv(r)).abs().max()) for x, r in zip(o, refs)])
    return extra


for _dt in CPLX_DT:
    _fam = dict(module=CplxGemmModule, module_takes_shape=True, inputs=cplx_inputs(_dt),
                ref64=lambda inp, shape: [torch.view_as_real(cplx_compose(inp[0].to(torch.complex128), inp[1].to(torch.complex128),
                                                                          shape)).contiguous()],
                ref_takes_shape=True, arg_names=["a", "b"],
                out_spec=(lambda dt: lambda s: [_b5_out((int(s[0]), int(s[1])), int(s[5]), CPLX_DT[dt])])(_dt))
    if _dt == "c64":
        _fam.update(check=_real_view(f32_frob_check))
    else:
        _fam.update(extra=_torch_err_cplx(CplxGemmModule), extra_takes_shape=True, check=_real_view(W.fa_rule_check))
    FAMILIES_V2[f"v2f_cgemm_{_dt}"] = _fam


# --- v2f_cgemm_planar_f16 (CUTLASS planar complex): [M, N, K, ta, tb, tc, ca, cb]; the real and imaginary parts as separate fp16
#     tensors ar, ai (A's storage), br, bi (B's), outputs dr, di (D's storage); D = op(A) @ op(B) as above. The module: four
#     real fp16 GEMMs combined in fp16 (dr = Ar Br - sa sb Ai Bi, di = sb Ar Bi + sa Ai Br; sa, sb = -1 for a conjugated operand).
def planar_compose(ar, ai, br, bi, shape):
    M, N, K, ta, tb, tc, ca, cb = [int(x) for x in shape[:8]]
    Ar, Br = gemm_logical(ar, br, ta, tb)
    Ai, Bi = gemm_logical(ai, bi, ta, tb)
    sa, sb = (-1.0 if ca else 1.0), (-1.0 if cb else 1.0)
    p1, p2, p3, p4 = torch.matmul(Ar, Br), torch.matmul(Ai, Bi), torch.matmul(Ar, Bi), torch.matmul(Ai, Br)
    dr = p1 - p2 if sa * sb > 0 else p1 + p2
    di = (p3 if sb > 0 else -p3) + (p4 if sa > 0 else -p4)
    return gemm_store(dr, tc), gemm_store(di, tc)


class PlanarGemmModule(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.shape = [int(x) for x in shape]

    def forward(self, ar, ai, br, bi):
        return planar_compose(ar, ai, br, bi, self.shape)


def planar_inputs(shape, kind, seed):
    M, N, K, ta, tb, tc, ca, cb = [int(x) for x in shape[:8]]
    g = torch.Generator().manual_seed(seed)
    sa, sb = ((M, K) if ta else (K, M)), ((K, N) if tb else (N, K))
    f = 100.0 if kind == "scaled" else 1.0
    return [(torch.randn(*sa, generator=g) * f).half(), (torch.randn(*sa, generator=g) * f).half(),
            (torch.randn(*sb, generator=g) * (2 * K) ** -0.5).half(), (torch.randn(*sb, generator=g) * (2 * K) ** -0.5).half()]


FAMILIES_V2["v2f_cgemm_planar_f16"] = dict(
    module=PlanarGemmModule, module_takes_shape=True, inputs=planar_inputs,
    ref64=lambda inp, shape: list(planar_compose(*[t.double() for t in inp], shape)), ref_takes_shape=True,
    extra=_torch_err_multi(PlanarGemmModule), extra_takes_shape=True, check=W.fa_rule_check, arg_names=["ar", "ai", "br", "bi"],
    out_spec=lambda s: [_b5_out((int(s[0]), int(s[1])), int(s[5]), torch.float16)] * 2)


# --- BLAS-3 (CUTLASS RankK, Symm, Trmm). A square operand reads one triangle only: its other triangle holds independent values,
#     so a side that reads it fails the check. f32 by the f32 rule, f64 by the library-style rule.
BLAS_DT = {"f32": torch.float32, "f64": torch.float64}


def _tri(A, lower):
    return torch.tril(A) if lower else torch.triu(A)


# v2f_syrk_<dt>: [N, K, ta, tc, lower]; A logical [N, K] (stored [N, K] if ta else [K, N]); D = tri(A A^T) [N, N], stored as tc
# says; the other triangle of D is 0 in the contract (the units write the fill triangle only; their side zeroes the rest).
def syrk_compose(a, shape):
    N, K, ta, tc, lower = [int(x) for x in shape[:5]]
    A = a if ta else a.t()
    return gemm_store(_tri(torch.matmul(A, A.t()), lower), tc)


class SyrkModule(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.shape = [int(x) for x in shape]

    def forward(self, a):
        return syrk_compose(a, self.shape)


def syrk_inputs(dt):
    def f(shape, kind, seed):
        N, K, ta, tc, lower = [int(x) for x in shape[:5]]
        g = torch.Generator().manual_seed(seed)
        a = torch.randn(*((N, K) if ta else (K, N)), generator=g) * K ** -0.25
        return [(a * 10.0 if kind == "scaled" else a).to(BLAS_DT[dt])]
    return f


# v2f_symm_<dt>: [M, N, left, lower, ta, tb, tc]; A [S, S] with S = M (left) or N (right), stored as ta says, only its fill triangle
# read: sym(A) = tri(A) + tri(A, off-diagonal)^T; D = sym(A) @ B (left) or B @ sym(A) (right); B [M, N] stored as tb says
# (tb 1: [M, N]; 0: [N, M]).
def symm_compose(a, b, shape):
    M, N, left, lower, ta, tb, tc = [int(x) for x in shape[:7]]
    A = a if ta else a.t()
    B = b if tb else b.t()
    S = torch.tril(A) + torch.tril(A, -1).t() if lower else torch.triu(A) + torch.triu(A, 1).t()
    return gemm_store(torch.matmul(S, B) if left else torch.matmul(B, S), tc)


class SymmModule(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.shape = [int(x) for x in shape]

    def forward(self, a, b):
        return symm_compose(a, b, self.shape)


# v2f_trmm_<dt>: [M, N, left, lower, unit, ta, tb, tc]; T = tri(A) (unit 1: its diagonal taken as 1); D = T @ B (left) or B @ T.
def trmm_compose(a, b, shape):
    M, N, left, lower, unit, ta, tb, tc = [int(x) for x in shape[:8]]
    A = a if ta else a.t()
    B = b if tb else b.t()
    T = _tri(A, lower)
    if unit:
        T = T - torch.diag_embed(torch.diagonal(T)) + torch.eye(T.shape[0], dtype=T.dtype, device=T.device)
    return gemm_store(torch.matmul(T, B) if left else torch.matmul(B, T), tc)


class TrmmModule(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.shape = [int(x) for x in shape]

    def forward(self, a, b):
        return trmm_compose(a, b, self.shape)


def square_b_inputs(dt, nfix):
    def f(shape, kind, seed):
        M, N, left = [int(x) for x in shape[:3]]
        ta, tb = int(shape[nfix]), int(shape[nfix + 1])
        S = M if left else N
        g = torch.Generator().manual_seed(seed)
        a = torch.randn(S, S, generator=g) * S ** -0.5
        b = torch.randn(*((M, N) if tb else (N, M)), generator=g)
        if kind == "scaled":
            b = b * 100.0
        return [a.to(BLAS_DT[dt]), b.to(BLAS_DT[dt])]
    return f


def _blas_check(dt):
    return f32_frob_check if dt == "f32" else W.fa_rule_check


for _dt in BLAS_DT:
    for _op, _mod, _comp, _inp, _args, _n in (
            ("syrk", SyrkModule, lambda inp, s: [syrk_compose(inp[0].double(), s)], syrk_inputs(_dt), ["a"], (0, 0, 3)),
            ("symm", SymmModule, lambda inp, s: [symm_compose(inp[0].double(), inp[1].double(), s)], square_b_inputs(_dt, 4),
             ["a", "b"], (0, 1, 6)),
            ("trmm", TrmmModule, lambda inp, s: [trmm_compose(inp[0].double(), inp[1].double(), s)], square_b_inputs(_dt, 5),
             ["a", "b"], (0, 1, 7))):
        if (_op, _dt) == ("symm", "f64"):    # no unit of the batch: no family
            continue
        _fam = dict(module=_mod, module_takes_shape=True, inputs=_inp, ref64=_comp, ref_takes_shape=True, check=_blas_check(_dt),
                    arg_names=_args,
                    out_spec=(lambda dt, n: lambda s: [_b5_out((int(s[n[0]]), int(s[n[1]]) if n[1] != n[0] else int(s[0])),
                                                               int(s[n[2]]), BLAS_DT[dt])])(_dt, _n))
        if _dt != "f32":
            _fam.update(extra=_torch_err_multi(_mod), extra_takes_shape=True)
        FAMILIES_V2[f"v2f_{_op}_{_dt}"] = _fam


# --- v2f_b2b_gemm_f16 (CUTLASS example 13, fused two GEMMs): [M, K0, N0, N1]; x [M, K0], w0 [N0, K0], b0 [N0], w1 [N1, N0], b1 [N1]
#     (the units' RowMajor A and ColumnMajor B: a torch Linear's weight layout); h = relu(x @ w0^T + b0), fp16 (kept on chip by the
#     fused kernel, written by the module); y = relu(h @ w1^T + b1), fp16.
def b2b_gemm(x, w0, b0, w1, b1):
    F = torch.nn.functional
    return torch.relu(F.linear(torch.relu(F.linear(x, w0, b0)), w1, b1))


class B2bGemmModule(torch.nn.Module):
    def forward(self, x, w0, b0, w1, b1):
        return b2b_gemm(x, w0, b0, w1, b1)


def b2b_gemm_inputs(shape, kind, seed):
    M, K0, N0, N1 = [int(x) for x in shape[:4]]
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(M, K0, generator=g)
    if kind == "scaled":
        x = x * 100.0
    w0 = torch.randn(N0, K0, generator=g) * K0 ** -0.5
    w1 = torch.randn(N1, N0, generator=g) * (N0 / 2) ** -0.5      # h is a ReLU output: about half of it is 0
    b0, b1 = torch.randn(N0, generator=g) * 0.5, torch.randn(N1, generator=g) * 0.5
    return [t.half() for t in (x, w0, b0, w1, b1)]


FAMILIES_V2["v2f_b2b_gemm_f16"] = dict(module=B2bGemmModule, inputs=b2b_gemm_inputs,
                                       ref64=lambda inp: [b2b_gemm(*[t.double() for t in inp])], extra=lowp_extra_fn(b2b_gemm),
                                       check=W.fa_rule_check, arg_names=["x", "w0", "b0", "w1", "b1"],
                                       out_spec=lambda s: [([int(s[0]), int(s[3])], torch.float16)])


# --- v2f_b2b_grouped_f16 (CUTLASS example 13, grouped fused two GEMMs): [G, Mmax, K0, N0, N1]; G independent problems, problem i
#     with m_i = 8 ceil(Mmax (i + 1) / (8 G)) rows of x (packed along M, as the tokens routed to the experts of a mixture-of-experts
#     layer) and its own w0[i], b0[i], w1[i], b1[i]; y_i = relu(relu(x_i w0[i]^T + b0[i]) w1[i]^T + b1[i]), packed as x.
def b2b_grouped(x, w0, b0, w1, b1, shape):
    G, Mmax = int(shape[0]), int(shape[1])
    outs, off = [], 0
    for i, m in enumerate(grouped_ms(G, Mmax)):
        outs.append(b2b_gemm(x[off:off + m], w0[i], b0[i], w1[i], b1[i]))
        off += m
    return torch.cat(outs, 0)


class B2bGroupedModule(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.shape = [int(x) for x in shape]

    def forward(self, x, w0, b0, w1, b1):
        return b2b_grouped(x, w0, b0, w1, b1, self.shape)


def b2b_grouped_inputs(shape, kind, seed):
    G, Mmax, K0, N0, N1 = [int(x) for x in shape[:5]]
    Mt = sum(grouped_ms(G, Mmax))
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(Mt, K0, generator=g)
    if kind == "scaled":
        x = x * 100.0
    w0 = torch.randn(G, N0, K0, generator=g) * K0 ** -0.5
    w1 = torch.randn(G, N1, N0, generator=g) * (N0 / 2) ** -0.5
    b0, b1 = torch.randn(G, N0, generator=g) * 0.5, torch.randn(G, N1, generator=g) * 0.5
    return [t.half() for t in (x, w0, b0, w1, b1)]


FAMILIES_V2["v2f_b2b_grouped_f16"] = dict(
    module=B2bGroupedModule, module_takes_shape=True, inputs=b2b_grouped_inputs,
    ref64=lambda inp, shape: [b2b_grouped(*[t.double() for t in inp], shape)], ref_takes_shape=True,
    extra=_torch_err_multi(B2bGroupedModule), extra_takes_shape=True, check=W.fa_rule_check,
    arg_names=["x", "w0", "b0", "w1", "b1"],
    out_spec=lambda s: [([sum(grouped_ms(int(s[0]), int(s[1]))), int(s[4])], torch.float16)])


# --- v2f_b2b_gemm_s8 / v2f_b2b2d_s8 (CUTLASS example 13, int8 fused pairs): the units' requantizing ReLU epilogues in exact
#     arithmetic: h = sat8(rne(relu(2^-s0 acc0 + b0))), y = sat8(rne(relu(2^-s1 acc1 + b1))), acc the exact s32 products (GEMM:
#     x [M, K0] @ w0^T, then h @ w1^T; conv: a 3x3 convolution with padding 1, then a 1x1), rne round half to even, sat8 the clamp to
#     [-128, 127]; b0 f32 [N0] holding integers (the fused kernel's built-in bias, its ElementScaleBias), b1 s8 [N1] (its C operand
#     at stride 0); alpha0 = 2^-s0 and alpha1 = 2^-s1 (powers of two, so that every f32 step of the units is exact: K0 (GEMM) or
#     9 C (conv) <= 1024). The module upcasts the operands to int32 (as the s8 GEMM families: torchax has no int8 matmul lowering);
#     the convolution runs in float32 on those integers (torch has no integer convolution), which is exact at these sizes.
def _requant(acc, s, b):
    return torch.clamp(torch.round(torch.relu(acc.to(torch.float32) * 2.0 ** -int(s) + b.to(torch.float32))), -128, 127).to(torch.int8)


def b2b_gemm_s8(x, w0, b0, w1, b1, shape):
    s0, s1 = int(shape[4]), int(shape[5])
    h = _requant(torch.matmul(x.to(torch.int32), w0.to(torch.int32).t()), s0, b0)
    return _requant(torch.matmul(h.to(torch.int32), w1.to(torch.int32).t()), s1, b1)


def b2b_conv_s8(x, w0, b0, w1, b1, shape):
    F = torch.nn.functional
    s0, s1 = int(shape[6]), int(shape[7])
    f = lambda t: t.to(torch.float32)  # noqa: E731
    acc0 = _cl(F.conv2d(_cf(f(x), 2), _cf(f(w0), 2), padding=1), 2)
    h = _requant(acc0, s0, b0)
    acc1 = _cl(F.conv2d(_cf(f(h), 2), _cf(f(w1), 2)), 2)
    return _requant(acc1, s1, b1).contiguous()


def _b2b_s8_ref64(conv):
    def ref(inp, shape):
        x, w0, b0, w1, b1 = [t.double() for t in inp]
        F = torch.nn.functional
        s0, s1 = (int(shape[6]), int(shape[7])) if conv else (int(shape[4]), int(shape[5]))
        rq = lambda acc, s, b: torch.clamp(torch.round(torch.relu(acc * 2.0 ** -s + b)), -128, 127)  # noqa: E731
        if conv:
            h = rq(_cl(F.conv2d(_cf(x, 2), _cf(w0, 2), padding=1), 2), s0, b0)
            return [rq(_cl(F.conv2d(_cf(h, 2), _cf(w1, 2)), 2), s1, b1).contiguous()]
        h = rq(x @ w0.t(), s0, b0)
        return [rq(h @ w1.t(), s1, b1)]
    return ref


class B2bGemmS8Module(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.shape = [int(x) for x in shape]

    def forward(self, x, w0, b0, w1, b1):
        return b2b_gemm_s8(x, w0, b0, w1, b1, self.shape)


class B2bConvS8Module(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.shape = [int(x) for x in shape]

    def forward(self, x, w0, b0, w1, b1):
        return b2b_conv_s8(x, w0, b0, w1, b1, self.shape)


def b2b_s8_inputs(conv):
    def f(shape, kind, seed):
        g = torch.Generator().manual_seed(seed)
        r = lambda *sz: torch.randint(-128, 128, sz, generator=g).to(torch.int8)  # noqa: E731
        if conv:
            N, H, W_, C, K0, K1 = [int(x) for x in shape[:6]]
            x, w0, w1 = r(N, H, W_, C), r(K0, 3, 3, C), r(K1, 1, 1, K0)
        else:
            M, K0d, N0, N1 = [int(x) for x in shape[:4]]
            x, w0, w1 = r(M, K0d), r(N0, K0d), r(N1, N0)
            K0, K1 = N0, N1
        b0 = torch.randint(-8, 8, (K0,), generator=g).to(torch.float32)
        b1 = torch.randint(-8, 8, (K1,), generator=g).to(torch.int8)
        return [x, w0, b0, w1, b1]
    return f


FAMILIES_V2["v2f_b2b_gemm_s8"] = dict(module=B2bGemmS8Module, module_takes_shape=True, inputs=b2b_s8_inputs(False),
                                      ref64=_b2b_s8_ref64(False), ref_takes_shape=True, check=int_exact_check,
                                      arg_names=["x", "w0", "b0", "w1", "b1"],
                                      out_spec=lambda s: [([int(s[0]), int(s[3])], torch.int8)])
FAMILIES_V2["v2f_b2b2d_s8"] = dict(module=B2bConvS8Module, module_takes_shape=True, inputs=b2b_s8_inputs(True),
                                   ref64=_b2b_s8_ref64(True), ref_takes_shape=True, check=int_exact_check,
                                   arg_names=["x", "w0", "b0", "w1", "b1"],
                                   out_spec=lambda s: [([int(s[0]), int(s[1]), int(s[2]), int(s[5])], torch.int8)])


# --- v2f_gather_conv3d_f32 (CUTLASS example 59, CuTe gather/scatter convolution): [N, D, H, W, C, K, T, R, S]; x [N, D, H, W, C],
#     w [K, T, R, S, C], a gather index gi over the N D H W input voxels and a scatter index si over the N Z P Q output voxels
#     (int32 permutations; Z = D-T+1, P = H-R+1, Q = W-S+1): xg = the voxels of x reordered by gi (xg[v] = x[gi[v]], one row of C
#     channels each), o = conv3d(xg, w) (stride 1, no padding), y[si[u]] = o[u] (one row of K channels each), f32: the index
#     buffers of a sparse-convolution layer, as the example's IndexedGather layouts read them. The module: index_select on the
#     voxel rows, conv3d at precision HIGHEST, index_copy (a scatter).
def gather_conv3d(x, w, gi, si):
    F = torch.nn.functional
    N, D, H, W_, C = x.shape
    xg = torch.index_select(x.reshape(N * D * H * W_, C), 0, gi.long()).reshape(N, D, H, W_, C)
    o = _cl(F.conv3d(_cf(xg, 3), _cf(w, 3)), 3)
    K = o.shape[-1]
    of = o.reshape(-1, K)
    return torch.zeros_like(of).index_copy(0, si.long(), of).reshape(o.shape).contiguous()


class GatherConv3dModule(torch.nn.Module):
    def forward(self, x, w, gi, si):
        return gather_conv3d(x, w, gi, si)


def gather_conv3d_inputs(shape, kind, seed):
    N, D, H, W_, C, K, T, R, S = [int(x) for x in shape[:9]]
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(N, D, H, W_, C, generator=g)
    if kind == "scaled":
        x = x * 100.0
    w = torch.randn(K, T, R, S, C, generator=g) * (C * T * R * S) ** -0.5
    n_out = N * (D - T + 1) * (H - R + 1) * (W_ - S + 1)
    return [x, w, torch.randperm(N * D * H * W_, generator=g).to(torch.int32), torch.randperm(n_out, generator=g).to(torch.int32)]


FAMILIES_V2["v2f_gather_conv3d_f32"] = dict(
    module=GatherConv3dModule, inputs=gather_conv3d_inputs,
    ref64=lambda inp: [gather_conv3d(inp[0].double(), inp[1].double(), inp[2], inp[3])],
    check=f32_frob_check, arg_names=["x", "w", "gi", "si"],
    out_spec=lambda s: [([int(s[0]), int(s[1]) - int(s[6]) + 1, int(s[2]) - int(s[7]) + 1, int(s[3]) - int(s[8]) + 1, int(s[5])],
                         torch.float32)])
