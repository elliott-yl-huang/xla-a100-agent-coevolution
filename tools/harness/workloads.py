"""Workload definitions for the families (taken unchanged from the IREE part of the project, where
the pairing-study handover generated them; do not edit: a change here changes the oracle).
Imports only torch and the standard library.

Per family: module (the PyTorch workload the compiler gets), inputs(shape, kind, seed), ref64
(float64 oracle), out_spec(shape), check(outs, refs, inp) -> dict with "passed", arg_names,
optional extra.

The one difference from the IREE copy: the torch same-dtype reference used by some tolerance rules
("extra") runs on DEV, which is the GPU when torch sees one and the CPU otherwise. On the GPU node
the code path is the IREE one. The CPU path exists only for local tests of the harness; a case
made there records "extra_device": "cpu" and is not measurement data.
"""

import math

import torch

DEV = "cuda" if torch.cuda.is_available() else "cpu"

RAW_VIEW = (torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2)  # dtypes numpy cannot hold


def save_bin(t, path):
    t = t.contiguous().cpu()
    with open(path, "wb") as f:
        f.write(t.view(torch.uint8).numpy().tobytes() if t.dtype in RAW_VIEW else t.numpy().tobytes())


def load_bin(path, shape, dtype):
    raw = bytearray(open(path, "rb").read())
    n = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
    if len(raw) != n:
        raise ValueError(f"{path}: {len(raw)} bytes, expected {n}")
    return torch.frombuffer(raw, dtype=dtype).reshape(shape).clone()


# ---------------- fam07: RMSNorm ----------------
class Fam07Module(torch.nn.Module):
    eps = 1e-6

    def forward(self, x, w):
        xf = x.float()
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        return (xf * torch.rsqrt(var + self.eps) * w.float()).to(x.dtype)


def fam07_inputs(shape, kind, seed):
    T, H = shape
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(T, H, generator=g)
    w = torch.randn(H, generator=g)
    if kind == "scaled":
        x = x * 300.0
    return [x.to(torch.bfloat16), w.to(torch.bfloat16)]


def fam07_ref64(inp):
    x, w = (t.double() for t in inp)
    var = x.pow(2).mean(dim=-1, keepdim=True)
    return [x * torch.rsqrt(var + 1e-6) * w]


def fam07_out_spec(shape):
    return [(list(shape), torch.bfloat16)]


def allclose_rule(out, ref, rtol, atol):
    o = out.double()
    finite = bool(torch.isfinite(o).all())
    err = (o - ref).abs()
    bound = atol + rtol * ref.abs()
    n_bad = int((err > bound).sum())
    return dict(passed=finite and n_bad == 0, finite=finite, n_violations=n_bad, numel=ref.numel(),
                max_abs_err=float(err.max()) if err.numel() else 0.0,
                max_ratio_to_bound=float((err / bound).max()) if err.numel() else 0.0)


def fam07_check(outs, refs, inp=None):
    r = allclose_rule(outs[0], refs[0], 1e-2, 1e-2)
    if inp is not None:  # information only: 2 x (torch bf16 eager error) + 1e-5
        eager = Fam07Module()(*inp).double()
        e_t = float((eager - refs[0]).abs().max())
        r["info_torch_eager_bf16_max_abs_err"] = e_t
        r["info_2x_torch_rule_passed"] = r["max_abs_err"] <= 2 * e_t + 1e-5
    return r


def rel_frob_rule(out, ref, tol):
    o = out.double()
    finite = bool(torch.isfinite(o).all())
    num = float((o - ref).norm())
    den = float(ref.norm())
    rel = num / den if den > 0 else num
    return dict(passed=finite and rel <= tol, finite=finite, rel_frobenius=rel, tol=tol,
                max_abs_err=float((o - ref).abs().max()) if o.numel() else 0.0)


# ---------------- fam03: small-M GEMM, bf16 inputs, f32 accumulate and output ----------------
class Fam03Module(torch.nn.Module):
    def forward(self, a, b):
        return torch.matmul(a.float(), b.float().t())


def fam03_inputs(shape, kind, seed):
    M, N, K = shape
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(M, K, generator=g)
    b = torch.randn(N, K, generator=g) * 0.02
    if kind == "scaled":
        a = a * 100.0
    return [a.to(torch.bfloat16), b.to(torch.bfloat16)]


def fam03_ref64(inp):
    a, b = (t.double() for t in inp)
    return [a @ b.t()]


def fam03_check(outs, refs, inp=None):
    return rel_frob_rule(outs[0], refs[0], 1e-4)


# ---------------- fam02: transpose of the last two dims, f32 ----------------
class Fam02Module(torch.nn.Module):
    def forward(self, x):
        return x.transpose(-1, -2).contiguous()


def fam02_inputs(shape, kind, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(*shape, generator=g)
    return [x * 1e30 if kind == "scaled" else x]


def fam02_check(outs, refs, inp=None):
    o = outs[0].double()
    n_bad = int((o != refs[0]).sum())
    return dict(passed=n_bad == 0, n_mismatch=n_bad, numel=o.numel())


# ---------------- fam11 / fam09 / fam20: attention (fp16, [B, H, S, D], non-causal, scale 1/sqrt(D)) ----------------
class SDPAModule(torch.nn.Module):
    def forward(self, q, k, v):
        return torch.nn.functional.scaled_dot_product_attention(q, k, v)


class AttnBwdModule(torch.nn.Module):
    """Backward of the fp16 math attention, op by op (Amendment 3, A3.2)."""

    def forward(self, q, k, v, do):
        sc = 1.0 / math.sqrt(q.shape[-1])
        s = torch.matmul(q, k.transpose(-1, -2)) * sc
        p = torch.softmax(s.float(), dim=-1)
        ph = p.to(q.dtype)
        dv = torch.matmul(ph.transpose(-1, -2), do)
        dp = torch.matmul(do, v.transpose(-1, -2)).float()
        ds = (p * (dp - (dp * p).sum(dim=-1, keepdim=True))).to(q.dtype)
        dq = torch.matmul(ds, k) * sc
        dk = torch.matmul(ds.transpose(-1, -2), q) * sc
        return dq, dk, dv


def attn_inputs(shape, kind, seed, n=3):
    B, H, Sq, Sk, D = shape
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(B, H, Sq, D, generator=g)
    k = torch.randn(B, H, Sk, D, generator=g)
    v = torch.randn(B, H, Sk, D, generator=g)
    if kind == "scaled":
        q = q * 100.0
    out = [q, k, v]
    if n == 4:
        out.append(torch.randn(B, H, Sq, D, generator=g))
    return [t.to(torch.float16) for t in out]


def attn_ref64(inp, bwd=False, qblk=1024):
    """float64 on the CPU, one (batch, head) at a time, query blocks of <= 1024 rows (A2.5, A3.5)."""
    q, k, v = (t for t in inp[:3])
    B, H, Sq, D = q.shape
    sc = 1.0 / math.sqrt(D)
    o = torch.empty(B, H, Sq, D, dtype=torch.float64)
    if bwd:
        dq, dk, dv = (torch.zeros(t.shape, dtype=torch.float64) for t in (q, k, v))
    for b in range(B):
        for h in range(H):
            kk, vv = k[b, h].double(), v[b, h].double()
            for i in range(0, Sq, qblk):
                qq = q[b, h, i:i + qblk].double()
                p = torch.softmax(qq @ kk.t() * sc, dim=-1)
                ob = p @ vv
                o[b, h, i:i + qblk] = ob
                if bwd:
                    do = inp[3][b, h, i:i + qblk].double()
                    dv[b, h] += p.t() @ do
                    dp = do @ vv.t()
                    ds = p * (dp - (do * ob).sum(-1, keepdim=True))
                    dq[b, h, i:i + qblk] = ds @ kk * sc
                    dk[b, h] += ds.t() @ qq * sc
    return [dq, dk, dv] if bwd else [o]


def attn_torch_fp16(q, k, v):
    """FlashAttention's attention_ref with upcast=False (tests/test_flash_attn.py): fp16 math."""
    s = torch.matmul(q / math.sqrt(q.shape[-1]), k.transpose(-1, -2))
    return torch.matmul(torch.softmax(s, dim=-1).to(v.dtype), v)


def attn_extra(inp, refs, bwd=False):
    """Torch same-dtype error for FlashAttention's rule (2 x torch-fp16 error + 1e-5), on the GPU,
    one batch element at a time. Stored in case.json; never either side's output."""
    errs = [0.0] * len(refs)
    dev = DEV
    for b in range(inp[0].shape[0]):
        q, k, v = (t[b:b + 1].to(dev) for t in inp[:3])
        if not bwd:
            o = attn_torch_fp16(q, k, v).double().cpu()
            errs[0] = max(errs[0], float((o - refs[0][b:b + 1]).abs().max()))
        else:
            q, k, v = (t.clone().requires_grad_(True) for t in (q, k, v))
            o = attn_torch_fp16(q, k, v)
            gs = torch.autograd.grad(o, (q, k, v), inp[3][b:b + 1].to(dev))
            for i, gr in enumerate(gs):
                errs[i] = max(errs[i], float((gr.double().cpu() - refs[i][b:b + 1]).abs().max()))
    return dict(torch_fp16_max_abs_err=errs)


def fa_rule_check(outs, refs, inp=None, extra=None):
    res = dict(passed=True, per_output=[])
    for i, (o, r) in enumerate(zip(outs, refs)):
        od = o.double()
        finite = bool(torch.isfinite(od).all())
        e = float((od - r).abs().max())
        bound = 2 * extra["torch_fp16_max_abs_err"][i] + 1e-5
        ok = finite and e <= bound
        res["per_output"].append(dict(max_abs_err=e, bound=bound, ratio=e / bound, finite=finite, passed=ok))
        res["passed"] = res["passed"] and ok
    res["max_ratio_to_bound"] = max(x["ratio"] for x in res["per_output"])
    return res


# ---------------- fam01: fp16 GEMM, f32 accumulate ----------------
class Fam01Module(torch.nn.Module):
    def forward(self, a, b):
        return torch.matmul(a, b)


def fam01_inputs(shape, kind, seed):
    M, N, K = shape
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(M, K, generator=g)
    b = torch.randn(K, N, generator=g)
    if kind == "scaled":
        a = a * 100.0
    return [a.to(torch.float16), b.to(torch.float16)]


def fam01_extra(inp, refs):
    o = torch.matmul(inp[0].to(DEV), inp[1].to(DEV)).double().cpu()
    return dict(torch_fp16_max_abs_err=[float((o - refs[0]).abs().max())])


# ---------------- fam15: FP8 GEMM with 128x128 block scales, bf16 output ----------------
def blk_dequant(q, sf):
    """q [R, K] fp8 (or float), sf [K/128, R/128] -> [R, K] in sf's dtype."""
    R, K = q.shape
    x = q.to(sf.dtype).view(R // 128, 128, K // 128, 128)
    return (x * sf.t()[:, None, :, None]).reshape(R, K)


class Fam15Module(torch.nn.Module):
    def forward(self, a, b, sfa, sfb):
        return torch.matmul(blk_dequant(a, sfa), blk_dequant(b, sfb).t()).to(torch.bfloat16)


def per_block_fp8(x):
    R, K = x.shape
    xb = x.view(R // 128, 128, K // 128, 128)
    amax = xb.abs().amax(dim=(1, 3)).clamp_min(1e-4)
    sf = amax / 448.0
    q = (xb / sf[:, None, :, None]).reshape(R, K).to(torch.float8_e4m3fn)
    return q, sf.t().contiguous()


def fam15_inputs(shape, kind, seed):
    M, N, K = shape
    g = torch.Generator().manual_seed(seed)
    xa, xb = torch.randn(M, K, generator=g), torch.randn(N, K, generator=g)
    if kind == "scaled":
        xa = xa * 100.0
    a, sfa = per_block_fp8(xa)
    b, sfb = per_block_fp8(xb)
    return [a, b, sfa, sfb]


def fam15_ref64(inp):
    a, b, sfa, sfb = inp
    return [blk_dequant(a, sfa.double()) @ blk_dequant(b, sfb.double()).t()]


def fam15_extra(inp, refs):
    torch.backends.cuda.matmul.allow_tf32 = False
    a, b, sfa, sfb = (t.to(DEV) for t in inp)
    o = Fam15Module()(a, b, sfa, sfb).double().cpu()
    return dict(torch_fp16_max_abs_err=[float((o - refs[0]).abs().max())], note="torch_ref = f32 dequantize + f32 matmul, TF32 off, bf16 output")


# ---------------- fam04: f32 GEMM; fam05: f32 batched GEMM (no TF32) ----------------
class MatmulModule(torch.nn.Module):
    def forward(self, a, b):
        return torch.matmul(a, b)


def randn_inputs(shapes, seed, scaled_first=None, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    out = [torch.randn(*s, generator=g) for s in shapes]
    if scaled_first is not None:
        out[0] = out[0] * scaled_first
    return [t.to(dtype) for t in out]


# ---------------- fam12: FP8 e4m3 GEMM with per-tensor scales, f32 output ----------------
class Fam12Module(torch.nn.Module):
    """Y [N, M] = sa * sb * (B @ A^T): the sm120 test's column-major D [M, N], seen row-major."""

    def forward(self, a, b, sa, sb):
        return torch.matmul(b.float(), a.float().t()) * (sa * sb)


def per_tensor_fp8(x):
    s = (x.abs().amax() / 448.0).reshape(1)
    return (x / s).to(torch.float8_e4m3fn), s


def fam12_inputs(shape, kind, seed):
    M, N, K = shape
    g = torch.Generator().manual_seed(seed)
    xa, xb = torch.randn(M, K, generator=g), torch.randn(N, K, generator=g)
    if kind == "scaled":
        xa = xa * 100.0
    a, sa = per_tensor_fp8(xa)
    b, sb = per_tensor_fp8(xb)
    return [a, b, sa, sb]


# ---------------- fam14: grouped GEMM fp16 (ragged M per group; shape = (N, K, M_1, ..., M_G)) ----------------
class Fam14Module(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.ms = list(shape[2:])

    def forward(self, a, b):
        outs, off = [], 0
        for i, m in enumerate(self.ms):
            outs.append(torch.matmul(a[off:off + m], b[i]))
            off += m
        return torch.cat(outs, dim=0)


def fam14_inputs(shape, kind, seed):
    N, K, ms = shape[0], shape[1], shape[2:]
    return randn_inputs([(sum(ms), K), (len(ms), K, N)], seed, 100.0 if kind == "scaled" else None, torch.float16)


def fam14_ref64(inp, shape):
    a, b = inp[0].double(), inp[1].double()
    outs, off = [], 0
    for i, m in enumerate(shape[2:]):
        outs.append(a[off:off + m] @ b[i])
        off += m
    return [torch.cat(outs, dim=0)]


def fam14_extra(inp, refs, shape):
    o = Fam14Module(shape)(inp[0].to(DEV), inp[1].to(DEV)).double().cpu()  # per-group cuBLAS fp16 matmuls
    return dict(torch_fp16_max_abs_err=[float((o - refs[0]).abs().max())])


# ---------------- fam17: conv2d fprop, fp16 NHWC x KRSC -> f32 NHWC, stride 1, pad R // 2 ----------------
class Fam17Module(torch.nn.Module):
    def forward(self, x, w):
        R = w.shape[1]
        y = torch.nn.functional.conv2d(x.permute(0, 3, 1, 2).float(), w.permute(0, 3, 1, 2).float(), padding=R // 2)
        return y.permute(0, 2, 3, 1).contiguous()


def fam17_inputs(shape, kind, seed):
    N, H, Wd, C, K, R = shape
    return randn_inputs([(N, H, Wd, C), (K, R, R, C)], seed, 100.0 if kind == "scaled" else None, torch.float16)


def fam17_ref64(inp):
    x, w = inp[0].double().permute(0, 3, 1, 2), inp[1].double().permute(0, 3, 1, 2)
    return [torch.nn.functional.conv2d(x, w, padding=w.shape[2] // 2).permute(0, 2, 3, 1).contiguous()]


# ---------------- fam19: transposed conv2d, stride 2, pad R // 2, output_padding 1, fp16 NHWC x CRSK -> fp16 NHWC ----------------
class Fam19Module(torch.nn.Module):
    def forward(self, x, w):
        R = w.shape[1]
        y = torch.nn.functional.conv_transpose2d(x.permute(0, 3, 1, 2).float(), w.permute(0, 3, 1, 2).float(),
                                                 stride=2, padding=R // 2, output_padding=1)
        return y.half().permute(0, 2, 3, 1).contiguous()


def fam19_inputs(shape, kind, seed):
    N, H, Wd, C, K, R = shape
    return randn_inputs([(N, H, Wd, C), (C, R, R, K)], seed, 100.0 if kind == "scaled" else None, torch.float16)


def fam19_ref64(inp):
    x, w = inp[0].double().permute(0, 3, 1, 2), inp[1].double().permute(0, 3, 1, 2)
    R = w.shape[2]
    return [torch.nn.functional.conv_transpose2d(x, w, stride=2, padding=R // 2, output_padding=1).permute(0, 2, 3, 1).contiguous()]


def fam19_torch_fp16(x, w):
    """torch conv_transpose2d on the fp16 NHWC / CRSK tensors seen as channels_last NCHW (the reference side's call)."""
    R = w.shape[1]
    return torch.nn.functional.conv_transpose2d(x.permute(0, 3, 1, 2), w.permute(0, 3, 1, 2), stride=2, padding=R // 2,
                                                output_padding=1).permute(0, 2, 3, 1)


def fam19_extra(inp, refs):
    o = fam19_torch_fp16(inp[0].to(DEV), inp[1].to(DEV)).double().cpu()
    return dict(torch_fp16_max_abs_err=[float((o - refs[0]).abs().max())])


# ---------------- fam08: LayerNorm over the last dim, fp16 x / gamma / beta / y, f32 compute, eps 1e-5 ----------------
class Fam08Module(torch.nn.Module):
    def forward(self, x, gamma, beta):
        H = x.shape[-1]
        return torch.nn.functional.layer_norm(x.float(), (H,), gamma.float(), beta.float(), eps=1e-5).half()


def fam08_inputs(shape, kind, seed):
    T, H = shape
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(T, H, generator=g)
    gamma = 1.0 + 0.1 * torch.randn(H, generator=g)
    beta = 0.1 * torch.randn(H, generator=g)
    if kind == "scaled":
        x = x * 100.0
    return [x.half(), gamma.half(), beta.half()]


def fam08_ref64(inp):
    x, gamma, beta = (t.double() for t in inp)
    mean = x.mean(-1, keepdim=True)
    var = ((x - mean) ** 2).mean(-1, keepdim=True)
    return [(x - mean) / torch.sqrt(var + 1e-5) * gamma + beta]


def fam08_extra(inp, refs):
    x, gamma, beta = (t.to(DEV) for t in inp)
    o = torch.nn.functional.layer_norm(x, (x.shape[-1],), gamma, beta, eps=1e-5).double().cpu()
    return dict(torch_fp16_max_abs_err=[float((o - refs[0]).abs().max())])


# ---------------- fam21: top-k over the last dim, f32, sorted descending; values f32, indices int64 (compared as integers) ----------------
class Fam21Module(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.k = int(shape[2])

    def forward(self, x):
        v, i = torch.topk(x, self.k)
        return v, i


def fam21_inputs(shape, kind, seed):
    B, N, k = shape
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, N, generator=g)
    if kind == "scaled":
        x = x * 1e30
    return [x]


def fam21_ref64(inp, shape):
    return [torch.topk(inp[0].double(), int(shape[2])).values]


def fam21_check(outs, refs, inp=None):
    """Library rule (FlashInfer test_topk.py:150-172) plus the contract's sorted semantics; exact equality is info only."""
    v, idx = outs[0], outs[1].long()
    x = inp[0]
    B, N = x.shape
    k = v.shape[1]
    finite = bool(torch.isfinite(v).all())
    in_range = bool(((idx >= 0) & (idx < N)).all())
    g = x.gather(1, idx.clamp(0, N - 1))
    gathered_close = bool(in_range and ((v - g).abs() <= 1e-5 + 1.3e-6 * g.abs()).all())
    srt = idx.sort(1).values
    distinct = bool((srt[:, 1:] != srt[:, :-1]).all()) if k > 1 else True
    ref_idx = torch.topk(x.double(), k).indices
    inter = sum(len(set(ref_idx[b].tolist()) & set(idx[b].tolist())) for b in range(B))
    accuracy = inter / (B * k)
    non_increasing = bool((v[:, 1:] <= v[:, :-1]).all()) if k > 1 else True
    ok = finite and in_range and gathered_close and distinct and accuracy >= 0.97 and non_increasing
    return dict(passed=ok, finite=finite, indices_in_range=in_range, gathered_close=gathered_close, indices_distinct=distinct,
                index_accuracy=accuracy, values_non_increasing=non_increasing,
                info_values_bitwise_equal_oracle=bool(torch.equal(v.double(), refs[0])),
                info_n_value_mismatch=int((v.double() != refs[0]).sum()))


# ---------------- fam06: RoPE with a cos/sin cache (vLLM style, NeoX), bf16 q/k, f32 cache, head_size = rotary_dim = 128 ----------------
def fam06_cache():
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128))
    freqs = torch.outer(torch.arange(4096, dtype=torch.float32), inv_freq)
    return torch.cat([freqs.cos(), freqs.sin()], dim=-1).contiguous()


def fam06_rotate(x, cs, D=128):
    """x [nnz, H*D] (any float dtype), cs [nnz, D] gathered cache rows (same dtype as the compute)."""
    n = x.shape[0]
    xv = x.reshape(n, -1, D)
    c, s = cs[:, None, :D // 2], cs[:, None, D // 2:]
    x1, x2 = xv[..., :D // 2], xv[..., D // 2:]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1).reshape(n, -1)


def fam06_compose(q, k, cache, pos):
    cs = cache[pos]
    return fam06_rotate(q.float(), cs).to(q.dtype), fam06_rotate(k.float(), cs).to(k.dtype)


class Fam06Module(torch.nn.Module):
    def forward(self, q, k, cache, pos):
        return fam06_compose(q, k, cache, pos)


def fam06_inputs(shape, kind, seed):
    B, S, Hq, Hk = shape
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(B * S, Hq * 128, generator=g)
    k = torch.randn(B * S, Hk * 128, generator=g)
    if kind == "scaled":
        q = q * 100.0
    pos = torch.arange(S, dtype=torch.int64).repeat(B)
    return [q.to(torch.bfloat16), k.to(torch.bfloat16), fam06_cache(), pos]


def fam06_ref64(inp):
    q, k, cache, pos = inp
    cs = cache.double()[pos]
    return [fam06_rotate(q.double(), cs), fam06_rotate(k.double(), cs)]


def fam06_check(outs, refs, inp=None):
    per = [allclose_rule(o, r, 1e-2, 1e-2) for o, r in zip(outs, refs)]
    res = dict(passed=all(p["passed"] for p in per), per_output=per)
    if inp is not None:  # information only: 2 x (torch bf16 composition error) + 1e-5
        eager = fam06_compose(*inp)
        res["info_2x_torch_rule_passed"] = all(
            float((o.double() - r).abs().max()) <= 2 * float((e.double() - r).abs().max()) + 1e-5
            for o, r, e in zip(outs, refs, eager))
    return res


# ---------------- fam18: Mamba-1 selective scan (dstate 16), f32, padded layout, z gating, D skip, dt_bias + softplus ----------------
def fam18_scan(x, dt, A, BC, D, z, dt_bias, B, L):
    dim = x.shape[1]
    R = BC.shape[1] - 32
    x3, dt3, z3 = x.reshape(B, L, dim), dt.reshape(B, L, dim), z.reshape(B, L, dim)
    Bm, Cm = BC[:, R:R + 16].reshape(B, L, 16), BC[:, R + 16:R + 32].reshape(B, L, 16)
    dts = torch.nn.functional.softplus(dt3 + dt_bias)
    h = torch.zeros(B, 16, dim, dtype=x.dtype, device=x.device)
    ys = []
    for t in range(L):
        dA = torch.exp(A[None] * dts[:, t, None, :])
        h = dA * h + Bm[:, t, :, None] * (dts[:, t] * x3[:, t])[:, None, :]
        ys.append((h * Cm[:, t, :, None]).sum(1) + D * x3[:, t])
    y = torch.stack(ys, 1) * torch.nn.functional.silu(z3)
    return y.reshape(B * L, dim), h


class Fam18Module(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.B, self.L = int(shape[0]), int(shape[1])

    def forward(self, x, dt, A, BC, D, z, dt_bias):
        return fam18_scan(x, dt, A, BC, D, z, dt_bias, self.B, self.L)


def fam18_inputs(shape, kind, seed):
    B, L, dim, R = shape
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B * L, dim, generator=g)
    dt = 0.1 * torch.randn(B * L, dim, generator=g)
    A = -torch.arange(1, 17, dtype=torch.float32)[:, None].expand(16, dim).contiguous()
    BC = torch.randn(B * L, R + 32, generator=g)
    D = torch.ones(dim)
    z = torch.randn(B * L, dim, generator=g)
    dt0 = torch.exp(torch.empty(dim).uniform_(math.log(1e-3), math.log(1e-1), generator=g))
    dt_bias = torch.log(torch.expm1(dt0))
    if kind == "scaled":
        x = x * 100.0
    return [x, dt, A, BC, D, z, dt_bias]


def fam18_ref64(inp, shape):
    return list(fam18_scan(*[t.double() for t in inp], int(shape[0]), int(shape[1])))


# ---------------- fam22: causal depthwise conv1d + SiLU (Mamba), fp16 [B, dim, L], weight [dim, W], bias [dim] ----------------
def fam22_compose(x, w, b, compute=None):
    dt = compute or x.dtype
    W_, L = w.shape[1], x.shape[2]
    y = torch.nn.functional.conv1d(x.to(dt), w.to(dt)[:, None, :], b.to(dt), padding=W_ - 1, groups=x.shape[1])[..., :L]
    return torch.nn.functional.silu(y)


class Fam22Module(torch.nn.Module):
    def forward(self, x, w, b):
        return fam22_compose(x, w, b, torch.float32).half()


def fam22_inputs(shape, kind, seed):
    B, dim, L, W_ = shape
    return randn_inputs([(B, dim, L), (dim, W_), (dim,)], seed, 100.0 if kind == "scaled" else None, torch.float16)


def fam22_ref64(inp):
    return [fam22_compose(*inp, torch.float64)]


def fam22_extra(inp, refs):
    o = fam22_compose(*[t.to(DEV) for t in inp]).double().cpu()
    return dict(torch_fp16_max_abs_err=[float((o - refs[0]).abs().max())])


# ---------------- fam13: SiLU-and-mul (SwiGLU gate), fp16 x [T, 2d] -> y [T, d] ----------------
def fam13_compose(x, compute=None):
    d = x.shape[1] // 2
    xc = x.to(compute) if compute else x
    return torch.nn.functional.silu(xc[:, :d]) * xc[:, d:]


class Fam13Module(torch.nn.Module):
    def forward(self, x):
        return fam13_compose(x, torch.float32).half()


def fam13_check(outs, refs, inp=None):
    r = allclose_rule(outs[0], refs[0], 1e-3, 1e-3)
    if inp is not None:  # information only
        e = float((fam13_compose(inp[0]).double() - refs[0]).abs().max())
        r["info_torch_fp16_max_abs_err"] = e
        r["info_2x_torch_rule_passed"] = r["max_abs_err"] <= 2 * e + 1e-5
    return r


# ---------------- fam10: residual add + RMSNorm (FlashInfer FusedAddRMSNorm), fp16, eps 1e-6 ----------------
fam10_EPS = 1e-6


def fam10_compose(x, r, w, compute=torch.float32):
    s = x.to(compute) + r.to(compute)
    y = s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + fam10_EPS) * w.to(compute)
    return y, s


class Fam10Module(torch.nn.Module):
    def forward(self, x, r, w):
        y, s = fam10_compose(x, r, w)
        return y.half(), s.half()


def fam10_check(outs, refs, inp=None):
    per = [allclose_rule(o, rf, 1e-3, 1e-3) for o, rf in zip(outs, refs)]
    res = dict(passed=all(p["passed"] for p in per), per_output=per)
    if inp is not None:  # information only: torch fp16 composition (the library test's reference)
        y, s = fam10_compose(*inp)
        e = [float((t.half().double() - rf).abs().max()) for t, rf in zip((y, s), refs)]
        res["info_torch_fp16_max_abs_err"] = e
        res["info_2x_torch_rule_passed"] = all(p["max_abs_err"] <= 2 * ei + 1e-5 for p, ei in zip(per, e))
    return res


# ---------------- fam16: GEMM + row softmax (CUTLASS 35), fp16 A [Bt, M, K], B [Bt, N, K] -> Y [Bt, M, N] ----------------
def fam16_compose(a, b, compute=None):
    if compute is None:  # fp16 logits, f32 softmax, fp16 output (expert, torch and IREE numerics)
        return torch.softmax(torch.matmul(a, b.transpose(-1, -2)).float(), -1).half()
    return torch.softmax(torch.matmul(a.to(compute), b.to(compute).transpose(-1, -2)), -1)


class Fam16Module(torch.nn.Module):
    def forward(self, a, b):
        return fam16_compose(a, b)


def fam16_inputs(shape, kind, seed):
    Bt, M, N, K = shape
    a, b = randn_inputs([(Bt, M, K), (Bt, N, K)], seed, 100.0 if kind == "scaled" else None)
    return [a.half(), (b / math.sqrt(K)).half()]


def fam16_torch_fp16(a, b):
    """The vendor reference call: cuBLAS fp16 GEMM, then torch's fp16 softmax (f32 inside)."""
    return torch.softmax(torch.matmul(a, b.transpose(-1, -2)), -1)


def fam16_extra(inp, refs):
    o = fam16_torch_fp16(*[t.to(DEV) for t in inp]).double().cpu()
    return dict(torch_fp16_max_abs_err=[float((o - refs[0]).abs().max())])


FAMILIES = {
    "fam07": dict(module=Fam07Module, inputs=fam07_inputs, ref64=fam07_ref64, out_spec=fam07_out_spec, check=fam07_check,
                arg_names=["x", "w"]),
    "fam03": dict(module=Fam03Module, inputs=fam03_inputs, ref64=fam03_ref64, check=fam03_check, arg_names=["a", "b"],
               out_spec=lambda s: [([s[0], s[1]], torch.float32)]),
    "fam02": dict(module=Fam02Module, inputs=fam02_inputs, ref64=lambda inp: [inp[0].double().transpose(-1, -2).contiguous()],
                check=fam02_check, arg_names=["x"], out_spec=lambda s: [([s[0], s[2], s[1]], torch.float32)]),
    "fam11": dict(module=SDPAModule, inputs=attn_inputs, ref64=attn_ref64, check=fa_rule_check, extra=attn_extra,
                arg_names=["q", "k", "v"], keep_sdpa=True, out_spec=lambda s: [([s[0], s[1], s[2], s[4]], torch.float16)]),
    "fam09": dict(module=SDPAModule, inputs=attn_inputs, ref64=attn_ref64, check=fa_rule_check, extra=attn_extra,
                arg_names=["q", "k", "v"], keep_sdpa=True, out_spec=lambda s: [([s[0], s[1], s[2], s[4]], torch.float16)]),
    "fam20": dict(module=AttnBwdModule, inputs=lambda s, k, sd: attn_inputs(s, k, sd, n=4),
                ref64=lambda inp: attn_ref64(inp, bwd=True), check=fa_rule_check, extra=lambda i, r: attn_extra(i, r, bwd=True),
                arg_names=["q", "k", "v", "do"],
                out_spec=lambda s: [([s[0], s[1], s[2], s[4]], torch.float16), ([s[0], s[1], s[3], s[4]], torch.float16),
                                    ([s[0], s[1], s[3], s[4]], torch.float16)]),
    "fam01": dict(module=Fam01Module, inputs=fam01_inputs, ref64=lambda inp: [inp[0].double() @ inp[1].double()], check=fa_rule_check,
               extra=fam01_extra, arg_names=["a", "b"], out_spec=lambda s: [([s[0], s[1]], torch.float16)]),
    "fam15": dict(module=Fam15Module, inputs=fam15_inputs, ref64=fam15_ref64, check=fa_rule_check, extra=fam15_extra,
               arg_names=["a", "b", "sfa", "sfb"], out_spec=lambda s: [([s[0], s[1]], torch.bfloat16)]),
    "fam04": dict(module=MatmulModule, arg_names=["a", "b"],
               inputs=lambda s, k, sd: randn_inputs([(s[0], s[2]), (s[2], s[1])], sd, 100.0 if k == "scaled" else None),
               ref64=lambda inp: [inp[0].double() @ inp[1].double()], check=lambda o, r, i=None: rel_frob_rule(o[0], r[0], 1e-4),
               out_spec=lambda s: [([s[0], s[1]], torch.float32)]),
    "fam05": dict(module=MatmulModule, arg_names=["a", "b"],
               inputs=lambda s, k, sd: randn_inputs([(s[0], s[1], s[3]), (s[0], s[3], s[2])], sd, 100.0 if k == "scaled" else None),
               ref64=lambda inp: [torch.bmm(inp[0].double(), inp[1].double())], check=lambda o, r, i=None: rel_frob_rule(o[0], r[0], 1e-4),
               out_spec=lambda s: [([s[0], s[1], s[2]], torch.float32)]),
    "fam12": dict(module=Fam12Module, inputs=fam12_inputs, arg_names=["a", "b", "sa", "sb"],
               ref64=lambda inp: [(inp[1].double() @ inp[0].double().t()) * (inp[2].double() * inp[3].double())],
               check=lambda o, r, i=None: rel_frob_rule(o[0], r[0], 1e-4), out_spec=lambda s: [([s[1], s[0]], torch.float32)]),
    "fam14": dict(module=Fam14Module, module_takes_shape=True, inputs=fam14_inputs, ref64=fam14_ref64, ref_takes_shape=True,
               extra=fam14_extra, extra_takes_shape=True, check=fa_rule_check, arg_names=["a_cat", "b"],
               out_spec=lambda s: [([sum(s[2:]), s[0]], torch.float16)]),
    "fam17": dict(module=Fam17Module, inputs=fam17_inputs, ref64=fam17_ref64, arg_names=["x", "w"],
               check=lambda o, r, i=None: rel_frob_rule(o[0], r[0], 1e-4),
               out_spec=lambda s: [([s[0], s[1] + 2 * (s[5] // 2) - s[5] + 1, s[2] + 2 * (s[5] // 2) - s[5] + 1, s[4]], torch.float32)]),
    "fam19": dict(module=Fam19Module, inputs=fam19_inputs, ref64=fam19_ref64, extra=fam19_extra, check=fa_rule_check, arg_names=["x", "w"],
                out_spec=lambda s: [([s[0], 2 * s[1], 2 * s[2], s[4]], torch.float16)]),
    "fam08": dict(module=Fam08Module, inputs=fam08_inputs, ref64=fam08_ref64, extra=fam08_extra, check=fa_rule_check,
                arg_names=["x", "gamma", "beta"], out_spec=lambda s: [(list(s), torch.float16)]),
    "fam21": dict(module=Fam21Module, module_takes_shape=True, inputs=fam21_inputs, ref64=fam21_ref64, ref_takes_shape=True,
                check=fam21_check, arg_names=["x"], out_spec=lambda s: [([s[0], s[2]], torch.float32), ([s[0], s[2]], torch.int64)]),
    "fam06": dict(module=Fam06Module, inputs=fam06_inputs, ref64=fam06_ref64, check=fam06_check, arg_names=["q", "k", "cache", "pos"],
                out_spec=lambda s: [([s[0] * s[1], s[2] * 128], torch.bfloat16), ([s[0] * s[1], s[3] * 128], torch.bfloat16)]),
    "fam18": dict(module=Fam18Module, module_takes_shape=True, inputs=fam18_inputs, ref64=fam18_ref64, ref_takes_shape=True,
                check=lambda o, r, i=None: dict(passed=all(rel_frob_rule(a, b, 1e-4)["passed"] for a, b in zip(o, r)),
                                                per_output=[rel_frob_rule(a, b, 1e-4) for a, b in zip(o, r)]),
                arg_names=["x", "dt", "A", "BC", "D", "z", "dt_bias"],
                out_spec=lambda s: [([s[0] * s[1], s[2]], torch.float32), ([s[0], 16, s[2]], torch.float32)]),
    "fam22": dict(module=Fam22Module, inputs=fam22_inputs, ref64=fam22_ref64, extra=fam22_extra, check=fa_rule_check, arg_names=["x", "w", "b"],
                out_spec=lambda s: [([s[0], s[1], s[2]], torch.float16)]),
    "fam13": dict(module=Fam13Module, inputs=lambda s, k, sd: randn_inputs([(s[0], 2 * s[1])], sd, 10.0 if k == "scaled" else None, torch.float16),
               ref64=lambda inp: [fam13_compose(inp[0], torch.float64)], check=fam13_check, arg_names=["x"],
               out_spec=lambda s: [([s[0], s[1]], torch.float16)]),
    "fam10": dict(module=Fam10Module, inputs=lambda s, k, sd: randn_inputs([(s[0], s[1]), (s[0], s[1]), (s[1],)], sd, 100.0 if k == "scaled" else None, torch.float16),
               ref64=lambda inp: list(fam10_compose(*inp, torch.float64)), check=fam10_check, arg_names=["x", "r", "w"],
               out_spec=lambda s: [(list(s), torch.float16), (list(s), torch.float16)]),
    "fam16": dict(module=Fam16Module, inputs=fam16_inputs, ref64=lambda inp: [fam16_compose(*inp, torch.float64)], extra=fam16_extra, check=fa_rule_check,
               arg_names=["a", "b"], out_spec=lambda s: [([s[0], s[1], s[2]], torch.float16)]),
}


# ---------------- v2 run: the families of the 250-unit batches (tools/harness/workloads_v2.py) ----------------
# Added after every family above; none of them is changed by this import.
from harness.workloads_v2 import FAMILIES_V2 as _FAMILIES_V2  # noqa: E402

for _k in _FAMILIES_V2:
    if _k in FAMILIES:
        raise RuntimeError(f"v2 family {_k} would replace a family of this file")
FAMILIES.update(_FAMILIES_V2)
