"""Expert and vendor sides of the v2 families (tools/harness/workloads_v2.py), added to
tools/harness/references.py's SIDES at the end of that file. Same side interface (setup / call /
finish; an expert names its library under expert_builds). Imported in the "main" venv.

Experts of batch B1 (attention):
- FlashAttention-2, its own extension module flash_attn_2_cuda built for sm_80 (v1's build, linked into
  v2's expert_builds): the entry points fwd, fwd_kvcache and varlen_fwd, called with the arguments the
  library's flash_attn_interface.py passes at the pinned commit. Which instantiation runs is decided by
  the library's dispatcher from the workload (head size, dtype, causal, softcap, splits); the unit a
  workload stands for is named in inputs/expert_corpus_a100/top250/round_workloads_v2.json, and the
  pairing records which kernels actually ran.
- FlashAttention-3 (hopper/), its sm_80 kernels only (inputs/expert_wrappers/build_fa3_sm80.sh): the
  operator torch.ops.flash_attn_3.fwd, called with the arguments of hopper/flash_attn_interface.py's
  _flash_attn_forward as flash_attn_func (num_splits 1) or flash_attn_with_kvcache (num_splits 0: the
  library's heuristic) pass them. The module is loaded with lazy binding (build_fa3_sm80.sh says why).
Vendor references: torch's scaled_dot_product_attention backends (no softcap: a softcap workload makes
them refuse, which the pairing records as a failed side, not as a measurement).
A side that cannot run a workload (FA3 has no head size 32; FA2's paged cache needs pages of 256)
raises in setup or call; tools/pair.py records the refusal and does not time that side.
"""
import importlib.util
import math
import os
import sys

import torch


def _ident(raw, shape):
    return raw


def _bshd(t):
    return t.transpose(1, 2).contiguous()


def _back(raw, shape):
    return [raw[0].transpose(1, 2).contiguous()]


_MODS = {}


def fa2_module(lib_path):
    if lib_path not in _MODS:
        spec = importlib.util.spec_from_file_location("flash_attn_2_cuda", lib_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _MODS[lib_path] = mod
    return _MODS[lib_path]


def fa3_ops(lib_path):
    """Load FlashAttention-3's module (it registers torch.ops.flash_attn_3) with lazy symbol binding."""
    if lib_path not in _MODS:
        old = sys.getdlopenflags()
        sys.setdlopenflags(os.RTLD_LAZY)
        try:
            spec = importlib.util.spec_from_file_location("flash_attn_3._C", lib_path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        finally:
            sys.setdlopenflags(old)
        _MODS[lib_path] = mod
    return torch.ops.flash_attn_3


def _flags(shape, i_causal, i_softcap):
    return bool(shape[i_causal]), float(shape[i_softcap])


FA3_HDIMS = (64, 96, 128, 192, 256)


def _fa3_fwd(ops, q, k, v, scale, causal, softcap, num_splits, page_table=None, kv_batch_idx=None,
             cu_q=None, cu_k=None, max_q=None, max_k=None, full=False):
    """hopper/flash_attn_interface.py _flash_attn_forward's call of flash_attn_3_gpu.fwd, argument by argument.
    full: return (out, softmax_lse, ...) instead of out alone (the backward needs the log-sum-exp)."""
    out = ops.fwd(q, k, v, None, None, None, None, cu_q, cu_k, None, None, None, max_q, max_k, page_table, kv_batch_idx, None,
                  None, None, None, None, None, None, scale, causal, -1, -1, 0, softcap, True, None, num_splits, None, 0)
    return out if full else out[0]


# ---------------------------------------------------------------- v2a_prefill: [B, Hq, Hkv, S, D, causal, softcap]
def fa2_prefill():
    def setup(ins, shape, lib_path):
        q, k, v = (_bshd(t) for t in ins)
        causal, softcap = _flags(shape, 5, 6)
        return dict(fa=fa2_module(lib_path), q=q, k=k, v=v, sc=q.shape[-1] ** -0.5, causal=causal, softcap=softcap)

    def call(st):
        out, lse, _, _ = st["fa"].fwd(st["q"], st["k"], st["v"], None, None, 0.0, st["sc"], st["causal"], -1, -1, st["softcap"], False, None)
        return [out]

    return dict(kind="expert", setup=setup, call=call, finish=_back, lib="flash_attn_sm80/flash_attn_2_cuda.so",
                tuned_for="sm_80 family", static_class="sm80-native", provenance="library entry point fwd",
                corpus="A02 attention forward (prefill): csrc/flash_attn/src/flash_fwd_hdim*_sm80.cu (FlashAttention-2)")


def fa3_prefill():
    def setup(ins, shape, lib_path):
        q, k, v = (_bshd(t) for t in ins)
        if q.shape[-1] not in FA3_HDIMS:
            raise RuntimeError(f"not applicable: FlashAttention-3 for sm_80 has no head size {q.shape[-1]}")
        causal, softcap = _flags(shape, 5, 6)
        return dict(ops=fa3_ops(lib_path), q=q, k=k, v=v, sc=q.shape[-1] ** -0.5, causal=causal, softcap=softcap)

    def call(st):
        return [_fa3_fwd(st["ops"], st["q"], st["k"], st["v"], st["sc"], st["causal"], st["softcap"], 1)]

    return dict(kind="expert", setup=setup, call=call, finish=_back, lib="flash_attn3_sm80/flash_attn_3_C.so",
                tuned_for="sm_80 family", static_class="sm80-native", provenance="library operator flash_attn_3.fwd as flash_attn_func calls it",
                corpus="A02 attention forward (prefill): hopper/instantiations/flash_fwd_hdim*_sm80.cu (FlashAttention-3, sm80 path)")


def sdpa(backend, gather=None, flag_idx=(5, 6)):
    """torch SDPA with one CUDA backend; gather(ins) -> (q, k, v) runs inside the timed call (part of the workload)."""
    def setup(ins, shape, lib=None):
        causal, softcap = _flags(shape, *flag_idx)
        if softcap:
            raise RuntimeError("not applicable: torch scaled_dot_product_attention has no softcap")
        return dict(ins=ins, causal=causal)

    def call(st):
        from torch.nn.attention import SDPBackend, sdpa_kernel
        q, k, v = gather(st["ins"]) if gather else st["ins"][:3]
        with sdpa_kernel([getattr(SDPBackend, backend)]):
            return [torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=st["causal"] and q.shape[2] == k.shape[2],
                                                                     enable_gqa=q.shape[1] != k.shape[1])]

    def guard(ins, shape, lib=None):
        st = setup(ins, shape)
        q, k = ins[0], ins[1]
        if st["causal"] and gather is not None and q.shape[2] != (gather(ins)[1].shape[2]):
            raise RuntimeError("not applicable: torch's is_causal is top-left aligned, the contract's bottom-right")
        return st

    return dict(kind="vendor", setup=guard, call=call, finish=_ident)


# ---------------------------------------------------------------- v2a_dec: [B, Hq, Hkv, Sq, Sk, D, causal, softcap, Bc]
def fa2_dec():
    def setup(ins, shape, lib_path):
        q, kc, vc, slot = ins
        causal, softcap = _flags(shape, 6, 7)
        return dict(fa=fa2_module(lib_path), q=_bshd(q), kc=_bshd(kc), vc=_bshd(vc), slot=slot.contiguous(),
                    sc=q.shape[-1] ** -0.5, causal=causal, softcap=softcap)

    def call(st):
        out, lse = st["fa"].fwd_kvcache(st["q"], st["kc"], st["vc"], None, None, None, None, None, st["slot"], None, None, None, None,
                                        st["sc"], st["causal"], -1, -1, st["softcap"], True, 0)
        return [out]

    return dict(kind="expert", setup=setup, call=call, finish=_back, lib="flash_attn_sm80/flash_attn_2_cuda.so",
                tuned_for="sm_80 family", static_class="sm80-native", provenance="library entry point fwd_kvcache (cache_batch_idx, num_splits 0)",
                corpus="A03 attention forward, split-KV (decode): csrc/flash_attn/src/flash_fwd_split*_sm80.cu (FlashAttention-2)")


def fa3_dec():
    def setup(ins, shape, lib_path):
        q, kc, vc, slot = ins
        if q.shape[-1] not in FA3_HDIMS:
            raise RuntimeError(f"not applicable: FlashAttention-3 for sm_80 has no head size {q.shape[-1]}")
        causal, softcap = _flags(shape, 6, 7)
        return dict(ops=fa3_ops(lib_path), q=_bshd(q), kc=_bshd(kc), vc=_bshd(vc), slot=slot.contiguous(),
                    sc=q.shape[-1] ** -0.5, causal=causal, softcap=softcap)

    def call(st):
        return [_fa3_fwd(st["ops"], st["q"], st["kc"], st["vc"], st["sc"], st["causal"], st["softcap"], 0, kv_batch_idx=st["slot"])]

    return dict(kind="expert", setup=setup, call=call, finish=_back, lib="flash_attn3_sm80/flash_attn_3_C.so",
                tuned_for="sm_80 family", static_class="sm80-native",
                provenance="library operator flash_attn_3.fwd as flash_attn_with_kvcache calls it (cache_batch_idx, num_splits 0)",
                corpus="A02 attention forward with split-KV: hopper/instantiations/flash_fwd_hdim*_split*_sm80.cu (FlashAttention-3)")


def _dec_gather(ins):
    q, kc, vc, slot = ins
    idx = slot.long()
    return q, kc[idx], vc[idx]


# ---------------------------------------------------------------- v2a_paged: [B, Hq, Hkv, Sq, Sk, D, causal, softcap, page]
def fa3_paged():
    def setup(ins, shape, lib_path):
        q, kp, vp, table = ins
        if q.shape[-1] not in FA3_HDIMS:
            raise RuntimeError(f"not applicable: FlashAttention-3 for sm_80 has no head size {q.shape[-1]}")
        causal, softcap = _flags(shape, 6, 7)
        return dict(ops=fa3_ops(lib_path), q=_bshd(q), kp=kp.contiguous(), vp=vp.contiguous(), table=table.contiguous(),
                    sc=q.shape[-1] ** -0.5, causal=causal, softcap=softcap)

    def call(st):
        return [_fa3_fwd(st["ops"], st["q"], st["kp"], st["vp"], st["sc"], st["causal"], st["softcap"], 0, page_table=st["table"])]

    return dict(kind="expert", setup=setup, call=call, finish=_back, lib="flash_attn3_sm80/flash_attn_3_C.so",
                tuned_for="sm_80 family", static_class="sm80-native",
                provenance="library operator flash_attn_3.fwd as flash_attn_with_kvcache calls it (page_table, num_splits 0)",
                corpus="A02 attention forward, paged KV: hopper/instantiations/flash_fwd_hdim*_paged*_sm80.cu (FlashAttention-3)")


def _paged_gather(ins):
    q, kp, vp, table = ins
    idx = table.long()
    B, npp = idx.shape
    P, page, Hkv, D = kp.shape
    return (q, kp[idx].reshape(B, npp * page, Hkv, D).transpose(1, 2), vp[idx].reshape(B, npp * page, Hkv, D).transpose(1, 2))


# ---------------------------------------------------------------- v2a_varlen_f16: [B, H, Smax, D, causal]
def _pack(ins):
    q, k, v, lens = ins
    L = [int(x) for x in lens.cpu()]
    cu = torch.zeros(len(L) + 1, dtype=torch.int32, device=q.device)
    cu[1:] = torch.cumsum(torch.tensor(L, device=q.device), 0).to(torch.int32)
    pk = [torch.cat([t[b, :, :L[b]].transpose(0, 1) for b in range(len(L))], 0).contiguous() for t in (q, k, v)]
    return pk, cu, max(L), L


def _unpack(out, L, shape, like):
    B, H, S, D = shape[:4]
    o = torch.zeros(B, H, S, D, dtype=like.dtype, device=like.device)
    s = 0
    for b, n in enumerate(L):
        o[b, :, :n] = out[s:s + n].transpose(0, 1)
        s += n
    return [o]


def fa2_varlen():
    def setup(ins, shape, lib_path):
        (q, k, v), cu, mx, L = _pack(ins)
        return dict(fa=fa2_module(lib_path), q=q, k=k, v=v, cu=cu, mx=mx, L=L, sc=q.shape[-1] ** -0.5, causal=bool(shape[4]))

    def call(st):
        out = st["fa"].varlen_fwd(st["q"], st["k"], st["v"], None, st["cu"], st["cu"], None, None, None, None, st["mx"], st["mx"], 0.0, st["sc"],
                                  False, st["causal"], -1, -1, 0.0, False, None, 0)
        return [out[0], st["L"]]

    return dict(kind="expert", setup=setup, call=call, finish=lambda raw, shape: _unpack(raw[0], raw[1], shape, raw[0]),
                lib="flash_attn_sm80/flash_attn_2_cuda.so", tuned_for="sm_80 family", static_class="sm80-native",
                provenance="library entry point varlen_fwd",
                corpus="variable-length attention forward: csrc/flash_attn/src/flash_fwd_hdim*_sm80.cu (FlashAttention-2), "
                       "standing next to the unit of this family, CUTLASS example 41 variable_seqlen")


def fa3_varlen():
    def setup(ins, shape, lib_path):
        (q, k, v), cu, mx, L = _pack(ins)
        if q.shape[-1] not in FA3_HDIMS:
            raise RuntimeError(f"not applicable: FlashAttention-3 for sm_80 has no head size {q.shape[-1]}")
        return dict(ops=fa3_ops(lib_path), q=q, k=k, v=v, cu=cu, mx=mx, L=L, sc=q.shape[-1] ** -0.5, causal=bool(shape[4]))

    def call(st):
        out = _fa3_fwd(st["ops"], st["q"], st["k"], st["v"], st["sc"], st["causal"], 0.0, 1, cu_q=st["cu"], cu_k=st["cu"], max_q=st["mx"], max_k=st["mx"])
        return [out, st["L"]]

    return dict(kind="expert", setup=setup, call=call, finish=lambda raw, shape: _unpack(raw[0], raw[1], shape, raw[0]),
                lib="flash_attn3_sm80/flash_attn_3_C.so", tuned_for="sm_80 family", static_class="sm80-native",
                provenance="library operator flash_attn_3.fwd as flash_attn_varlen_func calls it",
                corpus="variable-length attention forward: hopper/instantiations/flash_fwd_hdim*_sm80.cu (FlashAttention-3)")


def _varlen_sdpa(backend):
    """Per sequence, unpadded, inside the timed call (torch has no packed-batch SDPA entry)."""
    def setup(ins, shape, lib=None):
        q, k, v, lens = ins
        return dict(ins=ins, L=[int(x) for x in lens.cpu()], causal=bool(shape[4]), shape=shape)

    def call(st):
        from torch.nn.attention import SDPBackend, sdpa_kernel
        q, k, v, _ = st["ins"]
        o = torch.zeros_like(q)
        with sdpa_kernel([getattr(SDPBackend, backend)]):
            for b, n in enumerate(st["L"]):
                o[b:b + 1, :, :n] = torch.nn.functional.scaled_dot_product_attention(q[b:b + 1, :, :n], k[b:b + 1, :, :n], v[b:b + 1, :, :n],
                                                                                    is_causal=st["causal"])
        return [o]

    return dict(kind="vendor", setup=setup, call=call, finish=_ident)


SIDES_V2 = {}
for _dt in ("f16", "bf16"):
    SIDES_V2[f"v2a_prefill_{_dt}"] = {"E_fa2_fwd": fa2_prefill(), "E_fa3_fwd": fa3_prefill(),
                                      "V_sdpa_flash": sdpa("FLASH_ATTENTION"), "V_sdpa_efficient": sdpa("EFFICIENT_ATTENTION"),
                                      "V_sdpa_cudnn": sdpa("CUDNN_ATTENTION")}
    SIDES_V2[f"v2a_dec_{_dt}"] = {"E_fa2_kvcache": fa2_dec(), "E_fa3_kvcache": fa3_dec(),
                                  "V_sdpa_flash": sdpa("FLASH_ATTENTION", _dec_gather, (6, 7)),
                                  "V_sdpa_efficient": sdpa("EFFICIENT_ATTENTION", _dec_gather, (6, 7))}
    SIDES_V2[f"v2a_paged_{_dt}"] = {"E_fa3_paged": fa3_paged(),
                                    "V_sdpa_flash": sdpa("FLASH_ATTENTION", _paged_gather, (6, 7)),
                                    "V_sdpa_efficient": sdpa("EFFICIENT_ATTENTION", _paged_gather, (6, 7))}
SIDES_V2["v2a_varlen_f16"] = {"E_fa2_varlen": fa2_varlen(), "E_fa3_varlen": fa3_varlen(),
                              "V_sdpa_flash_per_seq": _varlen_sdpa("FLASH_ATTENTION")}


# ---------------------------------------------------------------- v2b_bwd (batch B2): [B, Hq, Hkv, S, D, causal, softcap]
# Inputs q, k, v, do; outputs dq, dk, dv. As in v1's fam20 since its Amendment 7, an expert runs its forward (for o and the
# log-sum-exp its backward needs) and then its backward, both inside the timed call: the compiled module recomputes the
# forward from q, k, v as well, so both sides do the same work (a training step that does not keep the probabilities).
def _bwd_back(raw, shape):
    return [t.transpose(1, 2).contiguous() for t in raw]


def fa2_fwdbwd():
    def setup(ins, shape, lib_path):
        q, k, v, do = (_bshd(t) for t in ins)
        causal, softcap = _flags(shape, 5, 6)
        return dict(fa=fa2_module(lib_path), q=q, k=k, v=v, do=do, sc=q.shape[-1] ** -0.5, causal=causal, softcap=softcap,
                    dq=torch.empty_like(q), dk=torch.empty_like(k), dv=torch.empty_like(v))

    def call(st):
        fa = st["fa"]
        out, lse, _, _ = fa.fwd(st["q"], st["k"], st["v"], None, None, 0.0, st["sc"], st["causal"], -1, -1, st["softcap"], False, None)
        fa.bwd(st["do"], st["q"], st["k"], st["v"], out, lse, st["dq"], st["dk"], st["dv"], None, 0.0, st["sc"], st["causal"], -1, -1,
               st["softcap"], False, None, None)
        return [st["dq"], st["dk"], st["dv"]]

    return dict(kind="expert", setup=setup, call=call, finish=_bwd_back, lib="flash_attn_sm80/flash_attn_2_cuda.so",
                tuned_for="sm_80 family", static_class="sm80-native", provenance="library entry points fwd then bwd (mha_bwd)",
                corpus="A01 attention backward: csrc/flash_attn/src/flash_bwd_hdim*_sm80.cu (FlashAttention-2)")


def fa3_fwdbwd():
    def setup(ins, shape, lib_path):
        q, k, v, do = (_bshd(t) for t in ins)
        if q.shape[-1] not in FA3_HDIMS:
            raise RuntimeError(f"not applicable: FlashAttention-3 for sm_80 has no head size {q.shape[-1]}")
        causal, softcap = _flags(shape, 5, 6)
        return dict(ops=fa3_ops(lib_path), q=q, k=k, v=v, do=do, sc=q.shape[-1] ** -0.5, causal=causal, softcap=softcap,
                    dq=torch.empty_like(q), dk=torch.empty_like(k), dv=torch.empty_like(v))

    def call(st):
        ops = st["ops"]
        r = _fa3_fwd(ops, st["q"], st["k"], st["v"], st["sc"], st["causal"], st["softcap"], 1, full=True)
        # hopper/flash_attn_interface.py _flash_attn_backward's call of flash_attn_3_gpu.bwd, argument by argument
        ops.bwd(st["do"], st["q"], st["k"], st["v"], r[0], r[1], st["dq"], st["dk"], st["dv"], None, None, None, None, None, None,
                st["sc"], st["causal"], -1, -1, st["softcap"], False, 0)
        return [st["dq"], st["dk"], st["dv"]]

    return dict(kind="expert", setup=setup, call=call, finish=_bwd_back, lib="flash_attn3_sm80/flash_attn_3_C.so",
                tuned_for="sm_80 family", static_class="sm80-native",
                provenance="library operators flash_attn_3.fwd then flash_attn_3.bwd, as flash_attn_func's forward and backward call them",
                corpus="A01 attention backward: hopper/instantiations/flash_bwd_hdim*_sm80.cu (FlashAttention-3, sm80 path)")


def sdpa_fwdbwd(backend):
    """torch SDPA forward and torch.autograd.grad with one CUDA backend, both inside the timed call."""
    def setup(ins, shape, lib=None):
        causal, softcap = _flags(shape, 5, 6)
        if softcap:
            raise RuntimeError("not applicable: torch scaled_dot_product_attention has no softcap")
        q, k, v, do = ins
        return dict(q=q.clone().requires_grad_(True), k=k.clone().requires_grad_(True), v=v.clone().requires_grad_(True), do=do,
                    causal=causal)

    def call(st):
        from torch.nn.attention import SDPBackend, sdpa_kernel
        with sdpa_kernel([getattr(SDPBackend, backend)]):
            o = torch.nn.functional.scaled_dot_product_attention(st["q"], st["k"], st["v"], is_causal=st["causal"],
                                                                 enable_gqa=st["q"].shape[1] != st["k"].shape[1])
            return list(torch.autograd.grad(o, (st["q"], st["k"], st["v"]), st["do"]))

    return dict(kind="vendor", setup=setup, call=call, finish=_ident)


for _dt in ("f16", "bf16"):
    SIDES_V2[f"v2b_bwd_{_dt}"] = {"E_fa2_fwdbwd": fa2_fwdbwd(), "E_fa3_fwdbwd": fa3_fwdbwd(),
                                  "V_sdpa_flash_fwdbwd": sdpa_fwdbwd("FLASH_ATTENTION"),
                                  "V_sdpa_efficient_fwdbwd": sdpa_fwdbwd("EFFICIENT_ATTENTION"),
                                  "V_sdpa_cudnn_fwdbwd": sdpa_fwdbwd("CUDNN_ATTENTION")}


# ---------------------------------------------------------------- transformer-block fusions (batch B1)
import ctypes  # noqa: E402


def _v2_cutlass(name, prefix, n_ints, ints, ptrs, alloc, corpus, pre=None, prep=None):
    """A v2 CUTLASS wrapper int <prefix>_run(ints..., pointers...) in cutlass_v2/lib<name>.so (inputs/expert_wrappers/v2/).
    alloc(ins, shape) -> outputs allocated in setup; ints(shape) and ptrs(ins, outs) give the call's arguments;
    pre(st) runs inside the timed call before the kernel (only where producing the output needs it, e.g. zeroing);
    prep(ins, shape) runs in setup, untimed: the layout the kernel takes (e.g. a filter's axis order), as every side gets."""
    def setup(ins, shape, lib_path):
        if prep:
            ins = prep(list(ins), shape)
        ins = [t.contiguous() for t in ins]
        outs = alloc(ins, shape)
        lib = ctypes.CDLL(lib_path)
        f = getattr(lib, prefix + "_run")
        n = n_ints if n_ints is not None else len(ints(shape))    # None: one int per shape field
        f.argtypes, f.restype = [ctypes.c_int] * n + [ctypes.c_void_p] * len(ptrs(ins, outs)), ctypes.c_int
        return dict(ins=ins, outs=outs, f=f, a_int=ints(shape), a_ptr=[ctypes.c_void_p(t.data_ptr()) for t in ptrs(ins, outs)])

    def call(st):
        if pre:
            pre(st)
        rc = st["f"](*st["a_int"], *st["a_ptr"])
        if rc != 0:
            raise RuntimeError(f"{prefix}_run returned {rc} (1: the kernel refuses this shape)")
        return list(st["outs"])

    return dict(kind="expert", setup=setup, call=call, finish=_ident, lib=f"cutlass_v2/lib{name}.so", tuned_for="sm_80 family",
                static_class="sm80-native", provenance="harness-instantiated template (inputs/expert_wrappers/v2/%s.cu)" % name, corpus=corpus)


def _torch_side(fn):
    return dict(kind="vendor", setup=lambda ins, shape, lib=None: list(ins), call=lambda st: [fn(*st)], finish=_ident)


def _swiglu_t(x, w0, b0, w1, b1):
    return torch.nn.functional.silu(torch.nn.functional.linear(x, w0, b0)) * torch.nn.functional.linear(x, w1, b1)


def _ln_gemm_t(x, w0, gamma, beta, w1):
    y0 = torch.nn.functional.linear(x, w0)
    n = torch.nn.functional.layer_norm(y0.float(), (y0.shape[-1],), gamma.float(), beta.float(), eps=1e-6).to(x.dtype)
    return torch.nn.functional.linear(n, w1)


def _gather_gemm_t(x, w, c, idx):
    i = idx.long()
    return torch.zeros_like(c).index_copy(0, i, torch.matmul(x[i].float(), w.float()) + c[i])


def _bmm_merge_side():
    def setup(ins, shape, lib=None):
        return dict(ins=list(ins), shape=shape)

    def call(st):
        Bt, H, M, N, K = st["shape"]
        a, b = st["ins"]
        return [torch.matmul(a, b).reshape(Bt, H, M, N).transpose(1, 2).contiguous()]

    return dict(kind="vendor", setup=setup, call=call, finish=_ident)


SIDES_V2["v2_swiglu_bf16"] = {
    "V_torch": _torch_side(_swiglu_t),
    "E_cutlass45": _v2_cutlass("cutlass45_swiglu", "v2swiglu", 3, lambda s: list(s[:3]), lambda ins, outs: ins + outs,
                               lambda ins, s: [torch.empty(s[0], s[1], dtype=torch.bfloat16, device=ins[0].device)],
                               "A53 examples/45_dual_gemm/dual_gemm.cu run_fused_gemm_*_sm80_shmem (DualGemm, Sm80)"),
}
SIDES_V2["v2_ln_gemm_f16"] = {"V_torch": _torch_side(_ln_gemm_t)}
SIDES_V2["v2_bmm_merge_f16"] = {"V_torch": _bmm_merge_side()}
SIDES_V2["v2_gather_gemm_f16"] = {"V_torch": _torch_side(_gather_gemm_t)}
SIDES_V2["v2_bmm_merge_f16"]["E_cutlass39"] = _v2_cutlass(
    "cutlass39_bmm_merge", "v2bmmmerge", 5, lambda s: list(s), lambda ins, outs: ins + outs,
    lambda ins, s: [torch.empty(s[0], s[2], s[1], s[3], dtype=torch.float16, device=ins[0].device)],
    "A50 examples/39_gemm_permute/gemm_permute.cu TTTGemmBatchedPermuteD (Tensor4DPermuteBMM0213RowMajor<12>, Sm80)")
SIDES_V2["v2_gather_gemm_f16"]["E_cutlass36"] = _v2_cutlass(
    "cutlass36_gather_gemm", "v2gathergemm", 4, lambda s: list(s), lambda ins, outs: ins + outs,
    lambda ins, s: [torch.empty(s[0], s[2], dtype=torch.float32, device=ins[0].device)],
    "A48 examples/36_gather_scatter_fusion/gather_scatter_fusion.cu Gemm (GatherB, ScatterD, Sm80)")


def _fmha_fixed():
    """CUTLASS example 41 fixed-length FMHA (inputs/expert_wrappers/v2/cutlass41_fmha_fixed.cu): fp16, multi-head only, no softcap."""
    base = _v2_cutlass("cutlass41_fmha_fixed", "v2fmhafixed", 5, lambda s: [s[0], s[1], s[3], s[4], s[5]],
                       lambda ins, outs: ins + outs, lambda ins, s: [torch.empty_like(ins[0])],
                       "A51 examples/41_fused_multi_head_attention/fused_multihead_attention_fixed_seqlen.cu AttentionKernel (Sm80)")
    inner = base["setup"]

    def setup(ins, shape, lib_path):
        if shape[1] != shape[2]:
            raise RuntimeError("not applicable: CUTLASS example 41 has no grouped-query heads")
        if shape[6]:
            raise RuntimeError("not applicable: CUTLASS example 41 has no softcap")
        return inner([_bshd(t) for t in ins], shape, lib_path)

    return dict(base, setup=setup, finish=lambda raw, shape: [raw[0].transpose(1, 2).contiguous()])


SIDES_V2["v2a_prefill_f16"]["E_cutlass41_fixed"] = _fmha_fixed()


def _fmha_varlen():
    """CUTLASS example 41 grouped variable-length FMHA (inputs/expert_wrappers/v2/cutlass41_fmha_varlen.cu): setup builds the
    problem list once per case (untimed); the timed call clears the output and runs the kernel."""
    def setup(ins, shape, lib_path):
        q, k, v, lens = [t.contiguous() for t in ins]
        B, H, S, D, causal = shape
        o = torch.empty_like(q)
        lib = ctypes.CDLL(lib_path)
        su, run = lib.v2fmhavarlen_setup, lib.v2fmhavarlen_run
        su.argtypes = [ctypes.c_int] * 5 + [ctypes.c_void_p] * 5
        su.restype = run.restype = ctypes.c_int
        run.argtypes = []
        lh = lens.cpu().to(torch.int32).contiguous()
        rc = su(B, H, S, D, causal, ctypes.c_void_p(lh.data_ptr()), *[ctypes.c_void_p(t.data_ptr()) for t in (q, k, v, o)])
        if rc != 0:
            raise RuntimeError(f"v2fmhavarlen_setup returned {rc}")
        return dict(keep=(q, k, v, lens, lh), o=o, run=run)

    def call(st):
        rc = st["run"]()
        if rc != 0:
            raise RuntimeError(f"v2fmhavarlen_run returned {rc}")
        return [st["o"]]

    return dict(kind="expert", setup=setup, call=call, finish=_ident, lib="cutlass_v2/libcutlass41_fmha_varlen.so", tuned_for="sm_80 family",
                static_class="sm80-native", provenance="harness-instantiated template (inputs/expert_wrappers/v2/cutlass41_fmha_varlen.cu)",
                corpus="A52 examples/41_fused_multi_head_attention/fused_multihead_attention_variable_seqlen.cu DefaultFMHAGrouped (Sm80)")


SIDES_V2["v2a_varlen_f16"]["E_cutlass41_varlen"] = _fmha_varlen()


def _ln_gemm_expert():
    """CUTLASS example 37 GemmLayernorm (inputs/expert_wrappers/v2/cutlass37_ln_gemm.cu): setup transposes w1 into the expert's
    weight layout and initializes the kernel (untimed); the timed call runs GEMM0 + reduction + GEMM1."""
    def setup(ins, shape, lib_path):
        x, w0, gamma, beta, w1 = [t.contiguous() for t in ins]
        T, H, F = shape
        w1t = w1.t().contiguous()
        y = torch.empty(T, F, dtype=torch.float16, device=x.device)
        lib = ctypes.CDLL(lib_path)
        su, run = lib.v2lngemm_setup, lib.v2lngemm_run
        su.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 6
        su.restype = run.restype = ctypes.c_int
        run.argtypes = []
        rc = su(T, H, F, *[ctypes.c_void_p(t.data_ptr()) for t in (x, w0, gamma, beta, w1t, y)])
        if rc != 0:
            raise RuntimeError(f"v2lngemm_setup returned {rc}")
        return dict(keep=(x, w0, gamma, beta, w1t), y=y, run=run)

    def call(st):
        rc = st["run"]()
        if rc != 0:
            raise RuntimeError(f"v2lngemm_run returned {rc}")
        return [st["y"]]

    return dict(kind="expert", setup=setup, call=call, finish=_ident, lib="cutlass_v2/libcutlass37_ln_gemm.so", tuned_for="sm_80 family",
                static_class="sm80-native", provenance="harness-instantiated template (inputs/expert_wrappers/v2/cutlass37_ln_gemm.cu)",
                corpus="A49 examples/37_gemm_layernorm_gemm_fusion/gemm_layernorm.cu GemmLayernorm (Sm80)")


SIDES_V2["v2_ln_gemm_f16"]["E_cutlass37"] = _ln_gemm_expert()


# ---------------------------------------------------------------- convolution gradients (batch B2)
# One expert side per corpus unit: the unit test's own kernel type, instantiated by the generated wrapper
# inputs/expert_wrappers/v2/cutlass_conv_<family>.cu (gen_conv_wrappers.py; cutlass_conv_units.json says which TEST block),
# entry v2conv_<unit>(int const* dims, a, b, c) with (a, b, c) = (dy, w, dx) for dgrad and (dy, x, dw) for wgrad, the
# contract's channels-last tensors as they are. The output is filled with NaN in setup (untimed), so an element the kernel
# does not write fails the oracle check. A kernel that refuses the problem (alignment, stride support) returns 1: recorded,
# not timed. Vendor reference: torch's own convolution kernels (cuDNN) on the module's composition.
def _conv_unit(unit, fam):
    def setup(ins, shape, lib_path):
        from harness import workloads as _W  # noqa: F401 (loads workloads_v2 in the order that file needs)
        from harness import workloads_v2 as WV
        ins = [t.contiguous() for t in ins]
        (oshape, odt), = WV.FAMILIES_V2[fam]["out_spec"](shape)
        out = torch.full(oshape, float("nan"), dtype=odt, device=ins[0].device)
        lib = ctypes.CDLL(lib_path)
        extra = ins[2:]    # batch B3 forward/transposed families: bias and residual, after (x, w, y)
        f = getattr(lib, ("v2fwd_" if extra else "v2conv_") + unit)
        f.argtypes, f.restype = [ctypes.c_void_p] * (4 + len(extra)), ctypes.c_int
        dims = (ctypes.c_int * len(shape))(*[int(x) for x in shape])
        return dict(ins=ins, out=out, f=f, dims=dims, ptrs=[ctypes.c_void_p(t.data_ptr()) for t in (ins[0], ins[1], out, *extra)])

    def call(st):
        rc = st["f"](ctypes.cast(st["dims"], ctypes.c_void_p), *st["ptrs"])
        if rc != 0:
            raise RuntimeError(f"{unit} entry returned {rc} (1: the kernel refuses this problem)")
        return [st["out"]]

    return dict(kind="expert", setup=setup, call=call, finish=_ident, lib=f"cutlass_v2/libcutlass_conv_{fam}.so", tuned_for="sm_80 family",
                static_class="sm80-native", provenance="unit-test kernel type, harness-instantiated (inputs/expert_wrappers/v2/cutlass_conv_%s.cu)" % fam,
                corpus="CUTLASS test/unit/conv/device (inputs/expert_wrappers/v2/cutlass_conv_units.json: %s)" % unit)


def _conv_torch(fam):
    def setup(ins, shape, lib=None):
        from harness import workloads as _W  # noqa: F401 (loads workloads_v2 in the order that file needs)
        from harness import workloads_v2 as WV
        op = "dgrad" if "dgrad" in fam else "wgrad"
        nd = 3 if "3d" in fam else 2
        (oshape, odt), = WV.FAMILIES_V2[fam]["out_spec"](shape)
        return dict(m=WV.ConvGradModule(shape, op, nd, odt), ins=list(ins))

    def call(st):
        return [st["m"](*st["ins"])]

    return dict(kind="vendor", setup=setup, call=call, finish=_ident)


def _conv_units():
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "inputs", "expert_wrappers", "v2",
                     "cutlass_conv_units.json")
    try:
        import json
        return json.load(open(p))["units"]
    except OSError:
        return {}


def _module_side(fam):
    """Vendor reference of a batch-B3 family: the module's own composition on torch's kernels (cuDNN)."""
    def setup(ins, shape, lib=None):
        from harness import workloads as _W  # noqa: F401 (loads workloads_v2 in the order that file needs)
        from harness import workloads_v2 as WV
        F = WV.FAMILIES_V2[fam]
        return dict(m=F["module"](shape) if F.get("module_takes_shape") else F["module"](), ins=list(ins))

    def call(st):
        return [st["m"](*st["ins"])]

    return dict(kind="vendor", setup=setup, call=call, finish=_ident)


def _vendor(fam):
    return _conv_torch(fam) if fam.startswith(("v2c_dgrad", "v2c_wgrad")) else _module_side(fam)


for _u, _r in sorted(_conv_units().items()):
    SIDES_V2.setdefault(_r["family"], {"V_torch_cudnn": _vendor(_r["family"])})[f"E_{_u}"] = _conv_unit(_u, _r["family"])


# ---------------------------------------------------------------- convolution forward (batch B3, written 2026-11-29)
# Unit-test kernels: the generated wrappers above (cutlass_conv_units.json); the forward and transposed families' entries
# v2fwd_<unit>(int const* dims, x, w, y, bias, residual) ignore the epilogue inputs where the unit has no such epilogue.
# Example programs: one hand-written wrapper per example (inputs/expert_wrappers/v2/cutlass<NN>_*.cu), int <prefix>_run(the
# shape's ints..., pointers...), the example's own types copied from it; a wrapper refuses (returns 1) a problem its kernel
# cannot take (e.g. another epilogue than its own). The output is NaN-filled in setup, so an unwritten element fails.
def _out_alloc(fam):
    def alloc(ins, shape):
        from harness import workloads as _W  # noqa: F401
        from harness import workloads_v2 as WV
        (oshape, odt), = WV.FAMILIES_V2[fam]["out_spec"](shape)
        return [torch.full(oshape, float("nan"), dtype=odt, device=ins[0].device)]
    return alloc


def _deconv_to_dgrad_filter(ins, shape):   # [C, R, S, K] (kDeconv) -> [K, R, S, C], the forward filter a Dgrad kernel reads
    return [ins[0], ins[1].permute(3, 1, 2, 0), *ins[2:]]


_FWD_PTRS = lambda ins, outs: [ins[0], ins[1], outs[0], ins[2], ins[3]]  # noqa: E731
_B3_EXAMPLES = [  # (family, side, library, prefix, pointers, corpus, prep)
    ("v2d_fprop2d_f16f32", "E_cutlass16", "cutlass16_fprop", "v2ex16", _FWD_PTRS,
     "A29 examples/16_ampere_tensorop_conv2dfprop/ampere_tensorop_conv2dfprop.cu ImplicitGemm (Sm80, fp16 in, f32 out)", None),
    ("v2d_fprop2d_f16f32", "E_cutlass17", "cutlass17_fprop_bias", "v2ex17", _FWD_PTRS,
     "A43 examples/17_fprop_per_channel_bias/fprop_per_channel_bias.cu ImplicitGemm (LinearCombinationRelu, NoBetaScaling)", None),
    ("v2d_fprop2d_f32", "E_cutlass28", "cutlass28_3xtf32", "v2ex28", _FWD_PTRS,
     "A28 examples/28_ampere_3xtf32_fast_accurate_tensorop_fprop ImplicitGemm_3xTF32 (OpMultiplyAddFastF32)", None),
    ("v2d_deconv2d_f16", "E_cutlass34", "cutlass34_deconv", "v2ex34", _FWD_PTRS,
     "A25 examples/34_transposed_conv2d/34_transposed_conv2d.cu ImplicitGemm (strided Dgrad, fp16 accumulator)", _deconv_to_dgrad_filter),
    ("v2d_group2d_f16f32", "E_cutlass42", "cutlass42_group", "v2ex42", lambda ins, outs: [ins[0], ins[1], outs[0]],
     "A40 examples/42_ampere_tensorop_group_conv/ampere_tensorop_group_conv.cu (Sm80 group fprop)", None),
    ("v2d_depthwise2d_f16", "E_cutlass46", "cutlass46_depthwise", "v2ex46", lambda ins, outs: [ins[0], ins[1], outs[0]],
     "A38 examples/46_depthwise_simt_conv2dfprop/depthwise_simt_conv2dfprop.cu Direct2dConv (DepthwiseDirect2dConvFprop)", None),
    ("v2d_b2b2d_f16", "E_cutlass13_rf", "cutlass13_b2b", "v2ex13rf", lambda ins, outs: ins + outs,
     "A41 examples/13_two_tensor_op_fusion/fused_two_convs_f16_sm80_rf.cu B2bConv2dFprop", None),
    ("v2d_b2b2d_f16", "E_cutlass13_shmem", "cutlass13_b2b", "v2ex13shmem", lambda ins, outs: ins + outs,
     "A41 examples/13_two_tensor_op_fusion/fused_two_convs_f16_sm80_shmem.cu B2bConv2dFprop", None),
    ("v2d_ssr_fprop2d_f16", "E_cutlass25", "cutlass25_ssr", "v2ex25", lambda ins, outs: ins + outs,
     "A45 examples/25_ampere_fprop_mainloop_fusion/ampere_fprop_mainloop_fusion.cu ImplicitGemmFusion", None),
    ("v2d_ssr_fprop3d_f16", "E_cutlass25_3d", "cutlass25_ssr", "v2ex25_3d", lambda ins, outs: ins + outs,
     "A45 examples/25_ampere_fprop_mainloop_fusion/ampere_3d_fprop_mainloop_fusion.cu ImplicitGemmFusion (3-D)", None),
    ("v2c_ssr_wgrad2d_f16", "E_cutlass26", "cutlass26_ssr_wgrad", "v2ex26", lambda ins, outs: ins + outs,
     "A46 examples/26_ampere_wgrad_mainloop_fusion/ampere_wgrad_mainloop_fusion.cu ImplicitGemmFusion (Wgrad)", None),
]
for _fam, _side, _lib, _prefix, _ptrs, _corpus, _prep in _B3_EXAMPLES:
    SIDES_V2.setdefault(_fam, {"V_torch_cudnn": _module_side(_fam)})[_side] = _v2_cutlass(
        _lib, _prefix, None, lambda s: [int(x) for x in s], _ptrs, _out_alloc(_fam), _corpus, prep=_prep)


# ---------------------------------------------------------------- dense GEMM (batch B4, written 2026-11-30)
# Unit-test kernels: the generated wrappers inputs/expert_wrappers/v2/cutlass_gemm_<family>.cu (gen_gemm_wrappers.py;
# cutlass_gemm_units.json says which TEST block): v2gemm_<unit>(int const* dims, a, b, d), v2gelu_<unit>(dims, a, b, bias, z, t),
# v2grp_<unit>_setup(dims, a, b, d) in setup (untimed: the problem-size and pointer arrays a grouped GEMM's caller holds) and
# v2grp_<unit>_run() in the timed call. Example programs: hand-written entries (gen_gemm_examples.py), int <prefix>_run(the
# shape's ints..., pointers...). Float outputs are NaN-filled in setup and integer outputs set to the type's minimum, so an
# element the kernel does not write fails the check. The interleaved int8 unit (K0837) gets its operands reordered into its
# ColumnMajorInterleaved<32> / RowMajorInterleaved<32> layouts in setup and its output restored in finish, both untimed, as
# every side gets its native layout. Vendor reference: the module's composition on torch's kernels (cuBLAS); the s8 families
# through torch._int_mm (cuBLASLt's int8 GEMM), as torch's integer matmul does not run on CUDA.
def _fill(shape, dt, dev):
    if dt.is_floating_point:
        return torch.full(shape, float("nan"), dtype=dt, device=dev)
    if dt.is_complex:    # batch B5 (2026-12-01): complex outputs, NaN in both parts
        return torch.full(shape, complex(float("nan"), float("nan")), dtype=dt, device=dev)
    return torch.full(shape, torch.iinfo(dt).min, dtype=dt, device=dev)


def _out_all(fam, shape, dev):
    from harness import workloads as _W  # noqa: F401
    from harness import workloads_v2 as WV
    return [_fill(s, dt, dev) for s, dt in WV.FAMILIES_V2[fam]["out_spec"](shape)]


def _il_a(A):    # logical [M, K] -> ColumnMajorInterleaved<32> of extent {M, K}: offset (k/32) M 32 + m 32 + k%32
    M, K = A.shape
    return A.reshape(M, K // 32, 32).permute(1, 0, 2).contiguous()


def _il_b(B):    # logical [K, N] -> RowMajorInterleaved<32> of extent {K, N}: offset (k/32) N 32 + n 32 + k%32
    K, N = B.shape
    return B.reshape(K // 32, 32, N).permute(0, 2, 1).contiguous()


def _reorder_col32(B):
    """CUTLASS tools/util/include/cutlass/util/host_reorder.h reorder_column<32>, which the unit's testbed
    (test/unit/gemm/device/multistage_testbed_interleaved.h:190) applies to B before the interleaved int8 kernel: within each
    32-column block, column r = 8 h + 2 j + c moves to 8 j + 2 h + c (the kernel's epilogue then needs no shared-memory pass)."""
    K, N = B.shape
    n = torch.arange(N, device=B.device)
    r = n % 32
    f = (n - r) + ((r % 8) // 2) * 8 + (r // 8) * 2 + (r % 2)
    out = torch.empty_like(B)
    out[:, f] = B
    return out


def _gemm_unit(unit, rec, entry=None, grouped=False, lib_name=None, corpus=None):
    fam, kind = rec["family"], rec.get("kind", "g2x")
    entry = entry or rec["entry"]

    def setup(ins, shape, lib_path):
        from harness import workloads as _W  # noqa: F401
        from harness import workloads_v2 as WV
        ins = [t.contiguous() for t in ins]
        outs = _out_all(fam, shape, ins[0].device)
        if kind == "g2x_il":
            M, N, K, ta, tb, tc = [int(x) for x in shape[:6]]
            if M % 32 or N % 32 or K % 32:
                raise RuntimeError(f"{unit}: the interleaved-32 layouts need M, N, K multiples of 32 (1: the kernel refuses)")
            A, B = WV.gemm_logical(ins[0], ins[1], ta, tb)
            ins = [_il_a(A), _il_b(_reorder_col32(B))]
            outs = [torch.full((N // 32, M, 32), -128, dtype=torch.int8, device=ins[0].device)]
        lib = ctypes.CDLL(lib_path)
        dims = (ctypes.c_int * len(shape))(*[int(x) for x in shape])
        if grouped or kind == "grouped":
            su, run = getattr(lib, entry + "_setup"), getattr(lib, entry + "_run")
            su.argtypes, su.restype = [ctypes.c_void_p] * 4, ctypes.c_int
            run.argtypes, run.restype = [], ctypes.c_int
            rc = su(ctypes.cast(dims, ctypes.c_void_p), *[ctypes.c_void_p(t.data_ptr()) for t in (ins[0], ins[1], outs[0])])
            if rc != 0:
                raise RuntimeError(f"{entry}_setup returned {rc} (1: the kernel refuses this problem)")
            return dict(ins=ins, outs=outs, run=run, keep=(lib, dims))
        ptrs = ins + outs
        f = getattr(lib, entry)
        f.argtypes, f.restype = [ctypes.c_void_p] * (1 + len(ptrs)), ctypes.c_int
        return dict(ins=ins, outs=outs, f=f, dims=dims, ptrs=[ctypes.c_void_p(t.data_ptr()) for t in ptrs], keep=lib)

    def call(st):
        rc = st["run"]() if "run" in st else st["f"](ctypes.cast(st["dims"], ctypes.c_void_p), *st["ptrs"])
        if rc != 0:
            raise RuntimeError(f"{entry} returned {rc} (1: the kernel refuses this problem)")
        return list(st["outs"])

    def finish(raw, shape):
        if kind != "g2x_il":
            return raw
        M, N, K, ta, tb, tc = [int(x) for x in shape[:6]]
        D = raw[0].permute(1, 0, 2).reshape(M, N)      # ColumnMajorInterleaved<32> {M, N}: offset (n/32) M 32 + m 32 + n%32
        return [(D if tc else D.t()).contiguous()]

    return dict(kind="expert", setup=setup, call=call, finish=finish, lib=lib_name or rec["lib"], tuned_for="sm_80 family",
                static_class="sm80-native",
                provenance=("unit-test kernel type, harness-instantiated (inputs/expert_wrappers/v2/cutlass_gemm_%s.cu)" % fam
                            if lib_name is None else "harness-instantiated example (inputs/expert_wrappers/v2/%s.cu)" % lib_name),
                corpus=corpus or "CUTLASS %s (inputs/expert_wrappers/v2/cutlass_gemm_units.json: %s)" % (rec.get("source", "?"), unit))


def _gemm_units():
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "inputs", "expert_wrappers", "v2",
                     "cutlass_gemm_units.json")
    try:
        import json
        return json.load(open(p))["units"]
    except OSError:
        return {}


def _module_side_multi(fam):
    """Vendor reference of a batch-B4 family: the module's composition on torch's kernels (cuBLAS); tuple outputs as a list."""
    def setup(ins, shape, lib=None):
        from harness import workloads as _W  # noqa: F401
        from harness import workloads_v2 as WV
        return dict(m=WV.FAMILIES_V2[fam]["module"](shape), ins=list(ins))

    def call(st):
        o = st["m"](*st["ins"])
        return list(o) if isinstance(o, (tuple, list)) else [o]

    return dict(kind="vendor", setup=setup, call=call, finish=_ident)


def _int_mm_side(dt):
    """Vendor reference of the s8 families: torch._int_mm (cuBLASLt int8 GEMM with s32 results), then the contract's epilogue."""
    def setup(ins, shape, lib=None):
        return dict(ins=list(ins), shape=[int(x) for x in shape])

    def call(st):
        from harness import workloads as _W  # noqa: F401
        from harness import workloads_v2 as WV
        M, N, K, ta, tb, tc = st["shape"][:6]
        A, B = WV.gemm_logical(st["ins"][0], st["ins"][1], ta, tb)
        acc = torch._int_mm(A, B)
        if dt == "s8s32":
            d = acc
        elif dt == "s8f16":
            d = acc.to(torch.float16)
        else:
            d = torch.clamp(torch.round(acc.to(torch.float32) * 2.0 ** -st["shape"][6]), -128, 127).to(torch.int8)
        return [WV.gemm_store(d, tc)]

    return dict(kind="vendor", setup=setup, call=call, finish=_ident)


def _gemm_vendor(fam):
    return {"V_torch_int_mm": _int_mm_side(fam[len("v2e_gemm_"):])} if fam.startswith("v2e_gemm_s8") else \
        {"V_torch_cublas": _module_side_multi(fam)}


for _u, _r in sorted(_gemm_units().items()):
    SIDES_V2.setdefault(_r["family"], _gemm_vendor(_r["family"]))[f"E_{_u}"] = _gemm_unit(_u, _r)

_ABC = lambda ins, outs: [ins[0], ins[1], outs[0]]  # noqa: E731
_B4_EXAMPLES = [  # (family, side, library, prefix, pointers, corpus)
    ("v2e_gemm_f32", "E_cutlass14_tf32", "cutlass14_tf32", "v2ex14", _ABC,
     "examples/14_ampere_tf32_tensorop_gemm/ampere_tf32_tensorop_gemm.cu Gemm (TF32 tensor cores)"),
    ("v2e_gemm_f32", "E_cutlass27_3xtf32", "cutlass27_3xtf32", "v2ex27", _ABC,
     "examples/27_ampere_3xtf32_fast_accurate_tensorop_gemm Gemm_3xTF32 (OpMultiplyAddFastF32)"),
    ("v2e_gemm_f64", "E_cutlass18_affine2", "cutlass18_affine2", "v2ex18", _ABC,
     "examples/18_ampere_fp64_tensorop_affine2_gemm GemmUniversal (affine rank-2 layouts, DMMA)"),
    ("v2e_gemm_f64", "E_cutlass19_canonical", "cutlass19_canonical", "v2ex19", _ABC,
     "examples/19_tensorop_canonical warp-level GemmTensorOp kernel (27 x 31 x 17)"),
    ("v2e_gemm_kreduce_bf16", "E_cutlass23_kreduce", "cutlass23_kreduce", "v2ex23", lambda ins, outs: [ins[0], ins[1], outs[0], outs[1]],
     "examples/23_ampere_gemm_operand_reduction_fusion GemmWithKReduction (ReduceKForA)"),
    ("v2e_gemm_f16", "E_cutlass47_streamk", "cutlass47_streamk", "v2ex47sk", _ABC,
     "examples/47_ampere_gemm_universal_streamk DeviceGemmStreamK (ThreadblockSwizzleStreamK)"),
    ("v2e_gemm_bias_res2_f16", "E_cutlass47_res2", "cutlass47_res2", "v2ex47res2", lambda ins, outs: ins + outs,
     "examples/47_ampere_gemm_universal_streamk/ampere_gemm_universal_streamk_broadcast.cu EVT stream-K"),
    ("v2e_gemm_f16", "E_cute_sgemm_sm80", "cute_sgemm_sm80", "v2cute80", _ABC,
     "examples/cute/tutorial/sgemm_sm80.cu gemm_tn for half_t (SM80_16x8x16_F16F16F16F16_TN, cp.async)"),
]


def _b4_alloc(fam):
    return lambda ins, shape: _out_all(fam, shape, ins[0].device)


for _fam, _side, _lib, _prefix, _ptrs, _corpus in _B4_EXAMPLES:
    SIDES_V2.setdefault(_fam, _gemm_vendor(_fam))[_side] = _v2_cutlass(
        _lib, _prefix, None, lambda s: [int(x) for x in s], _ptrs, _b4_alloc(_fam), _corpus)
SIDES_V2.setdefault("v2e_grouped_f16", _gemm_vendor("v2e_grouped_f16"))["E_cutlass24_grouped"] = _gemm_unit(
    "K0465", {"family": "v2e_grouped_f16", "kind": "grouped"}, entry="v2ex24", grouped=True, lib_name="cutlass_v2/libcutlass24_grouped.so",
    corpus="examples/24_gemm_grouped/gemm_grouped.cu GemmGrouped (kDeviceOnly)")


# ---------------------------------------------------------------- beyond dense GEMM (batch B5, written 2026-12-01)
# Unit-test kernels: the generated wrappers inputs/expert_wrappers/v2/cutlass_b5_<family>.cu (gen_b5_wrappers.py;
# cutlass_b5_units.json says which TEST block): entries take the shape's ints as int const* and pointers; the 2:4 sparse units'
# setup (untimed) compresses A, their run is timed. Example programs: gen_b5_examples.py, int <prefix>_run(the shape's ints...,
# pointers...) or <prefix>_setup(int const* d, pointers...) + <prefix>_run(). Outputs are NaN-filled (integers: the type's
# minimum) in setup, so an unwritten element fails. Layouts a kernel takes natively (the int8 pairs' interleaved tensors and
# reordered columns, the blocked-ELL packing) are prepared in setup and the interleaved outputs restored in finish, both untimed,
# as every side gets its native layout; the SYRK sides' finish zeroes the triangle the kernels leave unwritten (the contract's
# zeros). Vendor references: the module's composition on torch's kernels (cuBLAS / cuDNN, TF32 off); torch._int_mm (cuBLASLt)
# for the integer GEMMs, whose int32 matmul torch does not run on CUDA; torch's semi-structured (2:4) sparse matmul for the 16-bit
# sparse families, where this torch build provides it (a refusal is recorded by tools/pair.py, not timed).
def _reorder_perm(n, I, device):
    """CUTLASS host_reorder.h reorder_column<I>: column (or output channel) n of a group of I moves to
    (n / I) I + ((n % (I / 4)) / 2) 8 + ((n % I) / (I / 4)) 2 + n % 2."""
    i = torch.arange(n, device=device)
    q = I // 4
    return (i // I) * I + ((i % q) // 2) * 8 + ((i % I) // q) * 2 + (i % 2)


def _reorder_cols(B, I):    # logical [K, N]: the runners' reorder_column<I> of B (b2b_interleaved_gemm_run.h:181-184)
    out = torch.empty_like(B)
    out[:, _reorder_perm(B.shape[1], I, B.device)] = B
    return out


def _reorder_k(w, I):       # filter [K, R, S, C]: reorder_convK<I, 32> permutes the output channels (b2b_interleaved_conv2d_run.h:530)
    out = torch.empty_like(w)
    out[_reorder_perm(w.shape[0], I, w.device)] = w
    return out


def _nc32hw32(x):           # NHWC -> TensorNCxHWx<32>: [N, C/32, H, W, 32]
    N, H, W, C = x.shape
    return x.reshape(N, H, W, C // 32, 32).permute(0, 3, 1, 2, 4).contiguous()


def _cxrskx32(w):           # [K, R, S, C] -> TensorCxRSKx<32>: [C/32, R, S, K, 32]
    K, R, S, C = w.shape
    return w.reshape(K, R, S, C // 32, 32).permute(3, 1, 2, 0, 4).contiguous()


def _b5_expert(lib, entry, ints, ptrs, alloc, corpus, prep=None, finish=None, setup_run=False, provenance=None, post=None):
    """A B5 CUTLASS wrapper entry in cutlass_v2/lib<lib>.so. ints(shape) -> the call's leading ints, or None: the entry takes the
    shape as int const*; ptrs(ins, outs) -> pointers (None for a null pointer); setup_run: <entry>_setup(int const* d, ptrs) in
    setup, <entry>_run() timed; post(outs, shape) -> outputs: work the contract needs after the kernel, inside the timed call
    (2026-12-02: the planar complex unit's fp32 planes converted to the contract's fp16)."""
    def setup(ins, shape, lib_path):
        if prep:
            ins = prep(list(ins), shape)
        ins = [t.contiguous() for t in ins]
        outs = alloc(ins, shape)
        pf = (lambda o, _s=list(shape): post(o, _s)) if post else None
        L = ctypes.CDLL(lib_path)
        dims = (ctypes.c_int * len(shape))(*[int(x) for x in shape])
        p = [ctypes.c_void_p(None) if t is None else ctypes.c_void_p(t.data_ptr()) for t in ptrs(ins, outs)]
        if setup_run:
            su, run = getattr(L, entry + "_setup"), getattr(L, entry + "_run")
            su.argtypes, su.restype = [ctypes.c_void_p] * (1 + len(p)), ctypes.c_int
            run.argtypes, run.restype = [], ctypes.c_int
            rc = su(ctypes.cast(dims, ctypes.c_void_p), *p)
            if rc != 0:
                raise RuntimeError(f"{entry}_setup returned {rc} (1: the kernel refuses this problem; 6: A lacks the 2:4 pattern)")
            return dict(ins=ins, outs=outs, run=run, post=pf, keep=(L, dims))
        f = getattr(L, entry)
        a_int = ints(shape) if ints else None
        if a_int is None:
            f.argtypes, f.restype = [ctypes.c_void_p] * (1 + len(p)), ctypes.c_int
            args = [ctypes.cast(dims, ctypes.c_void_p)] + p
        else:
            f.argtypes, f.restype = [ctypes.c_int] * len(a_int) + [ctypes.c_void_p] * len(p), ctypes.c_int
            args = list(a_int) + p
        return dict(ins=ins, outs=outs, f=f, args=args, post=pf, keep=(L, dims))

    def call(st):
        rc = st["run"]() if "run" in st else st["f"](*st["args"])
        if rc != 0:
            raise RuntimeError(f"{entry} returned {rc} (1: the kernel refuses this problem)")
        outs = list(st["outs"])
        return st["post"](outs) if st.get("post") else outs

    return dict(kind="expert", setup=setup, call=call, finish=(lambda raw, shape: finish(raw, shape)) if finish else _ident,
                lib=f"cutlass_v2/lib{lib}.so", tuned_for="sm_80 family", static_class="sm80-native",
                provenance=provenance or f"harness-instantiated (inputs/expert_wrappers/v2/{lib}.cu)", corpus=corpus)


def _syrk_finish(raw, shape):
    N, K, ta, tc, lower = [int(x) for x in shape[:5]]
    D = raw[0] if tc else raw[0].t()
    D = torch.tril(D) if lower else torch.triu(D)
    return [(D if tc else D.t()).contiguous()]


def _b5_alloc(fam):
    return lambda ins, shape: _out_all(fam, shape, ins[0].device)


def _b5_units():
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "inputs", "expert_wrappers", "v2",
                     "cutlass_b5_units.json")
    try:
        import json
        return json.load(open(p))["units"]
    except OSError:
        return {}


_B5_PTRS = {"guni": lambda ins, outs: [ins[0], ins[1], outs[0]], "g2x": lambda ins, outs: [ins[0], ins[1], outs[0]],
            "planar": lambda ins, outs: ins + outs, "rankk": lambda ins, outs: [ins[0], outs[0]],
            "symm": lambda ins, outs: [ins[0], ins[1], outs[0]], "trmm": lambda ins, outs: [ins[0], ins[1], outs[0]],
            "sparse": lambda ins, outs: [ins[0], ins[1], ins[2] if len(ins) > 2 else None, outs[0]]}


def _int_mm_sparse_side():
    """v2f_sparse_s8s32's vendor reference: torch._int_mm (cuBLASLt int8, dense) + C."""
    def setup(ins, shape, lib=None):
        from harness import workloads_v2 as WV
        M, N, K, ta, tb, tc = [int(x) for x in shape[:6]]
        A, B = WV.gemm_logical(ins[0], ins[1], ta, tb)
        return dict(A=A.contiguous(), B=B.contiguous(), c=ins[2], tc=tc)

    def call(st):
        from harness import workloads_v2 as WV
        return [WV.gemm_store(torch._int_mm(st["A"], st["B"]), st["tc"]) + st["c"]]

    return dict(kind="vendor", setup=setup, call=call, finish=_ident)


def _semi_structured_side(dt):
    """torch's semi-structured (2:4) sparse matmul: A compressed in setup (untimed), torch.mm timed."""
    def setup(ins, shape, lib=None):
        from torch.sparse import to_sparse_semi_structured
        M, N, K, ta, tb, tc = [int(x) for x in shape[:6]]
        A = (ins[0] if ta else ins[0].t()).contiguous()
        B = (ins[1] if tb else ins[1].t()).contiguous()
        return dict(A=to_sparse_semi_structured(A), B=B, tc=tc)

    def call(st):
        d = torch.mm(st["A"], st["B"])
        if dt == "f16f32":
            d = d.float()
        return [(d if st["tc"] else d.t()).contiguous()]

    return dict(kind="vendor", setup=setup, call=call, finish=_ident)


def _b2b_s8_int_mm_side():
    """v2f_b2b_gemm_s8's vendor reference: torch._int_mm (cuBLASLt int8) for both GEMMs, the contract's requantization between."""
    def setup(ins, shape, lib=None):
        x, w0, b0, w1, b1 = ins
        return dict(x=x, w0t=w0.t().contiguous(), b0=b0, w1t=w1.t().contiguous(), b1=b1, s0=int(shape[4]), s1=int(shape[5]))

    def call(st):
        from harness import workloads_v2 as WV
        h = WV._requant(torch._int_mm(st["x"], st["w0t"]), st["s0"], st["b0"])
        return [WV._requant(torch._int_mm(h, st["w1t"]), st["s1"], st["b1"])]

    return dict(kind="vendor", setup=setup, call=call, finish=_ident)


def _module_side_b5(fam):
    """Vendor reference of a batch-B5 family: the module's composition on torch's kernels (cuBLAS / cuDNN, TF32 off), whether the
    family's module takes the shape or not; tuple outputs as a list."""
    def setup(ins, shape, lib=None):
        from harness import workloads as _W  # noqa: F401
        from harness import workloads_v2 as WV
        F = WV.FAMILIES_V2[fam]
        return dict(m=F["module"](shape) if F.get("module_takes_shape") else F["module"](), ins=list(ins))

    def call(st):
        o = st["m"](*st["ins"])
        return list(o) if isinstance(o, (tuple, list)) else [o]

    return dict(kind="vendor", setup=setup, call=call, finish=_ident)


def _b5_vendor(fam):
    if fam == "v2f_sparse_s8s32":
        return {"V_torch_int_mm": _int_mm_sparse_side()}
    if fam == "v2f_b2b_gemm_s8":
        return {"V_torch_int_mm": _b2b_s8_int_mm_side()}
    v = {"V_torch": _module_side_b5(fam)}
    if fam in ("v2f_sparse_f16", "v2f_sparse_f16f32"):
        v["V_torch_sparse24"] = _semi_structured_side(fam[len("v2f_sparse_"):])
    return v


# The planar complex unit (K0505) writes fp32 planes whatever its template arguments name: GemmPlanarComplex takes its ElementC
# from its epilogue's output iterator (include/cutlass/gemm/kernel/gemm_planar_complex.h:71), whose element is the output op's
# ElementOutput, and the unit's output op is LinearCombinationPlanarComplex<float, 4, float, float> (the test file's "f16n" units
# included; the half_t given as ElementC does not reach the epilogue). Its D planes are therefore fp32 buffers, NaN-filled like
# every output (its epilogue skips C at beta 0: epilogue/threadblock/epilogue_planar_complex.h:252, is_source_needed), and the
# side converts them to the contract's dtype (fp16; round to nearest even, as an fp16 output op would) inside the timed call: the
# expert pays one elementwise pass per plane that an fp16 epilogue would not, so its time is an upper bound for that variant.
# (2026-12-02, smoke check3. This replaces the zero-filled fp16 outputs of 2026-12-01, whose diagnosis -- an epilogue that reads
# C at beta 0 -- was wrong: the NaN came from fp32 planes written into fp16 buffers of half their size.)
def _planar_f32_alloc(fam):
    def alloc(ins, shape):
        from harness import workloads as _W  # noqa: F401
        from harness import workloads_v2 as WV
        return [_fill(s, torch.float32, ins[0].device) for s, _dt in WV.FAMILIES_V2[fam]["out_spec"](shape)]
    return alloc


def _planar_to_contract(fam):
    def post(outs, shape):
        from harness import workloads as _W  # noqa: F401
        from harness import workloads_v2 as WV
        return [o.to(dt) for o, (_s, dt) in zip(outs, WV.FAMILIES_V2[fam]["out_spec"](shape))]
    return post


for _u, _r in sorted(_b5_units().items()):
    _planar = _r["kind"] == "planar"
    SIDES_V2.setdefault(_r["family"], _b5_vendor(_r["family"]))[f"E_{_u}"] = _b5_expert(
        f"cutlass_b5_{_r['family']}", _r["entry"], None, _B5_PTRS[_r["kind"]],
        _planar_f32_alloc(_r["family"]) if _planar else _b5_alloc(_r["family"]),
        "CUTLASS %s (inputs/expert_wrappers/v2/cutlass_b5_units.json: %s)" % (_r.get("source", "?"), _u),
        finish=_syrk_finish if _r["kind"] == "rankk" else None, setup_run=_r["kind"] == "sparse",
        post=_planar_to_contract(_r["family"]) if _planar else None,
        provenance="unit-test kernel type, harness-instantiated (inputs/expert_wrappers/v2/cutlass_b5_%s.cu)%s" % (
            _r["family"], "; the unit writes fp32 planes (its epilogue's output type), converted to the contract's fp16 inside "
                          "the timed call (an upper bound for an fp16-epilogue variant)" if _planar else ""))


# The int8 pairs' C1: example 13's runners pass bias1 as C1 "at stride 0" in the output's interleaved layout
# (b2b_interleaved_gemm_run.h:223, b2b_interleaved_conv2d_run.h), which in ColumnMajorInterleaved<32> / TensorNCxHWx<32> is no
# per-column broadcast (element (m, n) reads bias1[m 32 + n % 32], past the vector's end; the runner's reference reads the same
# way, so the example still reports a pass). The contract's per-channel b1 is therefore given as a full C1 in the output's layout,
# built in setup (untimed); the kernel reads it as its epilogue's source (beta1 1), as it would read a residual.
def _b2b_s8_gemm_prep(ins, shape):
    x, w0, b0, w1, b1 = ins
    M, N1 = int(shape[0]), int(shape[3])
    c1 = b1.reshape(N1 // 32, 1, 32).expand(N1 // 32, M, 32).contiguous()      # ColumnMajorInterleaved<32> {M, N1}
    return [_il_a(x), _il_b(_reorder_cols(w0.t().contiguous(), 16)), b0, _il_b(_reorder_cols(w1.t().contiguous(), 32)), c1]


def _b2b_s8_gemm_alloc(ins, shape):
    M, N1 = int(shape[0]), int(shape[3])
    return [torch.full((N1 // 32, M, 32), -128, dtype=torch.int8, device=ins[0].device)]   # ColumnMajorInterleaved<32> {M, N1}


def _b2b_s8_gemm_finish(raw, shape):
    M, N1 = int(shape[0]), int(shape[3])
    return [raw[0].permute(1, 0, 2).reshape(M, N1).contiguous()]


def _b2b_s8_conv_prep(ins, shape):
    x, w0, b0, w1, b1 = ins
    N, H, W, C, K0, K1 = [int(v) for v in shape[:6]]
    c1 = b1.reshape(1, K1 // 32, 1, 1, 32).expand(N, K1 // 32, H, W, 32).contiguous()   # TensorNCxHWx<32> {N, H, W, K1}
    return [_nc32hw32(x), _cxrskx32(_reorder_k(w0, 16)), b0, _cxrskx32(_reorder_k(w1, 32)), c1]


def _b2b_s8_conv_alloc(ins, shape):
    N, H, W, C, K0, K1 = [int(x) for x in shape[:6]]
    return [torch.full((N, K1 // 32, H, W, 32), -128, dtype=torch.int8, device=ins[0].device)]   # TensorNCxHWx<32>


def _b2b_s8_conv_finish(raw, shape):
    N, H, W, C, K0, K1 = [int(x) for x in shape[:6]]
    return [raw[0].permute(0, 2, 3, 1, 4).reshape(N, H, W, K1).contiguous()]


def _ell_pack(ins, shape):
    """Blocked-ELL packing of the dense A (example 43's format): per row block, the block columns of its nonzero blocks in
    ascending order (int32 [M / block, ell_cols / block]) and their values (fp16 [M, ell_cols])."""
    M, N, K, ta, tb, tc, ec, bs = [int(x) for x in shape[:8]]
    A = ins[0] if ta else ins[0].t()
    nb = ec // bs
    blk = A.reshape(M // bs, bs, K // bs, bs).permute(0, 2, 1, 3)                 # [M/bs, K/bs, bs, bs]
    nz = (blk != 0).flatten(2).any(2)                                              # [M/bs, K/bs]
    if not bool((nz.sum(1) <= nb).all()):
        raise RuntimeError("A has more nonzero blocks per row block than ell_cols / block")
    key = (~nz).to(torch.int64) * (K // bs) + torch.arange(K // bs, device=A.device)  # nonzero blocks first, ascending column
    idx = torch.sort(key, dim=1).values[:, :nb] % (K // bs)
    idx = torch.sort(idx, dim=1).values
    vals = blk[torch.arange(M // bs, device=A.device)[:, None], idx]               # [M/bs, nb, bs, bs]
    return [vals.permute(0, 2, 1, 3).reshape(M, ec).contiguous(), idx.to(torch.int32).contiguous(), ins[1]]


_SH = lambda n: (lambda s: [int(x) for x in s[:n]])  # noqa: E731
_B5_EXAMPLES = [  # (family, side, library, entry, ints, pointers, prep, alloc, finish, setup_run, corpus)
    ("v2f_b2b_gemm_f16", "E_cutlass13_gemm_rf", "cutlass13_b2b_gemm", "v2ex13g_rf_run", _SH(4), lambda i, o: i + o, None, None, None,
     False, "A41 examples/13_two_tensor_op_fusion/fused_two_gemms_f16_sm80_rf.cu B2bGemm (RF-resident)"),
    ("v2f_b2b_gemm_f16", "E_cutlass13_gemm_shmem", "cutlass13_b2b_gemm", "v2ex13g_shmem_run", _SH(4), lambda i, o: i + o, None, None,
     None, False, "A41 examples/13_two_tensor_op_fusion/fused_two_gemms_f16_sm80_shmem.cu B2bGemm (shared-memory-resident)"),
    ("v2f_b2b_grouped_f16", "E_cutlass13_grouped", "cutlass13_b2b_grouped", "v2ex13gr", None, lambda i, o: i + o, None, None, None,
     True, "A41 examples/13_two_tensor_op_fusion/fused_two_gemms_grouped_f16_sm80_rf.cu grouped B2bGemm"),
    ("v2f_b2b_gemm_s8", "E_cutlass13_s8_gemm_rf", "cutlass13_b2b_s8_gemm", "v2ex13s8g_rf_run", _SH(6), lambda i, o: i + o,
     _b2b_s8_gemm_prep, _b2b_s8_gemm_alloc, _b2b_s8_gemm_finish, False,
     "A42 examples/13_two_tensor_op_fusion/fused_two_gemms_s8_sm80_rf.cu interleaved B2bGemm"),
    ("v2f_b2b_gemm_s8", "E_cutlass13_s8_gemm_shmem", "cutlass13_b2b_s8_gemm", "v2ex13s8g_shmem_run", _SH(6), lambda i, o: i + o,
     _b2b_s8_gemm_prep, _b2b_s8_gemm_alloc, _b2b_s8_gemm_finish, False,
     "A42 examples/13_two_tensor_op_fusion/fused_two_gemms_s8_sm80_shmem.cu interleaved B2bGemm"),
    ("v2f_b2b2d_s8", "E_cutlass13_s8_conv_rf", "cutlass13_b2b_s8_conv", "v2ex13s8c_rf_run", _SH(8), lambda i, o: i + o,
     _b2b_s8_conv_prep, _b2b_s8_conv_alloc, _b2b_s8_conv_finish, False,
     "A42 examples/13_two_tensor_op_fusion/fused_two_convs_s8_sm80_rf.cu interleaved B2bConv2dFprop"),
    ("v2f_b2b2d_s8", "E_cutlass13_s8_conv_shmem", "cutlass13_b2b_s8_conv", "v2ex13s8c_shmem_run", _SH(8), lambda i, o: i + o,
     _b2b_s8_conv_prep, _b2b_s8_conv_alloc, _b2b_s8_conv_finish, False,
     "A42 examples/13_two_tensor_op_fusion/fused_two_convs_s8_sm80_shmem.cu interleaved B2bConv2dFprop"),
    ("v2f_sparse_s8s32", "E_cutlass15_visitor", "cutlass15_visitor", "v2ex15", None, lambda i, o: [i[0], i[1], i[2], o[0]], None,
     None, None, True, "A67 examples/15_ampere_sparse_tensorop_gemm/ampere_sparse_tensorop_gemm_with_visitor.cu SparseGemmWithVisitor"),
    ("v2f_cgemm_c64", "E_cutlass29_3xtf32", "cutlass29_3xtf32_cplx", "v2ex29_run", _SH(8), lambda i, o: [i[0], i[1], o[0]], None,
     None, None, False, "A64 examples/29_ampere_3xtf32_fast_accurate_tensorop_complex_gemm Gemm_3xTF32 (GemmComplex)"),
    ("v2f_syrk_f64", "E_cutlass31_syrk", "cutlass31_syrk", "v2ex31_run", _SH(5), lambda i, o: [i[0], o[0]], None, None, _syrk_finish,
     False, "A13 examples/31_basic_syrk/basic_syrk.cu RankK (f64 DMMA)"),
    ("v2f_trmm_f64", "E_cutlass32_trmm", "cutlass32_trmm", "v2ex32_run", _SH(8), lambda i, o: [i[0], i[1], o[0]], None, None, None,
     False, "A22 examples/32_basic_trmm/basic_trmm.cu Trmm (f64 DMMA)"),
    ("v2f_symm_f32", "E_cutlass33_symm", "cutlass33_symm", "v2ex33_run", _SH(7), lambda i, o: [i[0], i[1], o[0]], None, None, None,
     False, "A18 examples/33_ampere_3xtf32_tensorop_symm Symm_3xTF32"),
    ("v2f_ell_f16", "E_cutlass43_ell", "cutlass43_ell", "v2ex43_run", _SH(8), lambda i, o: [i[0], i[1], i[2], o[0]], _ell_pack, None,
     None, False, "A65 examples/43_ell_block_sparse_gemm/ell_block_sparse_gemm.cu EllGemm"),
    ("v2f_gather_conv3d_f32", "E_cutlass59_gather", "cutlass59_gather", "v2ex59_run", _SH(9), lambda i, o: i + o, None, None, None,
     False, "A54 examples/59_ampere_gather_scatter_conv (CuTe gather/scatter fprop, TF32 MMA)"),
]
for _fam, _side, _lib, _entry, _ints, _ptrs, _prep, _alloc, _fin, _sr, _corpus in _B5_EXAMPLES:
    SIDES_V2.setdefault(_fam, _b5_vendor(_fam))[_side] = _b5_expert(
        _lib, _entry if not _sr else _entry, _ints, _ptrs, _alloc or _b5_alloc(_fam), _corpus, prep=_prep, finish=_fin,
        setup_run=_sr, provenance="harness-instantiated example (inputs/expert_wrappers/v2/%s.cu)" % _lib)
