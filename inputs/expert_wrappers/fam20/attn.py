"""Attention drivers for fam11 (prefill forward), fam09 (decode), fam20 (backward). fp16, non-causal,
scale 1/sqrt(D). Case tensors are [B, H, S, D]; each side gets its native layout before the
timed range, and outputs are converted back to [B, H, S, D] for the check (Amendment 3, A3.4).

Usage: python -I attn.py --impl <impl> --case <case_dir> --mode {check,time}
                        [--out a.bin[,b.bin,c.bin]] [--calls N] [--warmup W]
Impls:
  fa2_fwd              flash_attn_func (FA2, .venv_fa2)                         fam11
  fa2_kvcache_ns<n>    flash_attn_with_kvcache(num_splits=n); n = 0 is FA2's own heuristic   fam09
  fa2_bwd              FA2 backward kernels (_flash_attn_backward), forward run before the range   fam20 (before A7)
  fa2_fwdbwd           FA2 forward then backward, both inside the range (Amendment 7)   fam20
  fi_prefill           flashinfer.single_prefill_with_kv_cache(backend="fa2"), B = 1 only   fam11
  fi_decode            flashinfer.single_decode_with_kv_cache, B = 1 only        fam09
  sdpa_<backend>       torch SDPA with one backend (flash, efficient, cudnn)     fam11, fam09
  sdpa_bwd_<backend>   torch.autograd.grad through SDPA with one backend         fam20 (before A7)
  sdpa_fwdbwd_<backend>  SDPA forward and torch.autograd.grad, both inside the range (A7)   fam20
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import workloads as W  # noqa: E402

ap = argparse.ArgumentParser()
for k in ("--impl", "--case", "--mode"):
    ap.add_argument(k, required=True)
ap.add_argument("--out")
ap.add_argument("--calls", type=int, default=10)
ap.add_argument("--warmup", type=int, default=3)
a = ap.parse_args()

meta = json.load(open(os.path.join(a.case, "case.json")))
ins = [W.load_bin(m["file"], m["shape"], torch.float16).cuda() for m in meta["inputs"]]
q, k, v = ins[:3]
B, H, Sq, D = q.shape
imp = a.impl
res = {}


def bshd(t):  # [B, H, S, D] -> [B, S, H, D] contiguous
    return t.transpose(1, 2).contiguous()


if imp == "fa2_fwd" or imp.startswith("fa2_kvcache_ns"):
    from flash_attn import flash_attn_func, flash_attn_with_kvcache
    q_, k_, v_ = bshd(q), bshd(k), bshd(v)
    if imp == "fa2_fwd":
        def call():
            res["o"] = flash_attn_func(q_, k_, v_)
    else:
        ns = int(imp[len("fa2_kvcache_ns"):])

        def call():
            res["o"] = flash_attn_with_kvcache(q_, k_, v_, num_splits=ns)

    def outputs():
        return [res["o"].transpose(1, 2)]
elif imp == "fa2_bwd":
    from flash_attn.flash_attn_interface import _flash_attn_backward, _flash_attn_forward
    do = ins[3]
    q_, k_, v_, do_ = bshd(q), bshd(k), bshd(v), bshd(do)
    sc = D ** -0.5
    o_, lse, _, _ = _flash_attn_forward(q_, k_, v_, 0.0, sc, False, -1, -1, 0.0, None, False)
    dq_, dk_, dv_ = torch.empty_like(q_), torch.empty_like(k_), torch.empty_like(v_)

    def call():
        _flash_attn_backward(do_, q_, k_, v_, o_, lse, dq_, dk_, dv_, 0.0, sc, False, -1, -1, 0.0, None, False)

    def outputs():
        return [dq_.transpose(1, 2), dk_.transpose(1, 2), dv_.transpose(1, 2)]
elif imp == "fa2_fwdbwd":
    from flash_attn.flash_attn_interface import _flash_attn_backward, _flash_attn_forward
    do = ins[3]
    q_, k_, v_, do_ = bshd(q), bshd(k), bshd(v), bshd(do)
    sc = D ** -0.5
    dq_, dk_, dv_ = torch.empty_like(q_), torch.empty_like(k_), torch.empty_like(v_)

    def call():
        o_, lse, _, _ = _flash_attn_forward(q_, k_, v_, 0.0, sc, False, -1, -1, 0.0, None, False)
        _flash_attn_backward(do_, q_, k_, v_, o_, lse, dq_, dk_, dv_, 0.0, sc, False, -1, -1, 0.0, None, False)

    def outputs():
        return [dq_.transpose(1, 2), dk_.transpose(1, 2), dv_.transpose(1, 2)]
elif imp in ("fi_prefill", "fi_decode"):
    import flashinfer
    if B != 1:
        sys.exit(3)  # single-request API; the runner marks B > 1 as not applicable before calling
    k_, v_ = k[0].transpose(0, 1).contiguous(), v[0].transpose(0, 1).contiguous()  # [Sk, H, D] (NHD)
    if imp == "fi_prefill":
        q_ = q[0].transpose(0, 1).contiguous()  # [Sq, H, D]

        def call():
            res["o"] = flashinfer.single_prefill_with_kv_cache(q_, k_, v_, causal=False, backend="fa2")

        def outputs():
            return [res["o"].transpose(0, 1).unsqueeze(0)]
    else:
        q_ = q[0, :, 0, :].contiguous()  # [H, D]

        def call():
            res["o"] = flashinfer.single_decode_with_kv_cache(q_, k_, v_)

        def outputs():
            return [res["o"].unsqueeze(0).unsqueeze(2)]
elif imp.startswith("sdpa_bwd_") or imp.startswith("sdpa_"):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    be = {"flash": SDPBackend.FLASH_ATTENTION, "efficient": SDPBackend.EFFICIENT_ATTENTION,
          "cudnn": SDPBackend.CUDNN_ATTENTION}[imp.split("_")[-1]]
    F = torch.nn.functional.scaled_dot_product_attention
    if imp.startswith("sdpa_fwdbwd_"):
        qf, kf, vf = (t.clone().requires_grad_(True) for t in (q, k, v))

        def call():
            with sdpa_kernel([be]):
                res["g"] = torch.autograd.grad(F(qf, kf, vf), (qf, kf, vf), ins[3])

        def outputs():
            return list(res["g"])
    elif imp.startswith("sdpa_bwd_"):
        qg, kg, vg = (t.clone().requires_grad_(True) for t in (q, k, v))
        with sdpa_kernel([be]):
            o = F(qg, kg, vg)

        def call():
            res["g"] = torch.autograd.grad(o, (qg, kg, vg), ins[3], retain_graph=True)

        def outputs():
            return list(res["g"])
    else:
        def call():
            with sdpa_kernel([be]):
                res["o"] = F(q, k, v)

        def outputs():
            return [res["o"]]
else:
    sys.exit(f"unknown impl {imp}")

if a.mode == "check":
    call()
    torch.cuda.synchronize()
    for t, p in zip(outputs(), a.out.split(",")):
        W.save_bin(t.contiguous().cpu(), p)
    print(json.dumps(dict(impl=imp, mode="check", out=a.out)))
else:
    for _ in range(a.warmup):
        call()
    torch.cuda.synchronize()
    # autograd runs backward kernels on its device thread, outside this thread's NVTX range; for
    # sdpa_bwd_* the runner profiles between cudaProfilerStart/Stop instead (process-wide).
    torch.cuda.profiler.start()
    torch.cuda.nvtx.range_push("timed")
    for _ in range(a.calls):
        call()
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()
    torch.cuda.profiler.stop()
    print(json.dumps(dict(impl=imp, mode="time", calls=a.calls, warmup=a.warmup)))
