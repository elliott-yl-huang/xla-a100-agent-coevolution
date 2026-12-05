"""Check one side's outputs against the case's float64 oracle with the contract's rule.

Usage: python -I check.py <case_dir> <out0.bin> [<out1.bin> ...]
Prints one JSON line; key "passed" decides.

Kernel workloads use the family's check from harness/workloads.py. Model workloads (case.json has
"model": true) use the rule written by tools/models.py at prepare time: every output finite and
relative Frobenius error <= tolerance.rel_fro_max (2 x the torch float32 error + 1e-5).
"""
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from harness import workloads as W  # noqa: E402

DT = {"torch.bfloat16": torch.bfloat16, "torch.float16": torch.float16, "torch.float32": torch.float32,
      "torch.float64": torch.float64, "torch.int8": torch.int8, "torch.int32": torch.int32, "torch.int64": torch.int64,
      "torch.float8_e4m3fn": torch.float8_e4m3fn, "torch.bool": torch.bool,
      # batch B5 (2026-12-01): unsigned 8-bit and complex inputs and outputs
      "torch.uint8": torch.uint8, "torch.complex64": torch.complex64, "torch.complex128": torch.complex128}


def model_check(meta, outs):
    tol = meta["tolerance"]["rel_fro_max"]
    res = []
    for o, r in zip(outs, meta["refs"]):
        ref = W.load_bin(r["file"], r["shape"], torch.float64)
        spec = meta["outputs"][len(res)]
        got = W.load_bin(o, spec["shape"], DT[spec["dtype"]]).double()
        finite = bool(torch.isfinite(got).all())
        den = float(ref.norm())
        rel = float((got - ref).norm()) / den if den > 0 else float((got - ref).norm())
        res.append(dict(finite=finite, rel_fro=rel, max_abs_err=float((got - ref).abs().max()) if got.numel() else 0.0))
    ok = len(res) == len(meta["refs"]) and all(x["finite"] and x["rel_fro"] <= tol for x in res)
    return dict(passed=ok, rule=f"finite and rel_fro <= {tol:.3g}", per_output=res)


def main():
    d, outs = sys.argv[1], sys.argv[2:]
    with open(os.path.join(d, "case.json")) as f:
        meta = json.load(f)
    if meta.get("model"):
        print(json.dumps(model_check(meta, outs)))
        return
    F = W.FAMILIES[meta["family"]]
    spec = F["out_spec"](meta["shape"])
    refs = [W.load_bin(r["file"], r["shape"], torch.float64) for r in meta["refs"]]
    got = [W.load_bin(p, s, dt) for p, (s, dt) in zip(outs, spec)]
    inp = [W.load_bin(m["file"], m["shape"], DT[m["dtype"]]) for m in meta["inputs"]]
    kw = {"extra": meta["extra"]} if "extra" in meta else {}
    r = F["check"](got, refs, inp, **kw)
    r = {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in r.items()}
    print(json.dumps(r))


if __name__ == "__main__":
    main()
