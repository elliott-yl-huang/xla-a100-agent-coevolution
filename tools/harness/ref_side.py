"""Run one reference or expert side of a pairing. Runs in the "main" venv (torch with CUDA), -I.

  ref_side.py list  FAMILY [--expert-builds DIR]
  ref_side.py run   FAMILY SIDE CASE_DIR OUT_PREFIX [--expert-builds DIR]
  ref_side.py bench FAMILY SIDE CASE_DIR [--expert-builds DIR] --iters N [--wall-json FILE]

The interface of run and bench is the one of harness/xla_side.py, so tools/pair.py checks, counts
and times every side the same way: one process, N synchronised calls, kernels counted from a
1-call and a 2-call run. Preparation of inputs (layout, dtype) happens before the first call, as
the contracts require; it is launched before the profiled range and counted as setup.
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from harness import references as R  # noqa: E402
from harness import workloads as W  # noqa: E402


def sync():
    """Wait for the GPU. W.DEV is "cpu" only in local tests of the harness, where there is nothing to wait for."""
    if W.DEV == "cuda":
        torch.cuda.synchronize()

DT = {"torch.bfloat16": torch.bfloat16, "torch.float16": torch.float16, "torch.float32": torch.float32,
      "torch.float64": torch.float64, "torch.int8": torch.int8, "torch.int32": torch.int32, "torch.int64": torch.int64,
      "torch.float8_e4m3fn": torch.float8_e4m3fn,
      # batch B5 (2026-12-01): unsigned 8-bit and complex inputs
      "torch.uint8": torch.uint8, "torch.complex64": torch.complex64, "torch.complex128": torch.complex128}


def load(case_dir, family, side, expert_builds):
    with open(os.path.join(case_dir, "case.json")) as f:
        case = json.load(f)
    ok, missing = R.sides(family, expert_builds)
    if side not in ok:
        raise SystemExit(f"{family}: no side {side!r} (not built: {missing})")
    s = ok[side]
    ins = [W.load_bin(m["file"], m["shape"], DT[m["dtype"]]).to(W.DEV) for m in case["inputs"]]
    st = s["setup"](ins, case["shape"], s["lib_path"]) if s["kind"] == "expert" else s["setup"](ins, case["shape"])
    sync()
    return case, s, st


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("list", "run", "bench"):
        p = sub.add_parser(name)
        p.add_argument("family")
        if name != "list":
            p.add_argument("side")
            p.add_argument("case")
        if name == "run":
            p.add_argument("out_prefix")
        if name == "bench":
            p.add_argument("--iters", type=int, required=True)
            p.add_argument("--wall-json")
        p.add_argument("--expert-builds")
    a = ap.parse_args(argv)
    if a.cmd == "list":
        ok, missing = R.sides(a.family, a.expert_builds)
        print(json.dumps({"family": a.family,
                          "sides": {k: {x: v[x] for x in ("kind", "tuned_for", "static_class", "provenance", "corpus", "lib_path") if x in v}
                                    for k, v in ok.items()}, "not_built": missing}))
        return 0
    case, s, st = load(a.case, a.family, a.side, a.expert_builds)
    if a.cmd == "run":
        raw = s["call"](st)
        sync()
        outs = s["finish"](raw, case["shape"])
        spec = case["outputs"]
        if len(outs) != len(spec):
            raise SystemExit(f"side returned {len(outs)} outputs, the contract has {len(spec)}")
        for i, (o, sp) in enumerate(zip(outs, spec)):
            if list(o.shape) != list(sp["shape"]) or str(o.dtype) != sp["dtype"]:
                raise SystemExit(f"output {i}: {list(o.shape)} {o.dtype}, the contract says {sp['shape']} {sp['dtype']}")
            W.save_bin(o, f"{a.out_prefix}{i}.bin")
        print(json.dumps({"outputs": len(outs)}))
        return 0
    walls = []
    for _ in range(a.iters):
        t = time.perf_counter()
        s["call"](st)
        sync()
        walls.append((time.perf_counter() - t) * 1e6)
    if a.wall_json:
        with open(a.wall_json, "w") as f:
            json.dump({"iters": a.iters, "per_call_wall_us": walls}, f)
    print(json.dumps({"iters": a.iters}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
