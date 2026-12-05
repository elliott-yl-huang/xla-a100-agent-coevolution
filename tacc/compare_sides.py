#!/usr/bin/env python3
"""Run the compiled programs of two sides on the same inputs and compare their outputs element by element.

  python tacc/compare_sides.py <runs dir of tools/run_workload.py> <side a> <side b> <out.json> <wid>...

Why: the oracle check reports each output's largest error against the float64 reference. For fp16
outputs that error is set by the rounding of one element, so two different programs usually show the
same value to every digit. That says both are correct; it does not say how close they are to each
other. This script says it: how many elements differ, and by how much (for floating-point outputs also
in units of the last place). Each workload must have been run before (run.json names both sides'
compiled programs); nothing is compiled or timed, and no record of the harness is written.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from harness import common as C  # noqa: E402

NP = {"torch.float16": np.float16, "torch.float32": np.float32, "torch.float64": np.float64,
      "torch.int8": np.int8, "torch.int32": np.int32, "torch.int64": np.int64, "torch.bool": np.bool_}
BITS = {np.float16: (np.int16, 15), np.float32: (np.int32, 31), np.float64: (np.int64, 63)}


def ordered(x):
    """Bit patterns of a floating-point array as integers that grow with the value, so that the
    difference of two of them is their distance in units of the last place."""
    it, sign = BITS[x.dtype.type]
    b = x.view(it).astype(np.int64)
    return np.where(b < 0, -(b & ((1 << sign) - 1)), b)


def compare(pa, pb, dtype):
    a, b = np.fromfile(pa, dtype=dtype), np.fromfile(pb, dtype=dtype)
    if a.shape != b.shape:
        return {"elements": [int(a.size), int(b.size)], "same_size": False}
    res = {"elements": int(a.size), "same_size": True, "bit_identical": bool(a.tobytes() == b.tobytes())}
    if dtype in BITS:
        fin = np.isfinite(a) & np.isfinite(b)
        res["non_finite"] = [int((~np.isfinite(a)).sum()), int((~np.isfinite(b)).sum())]
        d = np.abs(a.astype(np.float64) - b.astype(np.float64))[fin]
        ulp = np.abs(ordered(a) - ordered(b))[fin]
        res.update(differing_elements=int((ulp != 0).sum()), max_abs_difference=float(d.max()) if d.size else 0.0,
                   max_difference_in_ulp=int(ulp.max()) if ulp.size else 0,
                   elements_by_ulp={str(k): int((ulp == k).sum()) for k in (1, 2, 3)},
                   elements_over_3_ulp=int((ulp > 3).sum()),
                   largest_magnitude=float(np.abs(a.astype(np.float64))[fin].max()) if fin.any() else None)
    else:
        res["differing_elements"] = int((a != b).sum())
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs")
    ap.add_argument("side_a")
    ap.add_argument("side_b")
    ap.add_argument("out")
    ap.add_argument("wids", nargs="+")
    a = ap.parse_args(argv)
    res = {"runs": os.path.abspath(a.runs), "sides": [a.side_a, a.side_b], "utc": C.utc(), "workloads": []}
    work = os.path.splitext(os.path.abspath(a.out))[0] + "_work"
    os.makedirs(work, exist_ok=True)
    for wid in a.wids:
        with open(os.path.join(a.runs, C.safe(wid), "run.json")) as f:
            run = json.load(f)
        with open(os.path.join(run["case_dir"], "case.json")) as f:
            specs = json.load(f)["outputs"]
        row = {"wid": wid, "sides": {}, "outputs": []}
        files = {}
        for s in (a.side_a, a.side_b):
            side = run["sides"][s]
            program = os.path.join(C.ART, "compile", side["compile_key"][:32], "program")
            prefix = os.path.join(work, f"{C.safe(wid)}_{s}_out")
            r = C.capped("other", os.path.join(work, f"{C.safe(wid)}_{s}.log"),
                         C.side_cmd(side["build"], "run", program, run["case_dir"], prefix), env_vars=C.side_env(side["build"]))
            files[s] = [f"{prefix}{k}.bin" for k in range(len(specs))]
            row["sides"][s] = {"rc": r["rc"], "program": program, "xla_sha256": side["xla_sha256"]}
        ran = all(v["rc"] == 0 for v in row["sides"].values()) and all(os.path.exists(p) for fs in files.values() for p in fs)
        if ran:
            for k, spec in enumerate(specs):
                c = compare(files[a.side_a][k], files[a.side_b][k], NP[spec["dtype"]])
                c.update(output=k, dtype=spec["dtype"], shape=spec["shape"])
                row["outputs"].append(c)
        for fs in files.values():
            for p in fs:
                if os.path.exists(p):
                    os.remove(p)
        row["both_ran"] = ran
        res["workloads"].append(row)
        print(json.dumps({"wid": wid, "both_ran": ran,
                          "outputs": [{k: o.get(k) for k in ("bit_identical", "elements", "differing_elements", "max_difference_in_ulp", "max_abs_difference")}
                                      for o in row["outputs"]]}), flush=True)
    res["all_ran"] = all(w["both_ran"] for w in res["workloads"])
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    return 0 if res["all_ran"] else 1


if __name__ == "__main__":
    sys.exit(main())
