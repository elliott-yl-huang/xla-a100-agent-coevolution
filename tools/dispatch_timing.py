#!/usr/bin/env python3
"""Per-dispatch timing of one program, one dispatch at a time (references/MEASUREMENT.md section 6).

  dispatch_timing.py WID --build SNAPSHOT --out DIR [--mode cold|warm] [--compare TIMING_JSON]

For the S0 check of the whole-model timing shortcut. The workload must already have passed its
oracle check on BUILD (run_workload.py; compile, check and kernel-count results are reused from
artifacts/). The kernel sequence of one call comes from the 2x kernel-count run. For every
distinct kernel name N, launched m times per call and s times during setup, ncu profiles only N:
  --kernel-name N --launch-skip s + 3m --launch-count 10m
around 3 warm-up and 10 timed calls, as half a, then again as half b. The other kernels run
unprofiled. Writes DIR/<wid>/dispatch_timing_<mode>.json (never overwritten).

--compare takes a whole-forward timing record written by run_workload.py --dispatches for the
same program (side v1). The comparison follows MEASUREMENT.md section 6:
  - totals: the sum of per-dispatch medians against the whole-forward median, which must agree
    within the whole-forward half-to-half spread;
  - per dispatch: the filtered median against the whole-forward per-kernel median, at most 5% apart.
It reports the result; the shortcut still needs the user's approval.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_workload as RW  # noqa: E402
from harness import common as C  # noqa: E402


def median(v):
    v = sorted(v)
    n = len(v)
    return None if n == 0 else (v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2)


def kernel_sequence(wid, meta):
    """(setup names, one call's names) from the cached 2x kernel-count run."""
    base = os.path.join(C.ART, "counts", C.safe(wid), f"{meta['xla_sha256'][:32]}_{meta['compiler_sha256'][:12]}")
    cnt = C.load_json(base + ".json")
    if not cnt or not cnt.get("ok"):
        raise SystemExit(f"{wid}: no valid kernel count for this program; run run_workload.py with --steps check,count first")
    rows = C.parse_ncu(base + "_2x.csv")
    k, setup = cnt["k"], cnt["setup"]
    if len(rows) != setup + 2 * k:
        raise SystemExit(f"{wid}: 2x count log has {len(rows)} rows, expected {setup + 2 * k}")
    return [r["kernel"] for r in rows[:setup]], [r["kernel"] for r in rows[-k:]]


def time_one(case_dir, meta, name, m, s, mode, logbase):
    csvf = logbase + ".csv"
    extra = ["--kernel-name", name, "--launch-skip", str(s + C.WARMUP * m), "--launch-count", str(C.CALLS * m)]
    cmd = C.ncu_cmd(mode, csvf, extra) + RW.bench_cmd(meta, case_dir, C.WARMUP + C.CALLS)
    r = C.capped("other", logbase + ".log", cmd, env_vars=C.side_env(meta["side"]))
    if r["precheck_failed"]:
        raise SystemExit("capped precheck failed; nothing recorded, retry later")
    rows = C.parse_ncu(csvf) if r["rc"] == 0 else []
    ok = len(rows) == C.CALLS * m and all(x["kernel"] == name for x in rows)
    per_call = [sum(x["us"] for x in rows[i * m:(i + 1) * m]) for i in range(C.CALLS)] if ok else []
    return {"ok": ok, "rc": r["rc"], "n_rows": len(rows), "per_call_us": per_call, "csv": csvf}


def compare(rec, whole):
    w_a, w_b = whole["halves"]["a"]["v1"], whole["halves"]["b"]["v1"]
    w_med = median(w_a + w_b)
    spread = abs(median(w_a) - median(w_b))
    f_total = sum(median(d["a"] + d["b"]) for d in rec["dispatches"].values())
    per = {}
    for n, d in rec["dispatches"].items():
        wd = whole.get("dispatches", {}).get(n)
        if wd is None:
            per[n] = {"error": "not in the whole-forward record"}
            continue
        wm = median(wd["a"]["v1"] + wd["b"]["v1"])
        fm = median(d["a"] + d["b"])
        per[n] = {"whole_us": wm, "filtered_us": fm, "rel_diff": (fm - wm) / wm if wm else None}
    diffs = [abs(v["rel_diff"]) for v in per.values() if v.get("rel_diff") is not None]
    missing = [n for n, v in per.items() if "error" in v]
    return {"whole_median_us": w_med, "whole_half_spread_us": spread, "filtered_total_us": f_total,
            "total_within_spread": abs(f_total - w_med) <= spread, "max_dispatch_rel_diff": max(diffs) if diffs else None,
            "dispatches_within_5pct": bool(diffs) and max(diffs) <= 0.05 and not missing, "missing": missing,
            "per_dispatch": per,
            "consistent": abs(f_total - w_med) <= spread and bool(diffs) and max(diffs) <= 0.05 and not missing}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("wid")
    ap.add_argument("--build", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="cold", choices=["cold", "warm"])
    ap.add_argument("--compare")
    a = ap.parse_args(argv)
    build = os.path.abspath(a.build)
    dest = os.path.join(a.out, C.safe(a.wid), f"dispatch_timing_{a.mode}.json")
    if os.path.exists(dest):
        raise SystemExit(f"{dest} exists; records are not overwritten")
    case_dir, mlir = RW.prepare(a.wid)
    meta = RW.compile_side(build, mlir, C.experiment()["model_suite"]["eligibility"]["compile_timeout_s"])
    if not meta["program"]:
        raise SystemExit(f"{a.wid}: does not compile on {build}")
    if C.timing_backend() != "ncu":
        raise SystemExit("per-dispatch timing needs ncu (config/environment.json timing_backend)")
    setup_names, call_names = kernel_sequence(a.wid, meta)
    rec = {"wid": a.wid, "build": build, "xla_sha256": meta["xla_sha256"], "compiler_sha256": meta["compiler_sha256"],
           "mode": a.mode, "kernels_per_call": len(call_names), "utc_start": C.utc(), "dispatches": {}}
    wdir = os.path.join(a.out, C.safe(a.wid), f"dispatch_logs_{a.mode}")
    os.makedirs(wdir, exist_ok=True)
    for i, name in enumerate(sorted(set(call_names))):
        m, s = call_names.count(name), setup_names.count(name)
        d = {"m": m, "setup_launches": s}
        for half in ("a", "b"):
            t = time_one(case_dir, meta, name, m, s, a.mode, os.path.join(wdir, f"{i:04d}_{half}"))
            if not t["ok"]:
                raise SystemExit(f"{name}: filtered ncu run failed ({t}); nothing recorded")
            d[half] = t["per_call_us"]
        rec["dispatches"][name] = d
        print(json.dumps({"dispatch": name, "m": m, "median_us": median(d["a"] + d["b"])}), flush=True)
    rec["utc_end"] = C.utc()
    if a.compare:
        rec["comparison"] = compare(rec, C.load_json(a.compare))
        rec["compared_with"] = os.path.abspath(a.compare)
        cmp_ = rec["comparison"]
        print(json.dumps({k: cmp_[k] for k in ("whole_median_us", "whole_half_spread_us", "filtered_total_us",
                                               "max_dispatch_rel_diff", "missing", "consistent")}))
    C.write_json_new(dest, rec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
