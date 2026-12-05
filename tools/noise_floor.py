#!/usr/bin/env python3
"""Summarize A/A timing records: the noise floor of the timing protocol on this node
(references/MEASUREMENT.md section 11).

Usage:
  noise_floor.py DIR [--config config/experiment.json] [--json OUT]

DIR holds aa/<wid>__<mode>.json, written by `run_workload.py ... --aa`. In such a record the sides
ran one identical program, each in its own processes and in ABBA order, so every ratio between two
sides is noise. Each later side is compared with each earlier one exactly as the gate compares a
candidate with a reference (evaluate_gate.Ratios and evaluate_gate.flagged), in both directions:

  half_ratios      [half a, half b] of median(test) / median(ref)
  overall          ratio of the medians over both halves (what M4's speedup is built from)
  m5_false_flag    the M5 noise rule would flag a slowdown although nothing changed
                   (above the limit in both halves, plus the resolution floor under 10 us)
  step             largest max/min among the calls of one process: a value far above 1 means the
                   kernel time changed level inside a process (for example a GPU clock change)

The summary counts false flags and gives the largest |overall - 1|. Exit code 0 always: this is a
report, not a gate.
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate_gate as G  # noqa: E402


def compare(rec, test, ref, thr):
    """The gate's view of side `test` against side `ref` of an A/A record."""
    pseudo = {"halves": {h: {"cand": rec["halves"][h][test], "v1": rec["halves"][h][ref]} for h in ("a", "b")}}
    flag, r = G.flagged(pseudo, "v1", thr)
    return {"test": test, "ref": ref, "half_ratios": [round(x, 4) for x in r.half], "overall": round(r.overall, 4),
            "ref_median_us": round(r.ref_med, 3), "m5_false_flag": bool(flag)}


def record_noise(rec, thr):
    if not rec.get("aa_test"):
        raise ValueError("not an A/A record (no aa_test field)")
    sides = [s for s in G.SIDES if rec["halves"]["a"].get(s) and rec["halves"]["b"].get(s)]
    if len(sides) < 2:
        raise ValueError("an A/A record needs two sides in both halves")
    pairs = []
    for i, ref in enumerate(sides):
        for test in sides[i + 1:]:
            pairs.append(compare(rec, test, ref, thr))
            pairs.append(compare(rec, ref, test, thr))
    step = max(max(rec["halves"][h][s]) / min(rec["halves"][h][s]) for h in ("a", "b") for s in sides)
    return {"workload": rec["workload"], "mode": rec["mode"], "sides": sides, "pairs": pairs, "step": round(step, 3),
            "ncu_clock_control": rec.get("ncu_clock_control"), "timing_backend": rec.get("timing_backend")}


def summarize(rows, thr, gain):
    pairs = [p for r in rows for p in r["pairs"]]
    devs = [abs(p["overall"] - 1.0) for p in pairs]
    half_devs = [abs(x - 1.0) for p in pairs for x in p["half_ratios"]]
    return {"records": len(rows), "comparisons": len(pairs),
            "m5_limit": thr, "m5_false_flags": sum(p["m5_false_flag"] for p in pairs),
            "m5_false_flag_records": sorted({f"{r['workload']}::{r['mode']}" for r in rows for p in r["pairs"] if p["m5_false_flag"]}),
            "max_overall_deviation": round(max(devs), 4) if devs else None,
            "max_half_deviation": round(max(half_devs), 4) if half_devs else None,
            "m4_gain_threshold": gain,
            "comparisons_beyond_m4_gain": sum(d >= gain - 1.0 for d in devs),
            "max_step_within_a_process": max((r["step"] for r in rows), default=None),
            "ncu_clock_control": sorted({str(r["ncu_clock_control"]) for r in rows})}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dir")
    ap.add_argument("--config", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config", "experiment.json"))
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    cfg = G.load(a.config)["merge_gate"]
    thr, gain = cfg["max_slowdown_vs_previous"], cfg["aggregate_geomean_min"]
    rows = []
    for p in sorted(glob.glob(os.path.join(a.dir, "aa", "*.json"))):
        rows.append(record_noise(G.load(p), thr))
    if not rows:
        raise SystemExit(f"no A/A records under {os.path.join(a.dir, 'aa')}")
    out = {"records": rows, "summary": summarize(rows, thr, gain)}
    for r in rows:
        print(json.dumps(r))
    print(json.dumps({"summary": out["summary"]}))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
