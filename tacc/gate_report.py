#!/usr/bin/env python3
"""Per-workload figures of a runs directory of tools/run_workload.py, for a gate decision or an experiment
write-up (no GPU; reads records only).

    python tacc/gate_report.py <runs dir> <reference side> <tested side> [--kernels REGEX]

One JSON line per workload that has both sides:
  changed, passed            from identity.json and the check records
  cold, warm                 median time of each side in µs over both ABBA halves, the speed-up reference /
                             tested, and the speed-up of each half (from <runs>/timing/<wid>__<mode>.json)
  kernels                    per side: kernels per call and the time of the kernels whose name matches REGEX
                             (default ^fusion: the non-GEMM fusions), with block and grid sizes, from the
                             per-kernel ncu files of the cold runs
  xla_compile_s              XLA's own compile time of each side's compile record, and how many instructions
                             that compile tuned itself (a seeded compile of unchanged instructions tunes none)
  buffer_bytes               total bytes of XLA's memory-usage report per side

The evaluator (tools/evaluate_gate.py) decides the gate; this only lays the same records out for reading."""
import csv
import glob
import json
import os
import re
import statistics
import sys


def med(xs):
    return statistics.median(xs) if xs else None


def timing(runs, safe, mode, ref, tst):
    p = os.path.join(runs, "timing", f"{safe}__{mode}.json")
    if not os.path.exists(p):
        return None
    rec = json.load(open(p))
    h = rec.get("halves", {})
    if not all(s in h.get(x, {}) for x in ("a", "b") for s in (ref, tst)):
        return {"untimed": rec.get("untimed"), "reduced": sorted(rec.get("reduced", {})), "lower_bounds": sorted(rec.get("lower_bounds", {}))}
    us = {s: med(h["a"][s] + h["b"][s]) for s in (ref, tst)}
    return {"us": {s: round(v, 1) for s, v in us.items()}, "speedup": round(us[ref] / us[tst], 4),
            "speedup_halves": [round(med(h[x][ref]) / med(h[x][tst]), 4) for x in ("a", "b")],
            "clock": rec.get("ncu_clock_control"), "k": rec.get("k")}


def kernel_rows(path):
    with open(path, newline="") as f:
        lines = [l for l in f if l.startswith('"')]
    return [(r["Kernel Name"], r["Block Size"].replace(" ", ""), r["Grid Size"].replace(" ", ""),
             float(r["Metric Value"].replace(",", "")) / 1000.0) for r in csv.DictReader(lines)]


def kernels(wdir, side, pat):
    """Per-kernel medians of the program a side ran, from the cold ncu files of both halves. A file is named
    t_cold_<half>_<sides that share the program joined by +>.csv."""
    per, names = None, None
    for half in ("a", "b"):
        hit = [p for p in glob.glob(os.path.join(wdir, f"*cold_{half}_*.csv"))
               if side in re.sub(r".*cold_%s_" % half, "", os.path.basename(p))[:-4].split("+")]
        if not hit:
            return None
        rs = kernel_rows(hit[0])
        nm = [r[0] for r in rs]
        k = next(k for k in range(1, len(nm) + 1) if len(nm) % k == 0 and all(nm[i] == nm[i % k] for i in range(len(nm))))
        if per is None:
            per, names = [[] for _ in range(k)], [rs[i][:3] for i in range(k)]
        if k != len(per):
            return {"error": "the two halves disagree on the kernels per call"}
        for i, r in enumerate(rs):
            per[i % k].append(r[3])
    m = [med(p) for p in per]
    sel = [(n, b, g, round(t, 1)) for (n, b, g), t in zip(names, m) if pat.search(n)]
    return {"per_call": len(names), "sum_us": round(sum(m), 1), "matching": sel, "matching_sum_us": round(sum(x[3] for x in sel), 1)}


def compile_info(key):
    d = os.path.join("artifacts", "compile", key[:32])
    m = json.load(open(os.path.join(d, "meta.json")))
    total = 0
    for p in glob.glob(os.path.join(d, "program", "dump", "*memory-usage-report.txt")):
        total += sum(int(x) for x in re.findall(r"Total bytes: (\d+)", open(p, errors="replace").read()))
    return {"xla_compile_s": m.get("xla_compile_wall_s"), "tuned_here": (m.get("autotune") or {}).get("autotune_tuned_here"),
            "seeded_files": (m.get("autotune") or {}).get("autotune_seeded_files"), "buffer_bytes": total or None}


def main(argv):
    pat = re.compile("^fusion")
    if "--kernels" in argv:
        i = argv.index("--kernels")
        pat = re.compile(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    if len(argv) != 3:
        raise SystemExit(__doc__)
    runs, ref, tst = argv
    for rp in sorted(glob.glob(os.path.join(runs, "*", "run.json"))):
        wdir = os.path.dirname(rp)
        r = json.load(open(rp))
        if ref not in r["sides"] or tst not in r["sides"]:
            continue
        ident = json.load(open(os.path.join(wdir, "identity.json")))
        safe = os.path.basename(wdir)
        row = {"wid": r["wid"]}
        ch = [v for k, v in ident.items() if k.endswith("changed_vs_vr") or k.endswith("changed_vs_v1")]
        row["changed"] = bool(ch[0]) if ch else None
        row["passed"] = {s: (r["sides"][s].get("check") or {}).get("passed") for s in (ref, tst)}
        row["max_ratio_to_bound"] = {s: ((r["sides"][s].get("check") or {}).get("check") or {}).get("max_ratio_to_bound") for s in (ref, tst)}
        for mode in ("cold", "warm"):
            t = timing(runs, safe, mode, ref, tst)
            if t is not None:
                row[mode] = t
        ci = {s: compile_info(r["sides"][s]["compile_key"]) for s in (ref, tst)}
        row["xla_compile_s"] = {s: ci[s]["xla_compile_s"] for s in ci}
        row["tuned_here"] = {s: ci[s]["tuned_here"] for s in ci}
        row["buffer_bytes"] = {s: ci[s]["buffer_bytes"] for s in ci}
        ks = {s: kernels(wdir, s, pat) for s in (ref, tst)}
        if any(ks.values()):
            row["kernels"] = ks
        print(json.dumps(row))


if __name__ == "__main__":
    main(sys.argv[1:])
