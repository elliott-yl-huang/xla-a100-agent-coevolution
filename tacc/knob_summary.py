"""Summary of triage experiments run by tacc/knob_experiments.slurm, also while the job is still running.

  python tacc/knob_summary.py <EXP_OUT> [experiment ...]

One JSON line per (experiment, workload): whether the exp side compiled and passed the oracle, whether its
program differs from v1's and in which units, and, when both were timed, the cold medians and the speed-up
of the exp side over v1 (overall and per ABBA half). Reads records only; runs nothing.
"""
import glob
import json
import os
import statistics
import sys


def main(argv):
    out, only = argv[1], argv[2:]
    for d in sorted(glob.glob(os.path.join(out, "*", "check", "*", "run.json"))):
        wdir = os.path.dirname(d)
        name = wdir.split(os.sep)[-3]
        if only and name not in only:
            continue
        r = json.load(open(d))
        ident_p = os.path.join(wdir, "identity.json")
        i = json.load(open(ident_p)) if os.path.exists(ident_p) else {}
        e = r["sides"]["exp"]
        chk = e.get("check") or {}
        det = chk.get("check") or {}
        row = {"experiment": name, "wid": r["wid"], "exp_compiled": e["compile_rc"] == 0, "exp_compile_s": e["compile_wall_s"],
               "v1_compile_s": r["sides"].get("v1", {}).get("compile_wall_s"), "exp_passed": chk.get("passed"),
               "ratio_to_bound": [round(o["ratio"], 3) if isinstance(o.get("ratio"), float) else o.get("ratio")
                                  for o in det.get("per_output", [])][:4] or det.get("error") or chk.get("error"),
               "changed": i.get("exp_changed_vs_v1"),
               "changed_units": [u.replace("hlo::", "h:").replace("ptx::", "p:")[:44] for u in (i.get("exp_changed_dispatches_vs_v1") or [])][:24]}
        if e.get("compile_error"):
            row["compile_error"] = str(e["compile_error"])[:400]
        t = os.path.join(out, name, "timing", os.path.basename(wdir) + "__cold.json")
        if os.path.exists(t):
            rec = json.load(open(t))
            h = rec["halves"]
            if all(s in h[x] for s in ("v1", "exp") for x in ("a", "b")):
                med = {s: {x: statistics.median(h[x][s]) for x in ("a", "b")} for s in ("v1", "exp")}
                row["cold_us"] = {s: round(statistics.median(h["a"][s] + h["b"][s]), 1) for s in ("v1", "exp")}
                row["speedup_v1_over_exp"] = round(row["cold_us"]["v1"] / row["cold_us"]["exp"], 4)
                row["speedup_halves"] = [round(med["v1"][x] / med["exp"][x], 4) for x in ("a", "b")]
                row["k"] = rec.get("k")
                row["clock"] = rec.get("ncu_clock_control")
            else:
                row["timing_note"] = "aliases: " + json.dumps(rec.get("aliases"))[:120]
        print(json.dumps(row))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
