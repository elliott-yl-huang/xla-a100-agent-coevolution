"""One summary line per run directory of tools/run_workload.py (round r02 triage experiments; reads, never writes).

usage: python -I tacc/steps/exp_summary.py OUT_DIR WID
Prints: the oracle result of each side (passed, max ratio to the bound), whether the exp side's program differs from
v1's (identity.json), and, when the run was timed, the median cold time of each side per ABBA half and the speedup
v1 / exp per half with their geometric mean.
"""
import json
import math
import os
import statistics
import sys

out, wid = sys.argv[1], sys.argv[2]
safe = wid.replace("/", "__")
d = os.path.join(out, safe)
parts = []
try:
    r = json.load(open(os.path.join(d, "run.json")))
    for s, c in r["sides"].items():
        ck = c.get("check") or {}
        parts.append("%s: rc=%s passed=%s max_ratio=%s" % (s, c.get("compile_rc"), ck.get("passed"),
                                                         (ck.get("check") or {}).get("max_ratio_to_bound")))
    try:
        i = json.load(open(os.path.join(d, "identity.json")))
        parts.append("exp_changed_vs_v1=%s" % i.get("exp_changed_vs_v1"))
    except Exception as ex:
        parts.append("no identity: " + repr(ex)[:60])
    rec = ((r.get("timing") or {}).get("records") or {}).get("cold")
    if rec and os.path.exists(rec):
        t = json.load(open(rec))
        h = t["halves"]  # {half: {side: [per-call us]}}
        med = {s: [statistics.median(h[x][s]) for x in ("a", "b")] for s in h["a"]}
        if "v1" in med and "exp" in med:
            sp = [med["v1"][k] / med["exp"][k] for k in range(2)]
            parts.append("cold us v1=%.1f exp=%.1f | v1/exp halves [%.3f, %.3f] gm %.3f | k=%s | clock=%s" % (
                statistics.mean(med["v1"]), statistics.mean(med["exp"]), sp[0], sp[1], math.sqrt(sp[0] * sp[1]),
                t.get("k"), t.get("ncu_clock_control")))
    print(" | ".join(parts))
except Exception as ex:
    print("no record:", repr(ex)[:200])
