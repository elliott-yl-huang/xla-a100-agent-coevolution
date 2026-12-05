#!/usr/bin/env python3
"""One strategy against the two conditions that the group agreed for accepting it (2026-11-25):

  1. on the round's evaluation workloads the strategy is faster than the comparison version;
  2. on every workload seen so far (the round's whole batch and the model suite) nothing regresses.

  python tacc/cohort_table.py <EXP_OUT> <experiment> --eval <file of workload ids> [--regression <file>] [--also <EXP_OUT>...]

Reads the records that tacc/knob_experiments.slurm wrote under <EXP_OUT>/<experiment>/ (and under each --also
directory, for a strategy whose cohorts were run by different jobs); runs nothing. The control side of those
records is v1 and the strategy is the exp side. Condition 1 uses the gate's own aggregate (geometric mean and
bootstrap interval of tools/evaluate_gate.py with the settings of config/experiment.json) over the evaluation
workloads that pass the oracle on both sides and were timed. Condition 2 lists every workload of both files:
whether the program changed, whether the oracle result changed, and for timed workloads the ratio of the
strategy's time to v1's against the gate's limit. A workload whose program changed and that was not timed is
named, never counted as passing.
"""
import argparse
import glob
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import evaluate_gate as G  # noqa: E402


def rows(out, name):
    res = {}
    for d in sorted(glob.glob(os.path.join(out, name, "check", "*", "run.json"))):
        wdir = os.path.dirname(d)
        r = json.load(open(d))
        ident_p = os.path.join(wdir, "identity.json")
        ident = json.load(open(ident_p)) if os.path.exists(ident_p) else {}
        s = r["sides"]
        row = {"wid": r["wid"], "from": os.path.join(out, name),
               "v1_passed": (s.get("v1", {}).get("check") or {}).get("passed"), "exp_passed": (s["exp"].get("check") or {}).get("passed"),
               "exp_compiled": s["exp"].get("compile_rc") == 0, "changed": ident.get("exp_changed_vs_v1"),
               "compile_s": {k: s[k].get("compile_wall_s") for k in s}}
        t = os.path.join(out, name, "timing", os.path.basename(wdir) + "__cold.json")
        if os.path.exists(t):
            rec = json.load(open(t))
            h, red = rec["halves"], rec.get("reduced") or {}
            if all(x in h[a] for x in ("v1", "exp") for a in ("a", "b")):
                med = {x: statistics.median(h["a"][x] + h["b"][x]) for x in ("v1", "exp")}
                row["cold_us"] = {x: round(med[x], 2) for x in med}
                row["speedup"] = med["v1"] / med["exp"]
                row["speedup_halves"] = [statistics.median(h[a]["v1"]) / statistics.median(h[a]["exp"]) for a in ("a", "b")]
            elif all(red.get(x, {}).get("samples_us") for x in ("v1", "exp")):
                # the reduced protocol (one call takes more than a minute): three samples per side, in fresh processes
                sm = {x: sorted(red[x]["samples_us"]) for x in ("v1", "exp")}
                med = {x: statistics.median(sm[x]) for x in sm}
                row["cold_us"] = {x: round(med[x], 2) for x in med}
                row["speedup"] = med["v1"] / med["exp"]
                row["speedup_halves"] = [sm["v1"][0] / sm["exp"][-1], sm["v1"][-1] / sm["exp"][0]]  # the two extreme pairings
                row["protocol"] = "reduced: 3 samples per side"
        res[r["wid"]] = row
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("experiment")
    ap.add_argument("--eval", required=True)
    ap.add_argument("--regression")
    ap.add_argument("--also", nargs="*", default=[])
    a = ap.parse_args(argv)
    cfg = json.load(open(os.path.join(HERE, "..", "config", "experiment.json")))["merge_gate"]
    limit = cfg["known_regression_max_worsening"]
    R = {}
    for o in [a.out] + a.also:
        R.update(rows(o, a.experiment))
    ev = open(a.eval).read().split()
    rg = open(a.regression).read().split() if a.regression else []
    out = {"experiment": a.experiment, "records": [a.out] + a.also}

    # condition 1
    used, excluded, missing = [], [], []
    for w in ev:
        r = R.get(w)
        if r is None:
            missing.append(w)
        elif r["v1_passed"] is False and r["exp_passed"] is False:
            excluded.append({"wid": w, "why": "fails the oracle with v1 and with the strategy in the same run"})
        elif not r["exp_passed"] or "speedup" not in r:
            excluded.append({"wid": w, "why": "strategy failed the oracle" if not r["exp_passed"] else "not timed"})
        else:
            used.append(w)
    vals = [R[w]["speedup"] for w in used]
    c1 = {"n": len(vals), "speedups": {w: round(R[w]["speedup"], 4) for w in used}, "excluded": excluded, "no_record": missing}
    if vals:
        lo, hi = G.bootstrap_ci(vals, cfg["aggregate_ci_level"], cfg["bootstrap_resamples"], cfg["bootstrap_seed"])
        c1.update(geomean=round(G.geomean(vals), 4), ci=[round(lo, 4), round(hi, 4)], min=round(min(vals), 4), max=round(max(vals), 4),
                  meets=bool(G.geomean(vals) >= cfg["aggregate_geomean_min"] and lo > cfg["aggregate_ci_lower_min"] and not missing),
                  rule=f"geometric mean >= {cfg['aggregate_geomean_min']} and lower end of the {int(cfg['aggregate_ci_level'] * 100)}% interval > {cfg['aggregate_ci_lower_min']} (the gate's M4)")
    out["condition_1_speed_up_on_evaluation_workloads"] = c1

    # condition 2
    allw = list(dict.fromkeys(ev + rg))
    new_fail, changed, timed, untimed_changed, norec, worst, both_fail, scaled = [], [], [], [], [], None, [], []
    for w in allw:
        r = R.get(w)
        if r is None:
            norec.append(w)
            continue
        if r["v1_passed"] and not r["exp_passed"]:
            new_fail.append(w)
        if r["changed"]:
            changed.append(w)
        if "speedup" in r:
            ratio = 1.0 / r["speedup"]
            hr = [1.0 / x for x in r["speedup_halves"]]
            timed.append({"wid": w, "ratio_strategy_over_v1": round(ratio, 4), "halves": [round(x, 4) for x in hr], "over_limit": bool(ratio > limit and min(hr) > limit)})
            if worst is None or ratio > worst["ratio_strategy_over_v1"]:
                worst = timed[-1]
        elif r["v1_passed"] is False and r["exp_passed"] is False:
            both_fail.append(w)  # the gate's rule: a failure that v1 shows in the same run is excluded and reported
        elif w.endswith("/scaled"):
            if r["changed"]:
                scaled.append(w)  # a scaled case checks correctness under adverse magnitudes; the harness never times it
        elif r["changed"]:
            untimed_changed.append(w)
    over = [t for t in timed if t["over_limit"]]
    c2 = {"workloads": len(allw), "with_record": len(allw) - len(norec), "no_record": norec, "program_changed": len(changed), "program_identical_to_v1": len(allw) - len(norec) - len(changed),
          "new_oracle_failures": new_fail, "timed": len(timed), "slower_than_limit": over, "limit": limit, "worst": worst,
          "changed_but_not_timed": untimed_changed, "changed_correctness_only_cases_that_pass": [w for w in scaled if R[w]["exp_passed"]],
          "fails_the_oracle_with_v1_and_with_the_strategy": both_fail, "changed_workloads": changed,
          "timed_ratios": sorted(timed, key=lambda t: -t["ratio_strategy_over_v1"])}
    c2["meets"] = bool(not new_fail and not over and not untimed_changed and not norec)
    if not c2["meets"]:
        c2["open"] = ("no record for some workloads; " if norec else "") + ("changed programs without a timing; " if untimed_changed else "") + ("new oracle failures; " if new_fail else "") + ("slower than the limit; " if over else "")
    out["condition_2_no_regression_on_all_workloads_so_far"] = c2
    out["compile_seconds_v1_and_strategy_median"] = [statistics.median([r["compile_s"].get(k) for r in R.values() if r["compile_s"].get(k) is not None]) for k in ("v1", "exp")]
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
