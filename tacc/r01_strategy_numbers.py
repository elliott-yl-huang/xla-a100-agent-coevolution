#!/usr/bin/env python3
"""The side-by-side numbers of round r01's strategies on the batch's expert-kernel training workloads (run v2, the
user's measure). Records only, no GPU; it never overwrites its output.

    python3 tacc/r01_strategy_numbers.py --json rounds/r01/strategy_numbers.json

Per training workload (the 55 of candidates/c1/expert_report.json):
  A    c1's speed-up over v1 from its gate (expert_report.json: 1 where the identity check found c1's program equal).
  B    the structural part of the option xla_disable_hlo_passes=dot-strength-reduction (X2, X2b, X2c): the speed-up
       where the option changes the number of GEMMs (tacc/hlo_diff_class.py class gemm_count, the strength reduction
       it turns off), 1 everywhere else. Conditional: the other differences X2 found are taken as the autotuner's,
       which experiment X2e tests; a workload X2 has not checked counts as 1 and is listed.
  B_unseeded  the option as X2 measured it (exp side from an empty autotune cache), where timed.
  AB   A x B, valid where no workload is changed by both (checked here, and by experiment X2d for the compiled
       combination).
Aggregates: geomean with the gate's bootstrap (config merge_gate), workloads in sorted order; the own-expert gap per
unit entry (gap_unit_v1 / S) and the fastest-expert gap per workload (gap_best_v1 / S), as in tacc/expert_report.py;
the oracle's largest error / bound of v1 and of the option on every gemm_count workload."""
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import evaluate_gate as eg  # noqa: E402
import hlo_diff_class as H  # noqa: E402

X2 = "rounds/r01/inspect/experiments/x2_no_dot_strength_reduction"
ER = "rounds/r01/candidates/c1/expert_report.json"


def ratio(rec):
    h = rec["halves"]
    return statistics.median(h["a"]["v1"] + h["b"]["v1"]) / statistics.median(h["a"]["exp"] + h["b"]["exp"])


def main(argv):
    if len(argv) != 2 or argv[0] != "--json":
        raise SystemExit(__doc__)
    out = argv[1]
    if os.path.exists(out):
        raise SystemExit(f"{out} exists; this report never overwrites")
    cfg = eg.load("config/experiment.json")["merge_gate"]
    er = eg.load(ER)
    work = {w["wid"]: w for w in er["workloads"] if w.get("tier") == "train"}

    def agg(vals):
        vals = [v for v in vals if v]
        res = {"n": len(vals), "geomean": eg.geomean(vals)}
        if len(vals) >= 2:
            res["ci"] = list(eg.bootstrap_ci(vals, cfg["aggregate_ci_level"], cfg["bootstrap_resamples"], cfg["bootstrap_seed"]))
        return res

    rows = {}
    for wid in sorted(work):
        w = work[wid]
        c = os.path.join(X2, "check", wid.replace("/", "__"))
        ident, run = eg.load(c + "/identity.json"), eg.load(c + "/run.json")
        row = {"wid": wid, "family": w["family"], "A": w["S"], "A_changed": bool(w.get("changed")),
               "gap_best_v1": w.get("gap_best_v1")}
        if ident is None or run is None:
            row.update(flag_class="not checked", B=1.0)
        elif not ident.get("exp_changed_vs_v1"):
            row.update(flag_class="identical", B=1.0)
        else:
            row["flag_class"] = H.classify_run(c + "/run.json", "v1", "exp")["class"]
            t = eg.load(os.path.join(X2, "timing", wid.replace("/", "__") + "__cold.json"))
            row["B_unseeded"] = ratio(t) if t else None
            row["B"] = row["B_unseeded"] if row["flag_class"] == "gemm_count" else 1.0
            if row["flag_class"] == "gemm_count":
                row["oracle_ratio"] = {s: ((run["sides"][s].get("check") or {}).get("check") or {}).get("max_ratio_to_bound")
                                       for s in ("v1", "exp")}
        row["AB"] = row["A"] * row["B"] if row["B"] else None
        row["both_change"] = row["A_changed"] and row["flag_class"] == "gemm_count"
        rows[wid] = row
    units = er["units"]
    summary = {"training_workloads": len(rows), "unit_entries": len(units),
               "both_change": [r["wid"] for r in rows.values() if r["both_change"]],
               "not_checked_by_x2": [r["wid"] for r in rows.values() if r["flag_class"] == "not checked"],
               "flag_classes": {k: sum(1 for r in rows.values() if r["flag_class"] == k)
                                for k in sorted(set(r["flag_class"] for r in rows.values()))}}
    v1_units = [u["gap_unit_v1"] for u in units if u.get("gap_unit_v1")]
    summary["v1"] = {"gap_unit": agg(v1_units), "gap_best": agg([r["gap_best_v1"] for r in rows.values() if r.get("gap_best_v1")]),
                     "units_below_own_expert": sum(1 for g in v1_units if g < 1)}
    for lab in ("A", "B", "AB"):
        vals = [r[lab] for r in rows.values()]
        gu = [u["gap_unit_v1"] / rows[u["wid"]][lab] for u in units if u.get("gap_unit_v1")]
        summary[lab] = {"S_all": agg(vals), "S_changed": agg([v for v in vals if v != 1.0]),
                        "S_changed_range": [min(v for v in vals if v != 1.0), max(v for v in vals if v != 1.0)],
                        "gap_unit": agg(gu),
                        "gap_best": agg([r["gap_best_v1"] / r[lab] for r in rows.values() if r.get("gap_best_v1")]),
                        "units_below_own_expert": sum(1 for g in gu if g < 1)}
    timed = [r["B_unseeded"] for r in rows.values() if r.get("B_unseeded")]
    summary["B_unseeded"] = {"S_timed_changed": agg(timed), "slower_than_v1": sorted(
        [(r["wid"], r["B_unseeded"], r["flag_class"]) for r in rows.values() if r.get("B_unseeded") and r["B_unseeded"] < 1],
        key=lambda x: x[1])}
    fam = {}
    for u in units:
        if u.get("gap_unit_v1"):
            fam.setdefault(u["wid"].split("/")[0], []).append(u)
    summary["family_gap_unit"] = {f: {"n": len(us), "v1": eg.geomean([u["gap_unit_v1"] for u in us]),
                                      **{lab: eg.geomean([u["gap_unit_v1"] / rows[u["wid"]][lab] for u in us]) for lab in ("A", "B", "AB")}}
                                  for f, us in sorted(fam.items())}
    per_unit = [{"unit": u["unit"], "wid": u["wid"], "gap_unit_v1": u.get("gap_unit_v1"),
                 **{f"gap_unit_{lab}": (u["gap_unit_v1"] / rows[u["wid"]][lab]) if u.get("gap_unit_v1") else None
                    for lab in ("A", "B", "AB")}} for u in units]
    doc = {"summary": summary, "workloads": list(rows.values()), "units": per_unit, "written_by": "tacc/r01_strategy_numbers.py",
           "inputs": {"expert_report": ER, "x2": X2}}
    with open(out, "w") as f:
        json.dump(doc, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
