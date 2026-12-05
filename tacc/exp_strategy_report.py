#!/usr/bin/env python3
"""The expert-kernel view of an experiment of tools/run_workload.py with the sides v1 and exp (a rung-1 strategy: v1
with an option), for run v2's round report: the same measure as tacc/expert_report.py gives a candidate's gate. No
GPU; reads records only.

    python3 tacc/exp_strategy_report.py <round> <experiment dir> [--json OUT]

For every unit of the round in inputs/expert_corpus_a100/top250/round_workloads_v2.json (only that round's entries)
and its training workload (kind normal):
  S         median(t_v1) / median(t_exp) over both ABBA halves of <dir>/timing/<wid>__cold.json, with the per-half
            ratios; 1 when <dir>/check/<wid>/identity.json finds the exp program identical to v1's; none (with the
            reason) when the workload was not checked, failed, or changed without a timing.
  gap_v1, gap_exp   t_xla / t_expert from the round's pairing record (the unit's own expert side and the fastest),
            and that gap divided by S (indicative: S comes from the experiment's session).
Also every scaled training kind and every model in <dir>/check: changed or not, oracle on both sides, S when timed.
Aggregates: geomean of S over the round's training workloads (all, and the changed ones) with the gate's bootstrap
(config merge_gate: bootstrap_resamples, bootstrap_seed, aggregate_ci_level), only when no training workload lacks S."""
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import evaluate_gate as eg  # noqa: E402

MAP = "inputs/expert_corpus_a100/top250/round_workloads_v2.json"


def safe(wid):
    return wid.replace("/", "__")


def side_check(run, s):
    c = (run.get("sides", {}).get(s) or {}).get("check") or {}
    return {"passed": c.get("passed"), "ratio": (c.get("check") or {}).get("max_ratio_to_bound")}


def measure(d, wid):
    out = {"wid": wid}
    cdir = os.path.join(d, "check", safe(wid))
    ident, run = eg.load(os.path.join(cdir, "identity.json")), eg.load(os.path.join(cdir, "run.json"))
    if ident is None or run is None:
        out["S"], out["S_source"] = None, "not checked"
        return out
    out["changed"] = bool(ident.get("exp_changed_vs_v1"))
    out["check"] = {s: side_check(run, s) for s in ("v1", "exp")}
    out["compile_rc_exp"] = (run.get("sides", {}).get("exp") or {}).get("compile_rc")
    rec = eg.load(os.path.join(d, "timing", safe(wid) + "__cold.json"))
    if rec is not None:
        h = rec["halves"]
        med = {s: statistics.median(h["a"][s] + h["b"][s]) for s in ("v1", "exp")}
        out.update({"S": med["v1"] / med["exp"], "S_halves": [statistics.median(h[x]["v1"]) / statistics.median(h[x]["exp"])
                                                             for x in ("a", "b")],
                    "t_v1_us": med["v1"], "t_exp_us": med["exp"], "k": rec.get("k"), "S_source": "experiment, cold",
                    "clock": rec.get("ncu_clock_control")})
        w = eg.load(os.path.join(d, "timing", safe(wid) + "__warm.json"))
        if w is not None:
            hw = w["halves"]
            out["S_warm"] = statistics.median(hw["a"]["v1"] + hw["b"]["v1"]) / statistics.median(hw["a"]["exp"] + hw["b"]["exp"])
    elif not out["changed"]:
        out["S"], out["S_source"] = 1.0, "unchanged program (identity check)"
    elif not out["check"]["exp"]["passed"]:
        out["S"], out["S_source"] = None, "changed and fails the oracle"
    else:
        out["S"], out["S_source"] = None, "changed, passed, not timed"
    return out


def main(argv):
    out_json = None
    if "--json" in argv:
        i = argv.index("--json")
        out_json = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    if len(argv) != 2:
        raise SystemExit(__doc__)
    rnd, d = argv
    cfg = eg.load("config/experiment.json")["merge_gate"]
    entries = [e for e in eg.load(MAP)["workloads"] if e.get("round") == rnd]
    rows, units = {}, []
    for e in entries:
        wid = f"{e['family']}/{'x'.join(str(x) for x in e['shape'])}/normal"
        if wid not in rows:
            row = measure(d, wid)
            row["family"] = e["family"]
            pr = eg.load(os.path.join("rounds", rnd, "pairing", "records", safe(wid) + ".json"))
            rc = (pr or {}).get("ratios_cold") or {}
            t = rc.get("t_us") or {}
            row["pairing"] = {"t_xla_us": t.get("xla"), "t_best_us": rc.get("t_expert_best_us"),
                              "best_side": rc.get("t_expert_best_ref"), "t_sides_us": t}
            if t.get("xla") and rc.get("t_expert_best_us"):
                row["gap_best_v1"] = t["xla"] / rc["t_expert_best_us"]
                if row.get("S"):
                    row["gap_best_exp"] = row["gap_best_v1"] / row["S"]
            if row.get("t_v1_us") and t.get("xla"):
                row["drift_v1_exp_session_over_pairing"] = row["t_v1_us"] / t["xla"]
            rows[wid] = row
        row = rows[wid]
        t = row["pairing"]["t_sides_us"]
        u = {"unit": e["unit"], "unit_side": e["unit_side"], "wid": wid, "S": row.get("S")}
        if t.get(e["unit_side"]) and t.get("xla"):
            u["gap_unit_v1"] = t["xla"] / t[e["unit_side"]]
            if row.get("S"):
                u["gap_unit_exp"] = u["gap_unit_v1"] / row["S"]
        units.append(u)
    others = []
    for c in sorted(os.listdir(os.path.join(d, "check"))):
        wid = c.replace("__", "/", 2) if c.count("__") >= 2 else c.replace("__", "/")
        if not os.path.isdir(os.path.join(d, "check", c)):
            continue
        run = eg.load(os.path.join(d, "check", c, "run.json")) or {}
        wid = run.get("wid", wid)
        if wid in rows:
            continue
        others.append(measure(d, wid))

    def agg(vals):
        vals = [v for v in vals if v]
        if not vals:
            return {"n": 0}
        res = {"n": len(vals), "geomean": eg.geomean(vals)}
        if len(vals) >= 2:
            res["ci"] = list(eg.bootstrap_ci(vals, cfg["aggregate_ci_level"], cfg["bootstrap_resamples"], cfg["bootstrap_seed"]))
        return res

    train = list(rows.values())
    missing = sorted(r["wid"] for r in train if r.get("S") is None)
    summary = {"round": rnd, "experiment": d, "unit_entries": len(units), "unique_units": len(set(u["unit"] for u in units)), "training_workloads": len(train),
               "without_S": {r["wid"]: r.get("S_source") for r in train if r.get("S") is None},
               "S_changed_training": agg([r.get("S") for r in train if r.get("changed")]),
               "changed_training": sum(1 for r in train if r.get("changed")),
               "exp_fails_oracle": sorted(r["wid"] for r in train + others
                                          if (r.get("check") or {}).get("exp", {}).get("passed") is False
                                          and (r.get("check") or {}).get("v1", {}).get("passed") is not False),
               "slower_than_v1": sorted(r["wid"] for r in train + others if r.get("S") and r["S"] < 1.0),
               "others": [{k: r.get(k) for k in ("wid", "changed", "S", "S_halves", "S_source", "check")} for r in others]}
    if not missing:
        summary["S_all_training"] = agg([r.get("S") for r in train])
        summary["gap_unit_v1"] = agg([u.get("gap_unit_v1") for u in units])
        summary["gap_unit_exp"] = agg([u.get("gap_unit_exp") for u in units])
        summary["gap_best_v1"] = agg([r.get("gap_best_v1") for r in train])
        summary["gap_best_exp"] = agg([r.get("gap_best_exp") for r in train])
    doc = {"summary": summary, "workloads": sorted(train, key=lambda r: r["wid"]), "units": units, "others": others,
           "written_by": "tacc/exp_strategy_report.py"}
    if out_json:
        if os.path.exists(out_json):
            raise SystemExit(f"{out_json} exists; this report never overwrites")
        with open(out_json, "w") as f:
            json.dump(doc, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
