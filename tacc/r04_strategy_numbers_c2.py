#!/usr/bin/env python3
"""The side-by-side numbers of round r04's strategies on the batch's expert-kernel training workloads (run v2, the
user's measure), against v_r = v3 and against v1. Records only, no GPU; it never overwrites its output.

    python3 tacc/r04_strategy_numbers_c2.py --json rounds/r04/strategy_numbers_c2.json

Round r04 has two gated candidates: A = c1 (widened s8 operands folded into s32 dots: int8 GEMMs; REJECT) and A' = c2
(c1 for dots of at least 2^24 multiply-adds, plus 8-bit integer K tiles of at least 32). Their inputs are each gate's
records (rounds/r04/candidates/cK/expert_report.json from tacc/expert_report.py, its timing/ directory and
runs/<wid>/run.json). The other strategies of the round (the TF32x3 rule for precision HIGHEST, which needs the user's
decision, and an XLA option) have no gate; their numbers are the triage experiments' records, cited in strategies.md,
not computed here. Copy of tacc/r04_strategy_numbers.py with c2 added (2026-11-30); that file wrote strategy_numbers.json for c1 alone.
Per training workload (kind normal, the units' workloads):
  S_vr   the candidate's speed-up over v3 (expert_report.json: 1 where the identity check found the program unchanged);
  S_v1   over v1: median(t_v1) / median(t_cand) of the same cold gate records (tools/evaluate_gate.py Ratios) where the
         candidate's program changed; where it did not, v3's own speed-up over v1, which is 1 when the gate's v1 and v3
         programs are identical (program_sha256 of run.json), and is otherwise listed as not established.
Aggregates: geomean with the gate's bootstrap (config merge_gate) over all training workloads (an unchanged one counts
1) and over the changed ones; the own-expert gap per unit entry (t_xla(pairing, v3) / t_own_expert / S) per family and
overall, and the fastest-expert gap per workload."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import evaluate_gate as eg  # noqa: E402

R = "rounds/r04"
STRATS = {"A": "c1", "A'": "c2"}


def safe(wid):
    return wid.replace("/", "__")


def main(argv):
    if len(argv) != 2 or argv[0] != "--json":
        raise SystemExit(__doc__)
    out = argv[1]
    if os.path.exists(out):
        raise SystemExit(f"{out} exists; this report never overwrites")
    cfg = eg.load("config/experiment.json")["merge_gate"]

    def agg(vals):
        vals = [v for v in vals if v]
        res = {"n": len(vals)}
        if vals:
            res["geomean"] = eg.geomean(vals)
        if len(vals) >= 2:
            res["ci"] = list(eg.bootstrap_ci(vals, cfg["aggregate_ci_level"], cfg["bootstrap_resamples"], cfg["bootstrap_seed"]))
        return res

    per = {}
    units = {}
    for s, c in STRATS.items():
        cdir = os.path.join(R, "candidates", c)
        er = eg.load(os.path.join(cdir, "expert_report.json"))
        if er is None:
            raise SystemExit(f"{cdir}/expert_report.json missing")
        cold = {k[0]: v for k, v in eg.load_timing(os.path.join(cdir, "timing")).items() if k[1] == "cold"}
        for w in er["workloads"]:
            if w.get("tier") != "train":
                continue
            wid = w["wid"]
            row = per.setdefault(wid, {"wid": wid, "family": w["family"], "pairing": w.get("pairing")})
            d = {"changed": w.get("changed"), "S_vr": w.get("S"), "S_source": w.get("S_source"),
                 "passed": w.get("passed_cand")}
            run = eg.load(os.path.join(cdir, "runs", safe(wid), "run.json")) or {}
            sides = run.get("sides", {})
            v1p, vrp = (sides.get("v1") or {}).get("program_sha256"), (sides.get("vr") or {}).get("program_sha256")
            d["v1_equals_v3_program"] = (v1p == vrp) if v1p and vrp else None
            if w.get("changed") and wid in cold:
                try:
                    r = eg.Ratios(cold[wid], "v1")
                    d["S_v1"], d["S_v1_kind"] = 1.0 / r.overall, r.kind
                except ValueError as ex:
                    d["S_v1"], d["S_v1_note"] = None, f"no usable cold v1 times: {ex}"
            elif not w.get("changed"):
                d["S_v1"] = 1.0 if d["v1_equals_v3_program"] else None
                if not d["v1_equals_v3_program"]:
                    d["S_v1_note"] = "v3's program differs from v1's here and the gate did not time it"
            row[s] = d
        for u in er["units"]:
            units.setdefault((u["unit"], u["wid"]), {"unit": u["unit"], "wid": u["wid"], "unit_side": u["unit_side"],
                                                       "gap_unit_v3": u.get("gap_unit_v1")})[s + "_S"] = u.get("S")
    for wid, row in per.items():
        p = row.get("pairing") or {}
        if p.get("t_xla_us") and p.get("t_best_us"):
            row["gap_best_v3"] = p["t_xla_us"] / p["t_best_us"]
    rows = sorted(per.values(), key=lambda r: r["wid"])
    summary = {"training_workloads": len(rows)}
    for s in STRATS:
        summary[s] = {
            "candidate": STRATS[s],
            "changed": sum(1 for r in rows if r.get(s, {}).get("changed")),
            "changed_wids": sorted(r["wid"] for r in rows if r.get(s, {}).get("changed")),
            "S_vr_all": agg([r.get(s, {}).get("S_vr") for r in rows]),
            "S_vr_changed": agg([r[s]["S_vr"] for r in rows if r.get(s, {}).get("changed")]),
            "S_v1_all": agg([r.get(s, {}).get("S_v1") for r in rows]),
            "S_v1_changed": agg([r[s]["S_v1"] for r in rows if r.get(s, {}).get("changed")]),
            "range_changed_vr": [min([r[s]["S_vr"] for r in rows if r.get(s, {}).get("changed") and r[s].get("S_vr")] or [None]),
                                 max([r[s]["S_vr"] for r in rows if r.get(s, {}).get("changed") and r[s].get("S_vr")] or [None])],
            "v1_differs_from_v3": sorted(r["wid"] for r in rows if r.get(s) and r[s].get("v1_equals_v3_program") is False),
            "without_S_vr": sorted(r["wid"] for r in rows if r.get(s) and r[s].get("S_vr") is None),
            "without_S_v1": sorted(r["wid"] for r in rows if r.get(s) and r[s].get("S_v1") is None),
            "failed": sorted(r["wid"] for r in rows if r.get(s) and r[s].get("passed") is False),
        }
    ul = list(units.values())
    fams = sorted({u["wid"].split("/")[0] for u in ul})

    def gaps(sel):
        res = {"n": len(sel), "v3": agg([u.get("gap_unit_v3") for u in sel])}
        for s in STRATS:
            res[s] = agg([u["gap_unit_v3"] / u[s + "_S"] for u in sel if u.get("gap_unit_v3") and u.get(s + "_S")])
        res["below_own_expert"] = {"v3": sum(1 for u in sel if u.get("gap_unit_v3") and u["gap_unit_v3"] < 1)}
        for s in STRATS:
            res["below_own_expert"][s] = sum(1 for u in sel if u.get("gap_unit_v3") and u.get(s + "_S") and
                                             u["gap_unit_v3"] / u[s + "_S"] < 1)
        return res

    summary["own_expert_gap"] = {"all": gaps(ul), "per_family": {f: gaps([u for u in ul if u["wid"].startswith(f + "/")]) for f in fams}}
    summary["fastest_expert_gap"] = {"v3": agg([r.get("gap_best_v3") for r in rows])}
    for s in STRATS:
        summary["fastest_expert_gap"][s] = agg([r["gap_best_v3"] / r[s]["S_vr"] for r in rows
                                                if r.get("gap_best_v3") and r.get(s, {}).get("S_vr")])
    doc = {"summary": summary, "workloads": rows, "units": ul, "written_by": "tacc/r04_strategy_numbers_c2.py"}
    with open(out, "w") as f:
        json.dump(doc, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
