#!/usr/bin/env python3
"""The side-by-side numbers of round r02's strategies on the batch's expert-kernel training workloads (run v2, the
user's measure), against v_r = v2 and against v1. Records only, no GPU; it never overwrites its output.

    python3 tacc/r02_strategy_numbers.py --json rounds/r02/strategy_numbers.json

Inputs: each candidate's gate records (rounds/r02/candidates/<c>/expert_report.json from tacc/expert_report.py, its
timing/ directory and runs/<wid>/run.json). Strategies: A = c2 (fused attention backward), B = c1 (3-D 16-bit
convolutions channels-last).
Per training workload (kind normal, the units' workloads):
  S_vr   the candidate's speed-up over v2 (expert_report.json: 1 where the identity check found the program unchanged);
  S_v1   over v1: median(t_v1) / median(t_cand) of the same cold gate records (tools/evaluate_gate.py Ratios) where the
         candidate's program changed; where it did not, v2's own speed-up over v1, which is 1 when the gate's v1 and v2
         programs are identical (program_sha256 of run.json), and is otherwise listed as not established;
  AB     A x B where at most one of the two changes the workload (checked; a workload changed by both is listed and
         left out, since the two were never compiled together).
Aggregates: geomean with the gate's bootstrap (config merge_gate) over all training workloads (an unchanged one counts
1) and over the changed ones; the own-expert gap per unit entry (t_xla(pairing, v2) / t_own_expert / S) per family and
overall, and the fastest-expert gap per workload."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import evaluate_gate as eg  # noqa: E402

R = "rounds/r02"
STRATS = {"A": "c2", "B": "c1"}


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
            d["v1_equals_v2_program"] = (v1p == vrp) if v1p and vrp else None
            if w.get("changed") and wid in cold:
                try:
                    r = eg.Ratios(cold[wid], "v1")
                    d["S_v1"], d["S_v1_kind"] = 1.0 / r.overall, r.kind
                except ValueError as ex:
                    d["S_v1"], d["S_v1_note"] = None, f"no usable cold v1 times: {ex}"
            elif not w.get("changed"):
                d["S_v1"] = 1.0 if d["v1_equals_v2_program"] else None
                if not d["v1_equals_v2_program"]:
                    d["S_v1_note"] = "v2's program differs from v1's here and the gate did not time it"
            row[s] = d
        for u in er["units"]:
            units.setdefault((u["unit"], u["wid"]), {"unit": u["unit"], "wid": u["wid"], "unit_side": u["unit_side"],
                                                       "gap_unit_v2": u.get("gap_unit_v1")})[s + "_S"] = u.get("S")
    both = []
    for wid, row in per.items():
        a, b = row.get("A", {}), row.get("B", {})
        if a.get("changed") and b.get("changed"):
            both.append(wid)
            continue
        if a.get("S_vr") and b.get("S_vr"):
            row["AB_S_vr"] = a["S_vr"] * b["S_vr"]
        # at most one of the two changes the workload, so A + B compiles to that one's program (or to v2's)
        row["AB_S_v1"] = a.get("S_v1") if a.get("changed") else b.get("S_v1")
        p = row.get("pairing") or {}
        if p.get("t_xla_us") and p.get("t_best_us"):
            row["gap_best_v2"] = p["t_xla_us"] / p["t_best_us"]
    rows = sorted(per.values(), key=lambda r: r["wid"])
    summary = {"training_workloads": len(rows), "changed_by_both": both}
    for s in ("A", "B"):
        summary[s] = {
            "candidate": STRATS[s],
            "changed": sum(1 for r in rows if r.get(s, {}).get("changed")),
            "S_vr_all": agg([r.get(s, {}).get("S_vr") for r in rows]),
            "S_vr_changed": agg([r[s]["S_vr"] for r in rows if r.get(s, {}).get("changed")]),
            "S_v1_all": agg([r.get(s, {}).get("S_v1") for r in rows]),
            "S_v1_changed": agg([r[s]["S_v1"] for r in rows if r.get(s, {}).get("changed")]),
            "range_changed_vr": [min([r[s]["S_vr"] for r in rows if r.get(s, {}).get("changed") and r[s].get("S_vr")] or [None]),
                                 max([r[s]["S_vr"] for r in rows if r.get(s, {}).get("changed") and r[s].get("S_vr")] or [None])],
            "without_S_vr": sorted(r["wid"] for r in rows if r.get(s) and r[s].get("S_vr") is None),
            "without_S_v1": sorted(r["wid"] for r in rows if r.get(s) and r[s].get("S_v1") is None),
            "failed": sorted(r["wid"] for r in rows if r.get(s) and r[s].get("passed") is False),
        }
    summary["AB"] = {"S_vr_all": agg([r.get("AB_S_vr") for r in rows]), "S_v1_all": agg([r.get("AB_S_v1") for r in rows])}
    ul = list(units.values())
    fams = sorted({u["wid"].split("/")[0] for u in ul})

    def gaps(sel):
        res = {"n": len(sel), "v2": agg([u.get("gap_unit_v2") for u in sel])}
        for s in ("A", "B"):
            res[s] = agg([u["gap_unit_v2"] / u[s + "_S"] for u in sel if u.get("gap_unit_v2") and u.get(s + "_S")])
        res["AB"] = agg([u["gap_unit_v2"] / (u["A_S"] * u["B_S"]) for u in sel
                         if u.get("gap_unit_v2") and u.get("A_S") and u.get("B_S")])
        res["below_own_expert"] = {k: sum(1 for u in sel if u.get("gap_unit_v2") and u.get("A_S") and u.get("B_S") and
                                         u["gap_unit_v2"] / f(u) < 1)
                                   for k, f in (("v2", lambda u: 1.0), ("A", lambda u: u["A_S"]), ("B", lambda u: u["B_S"]),
                                                ("AB", lambda u: u["A_S"] * u["B_S"]))}
        return res

    summary["own_expert_gap"] = {"all": gaps(ul), "per_family": {f: gaps([u for u in ul if u["wid"].startswith(f + "/")]) for f in fams}}
    summary["fastest_expert_gap"] = {"v2": agg([r.get("gap_best_v2") for r in rows])}
    for s in ("A", "B"):
        summary["fastest_expert_gap"][s] = agg([r["gap_best_v2"] / r[s]["S_vr"] for r in rows
                                                if r.get("gap_best_v2") and r.get(s, {}).get("S_vr")])
    doc = {"summary": summary, "workloads": rows, "units": ul, "written_by": "tacc/r02_strategy_numbers.py"}
    with open(out, "w") as f:
        json.dump(doc, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
