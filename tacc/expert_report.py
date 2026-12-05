#!/usr/bin/env python3
"""The expert-kernel view of a gate run, for run v2 (the user's instruction of 2026-11-26: the speed-up is measured on
the batch's expert-kernel workloads, with the expert's time as the bar). No GPU; reads records only.

    python3 tacc/expert_report.py <round> <candidate dir> [--json OUT]

For every unit of the round in inputs/expert_corpus_a100/top250/round_workloads_v2.json (only that round's entries
are read) and its training workload (kind normal; the scaled kind is correctness-only):
  S         median(t_vr) / median(t_cand) over both ABBA halves of the gate's cold records, computed by
            tools/evaluate_gate.py's own Ratios; 1 for a workload whose program the identity check found unchanged
            (the candidate's program is v_r's, so v_r's time carries over); none when a side has no usable time.
  t_xla     v1's time in the round's pairing record (rounds/<round>/pairing/records), cold, same session as the
            expert times.
  t_unit    the time of the unit's own expert side (unit_side) in that record; t_best the fastest expert side.
  gap_v1    t_xla / t_expert: above 1, XLA v1 is slower than the expert.
  gap_cand  gap_v1 / S: the candidate's gap. Indicative: S comes from the gate session, the expert time from the
            pairing session (MERGE_GATE section 7).
  drift     t_vr(gate) / t_xla(pairing), for timed workloads: the same v1 program (program_sha256 compared) timed in
            the two sessions, i.e. how far the two sessions agree. drift_max_abs and drift_n count same-program rows
            only (None when there is none); vr_gate_over_pairing_other_program is the range of the same ratio where
            the two programs differ (two autotuned compiles), which is not a session drift.
Aggregates: geomean of S over the round's unique training workloads and over the changed ones, with the gate's
bootstrap (resample workloads; config merge_gate bootstrap_resamples, bootstrap_seed, aggregate_ci_level). This is a
report: M4 is computed on the round's evaluation shapes by tools/evaluate_gate.py, not here."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import evaluate_gate as eg  # noqa: E402

MAP = "inputs/expert_corpus_a100/top250/round_workloads_v2.json"


def wid_of(e):
    return f"{e['family']}/{'x'.join(str(x) for x in e['shape'])}/normal"


def safe(wid):
    return wid.replace("/", "__")


def main(argv):
    out_json = None
    if "--json" in argv:
        i = argv.index("--json")
        out_json = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    if len(argv) != 2:
        raise SystemExit(__doc__)
    rnd, cdir = argv
    cfg = eg.load("config/experiment.json")["merge_gate"]
    entries = [e for e in eg.load(MAP)["workloads"] if e.get("round") == rnd]
    workloads = eg.load(os.path.join(cdir, "workloads.json"), {})
    corr = eg.load(os.path.join(cdir, "correctness.json"), {})
    cold = {k[0]: v for k, v in eg.load_timing(os.path.join(cdir, "timing")).items() if k[1] == "cold"}
    rows, units = {}, []
    for e in entries:
        wid = wid_of(e)
        if wid not in rows:
            w = workloads.get(wid)
            row = {"wid": wid, "family": e["family"], "tier": (w or {}).get("tier"), "changed": (w or {}).get("changed"),
                   "passed_cand": (corr.get(wid) or {}).get("passed"), "failed_at_vr": (corr.get(wid) or {}).get("failed_at_vr")}
            if w is None:
                row["note"] = "not in the gate's workloads.json"
            elif row["tier"] != "train":
                row["note"] = f"tier {row['tier']}, not a training workload"
            if w is not None and not w.get("changed"):
                row["S"], row["S_source"] = 1.0, "unchanged program (identity check): v_r's time carries over"
            elif wid in cold:
                try:
                    r = eg.Ratios(cold[wid], "vr")
                    row.update({"S": 1.0 / r.overall, "S_halves": [1.0 / x for x in (r.half or [])], "S_kind": r.kind,
                                "t_vr_gate_us": r.ref_med, "t_cand_gate_us": r.cand_med, "S_source": "gate, cold"})
                except ValueError as ex:
                    row["S"], row["S_source"] = None, f"no usable cold times: {ex}"
            else:
                row["S"], row["S_source"] = None, "changed but not timed in the gate"
            p = os.path.join("rounds", rnd, "pairing", "records", safe(wid) + ".json")
            pr = eg.load(p)
            if pr is None:
                row["pairing"] = None
            else:
                rc = pr.get("ratios_cold") or {}
                t = rc.get("t_us") or {}
                row["pairing"] = {"t_xla_us": t.get("xla"), "t_best_us": rc.get("t_expert_best_us"),
                                  "best_side": rc.get("t_expert_best_ref"), "label": rc.get("label"),
                                  "t_sides_us": t, "xla_program_sha256": (pr.get("xla") or {}).get("program_sha256")}
                run = eg.load(os.path.join(cdir, "runs", safe(wid), "run.json"))
                vr_prog = ((run or {}).get("sides", {}).get("vr") or {}).get("program_sha256")
                row["same_v1_program_as_pairing"] = (vr_prog == row["pairing"]["xla_program_sha256"]) if vr_prog else None
                if row.get("t_vr_gate_us") and t.get("xla"):
                    row["drift_vr_gate_over_pairing"] = row["t_vr_gate_us"] / t["xla"]
                if t.get("xla") and rc.get("t_expert_best_us"):
                    row["gap_best_v1"] = t["xla"] / rc["t_expert_best_us"]
                    if row.get("S"):
                        row["gap_best_cand"] = row["gap_best_v1"] / row["S"]
            rows[wid] = row
        row = rows[wid]
        u = {"unit": e["unit"], "unit_side": e["unit_side"], "unit_name": e.get("unit_name"), "wid": wid,
             "S": row.get("S")}
        t = ((row.get("pairing") or {}).get("t_sides_us") or {})
        if t.get(e["unit_side"]) and t.get("xla"):
            u["t_unit_us"] = t[e["unit_side"]]
            u["gap_unit_v1"] = t["xla"] / t[e["unit_side"]]
            if row.get("S"):
                u["gap_unit_cand"] = u["gap_unit_v1"] / row["S"]
        else:
            u["t_unit_us"] = None
            u["note"] = "no pairing time for the unit's own expert side"
        units.append(u)

    def agg(vals):
        vals = [v for v in vals if v]
        if not vals:
            return {"n": 0}
        res = {"n": len(vals), "geomean": eg.geomean(vals)}
        if len(vals) >= 2:
            res["ci"] = list(eg.bootstrap_ci(vals, cfg["aggregate_ci_level"], cfg["bootstrap_resamples"], cfg["bootstrap_seed"]))
        return res

    train = [r for r in rows.values() if r.get("tier") == "train"]
    # The session drift compares the same program only (fix of 2026-11-29: until then rows whose gate v2 program differs
    # from the pairing's were counted too, so a difference between two autotuned compiles could pass for drift).
    timed = [r for r in train if r.get("drift_vr_gate_over_pairing")]
    same = [abs(r["drift_vr_gate_over_pairing"] - 1) for r in timed if r.get("same_v1_program_as_pairing")]
    other = [r["drift_vr_gate_over_pairing"] for r in timed if r.get("same_v1_program_as_pairing") is False]
    summary = {
        "round": rnd, "candidate_dir": cdir, "unit_entries": len(units), "unique_units": len(set(u["unit"] for u in units)), "unique_training_workloads": len(train),
        "S_all_training": agg([r.get("S") for r in train]),
        "S_changed_training": agg([r.get("S") for r in train if r.get("changed")]),
        "S_per_unit": agg([u.get("S") for u in units]),
        "gap_best_v1": agg([r.get("gap_best_v1") for r in train]),
        "gap_best_cand": agg([r.get("gap_best_cand") for r in train]),
        "gap_unit_v1": agg([u.get("gap_unit_v1") for u in units]),
        "gap_unit_cand": agg([u.get("gap_unit_cand") for u in units]),
        "units_beating_own_expert_v1": sum(1 for u in units if u.get("gap_unit_v1") and u["gap_unit_v1"] < 1),
        "units_beating_own_expert_cand": sum(1 for u in units if u.get("gap_unit_cand") and u["gap_unit_cand"] < 1),
        "units_without_own_expert_time": sum(1 for u in units if not u.get("t_unit_us")),
        "workloads_without_S": sorted(r["wid"] for r in train if r.get("S") is None),
        "not_training": sorted(r["wid"] for r in rows.values() if r.get("tier") != "train"),
        "drift_max_abs": max(same) if same else None,
        "drift_n": len(same),
        "vr_gate_over_pairing_other_program": [min(other), max(other)] if other else None,
        "vr_gate_over_pairing_other_program_n": len(other),
        "v1_program_differs_from_pairing": sorted(r["wid"] for r in train if r.get("same_v1_program_as_pairing") is False),
    }
    doc = {"summary": summary, "workloads": sorted(rows.values(), key=lambda r: r["wid"]), "units": units,
           "written_by": "tacc/expert_report.py"}
    if out_json:
        if os.path.exists(out_json):
            raise SystemExit(f"{out_json} exists; this report never overwrites")
        with open(out_json, "w") as f:
            json.dump(doc, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
