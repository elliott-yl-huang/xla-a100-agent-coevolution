#!/usr/bin/env python3
"""Summary of round r04's S9 rerun (versions/v4/cumulative: the cumulative suite of rounds 1 to 3 and the model suite on
v1 and v4). Records only, no GPU; it never overwrites its output. A copy of tacc/r02_s9_summary.py (round 2's, for v3)
with v4 in place of v3, plus two cross-checks against earlier records of the same programs.

    python3 -I tacc/r04_s9_summary.py --json versions/v4/s9_summary.json

Per workload (run.json and the cold timing record): the oracle check on each side, whether the two generated programs
are identical (program_sha256; identical ones are timed once and aliased, so their ratio is 1 by construction), and for
the others t_v4 / t_v1 from the medians of the cold ABBA record (tools/evaluate_gate.py side_samples), with the per-half
ratios. A workload is listed as slower when both half ratios exceed the merge gate's per-workload limit (the noise rule
of MERGE_GATE section 3, without its re-measurement). Aggregates: geomean of t_v1 / t_v4 with the gate's bootstrap
(config merge_gate), over the changed workloads and over all (an unchanged one counts 1), for the cumulative suite and
the model suite separately.

Cross-checks (added for v4):
- against c2's gate (rounds/r04/candidates/c2/runs, the same workload directory names): whether v4's program equals the
  gate's candidate program and v1's the gate's v1 program, and v4's compile wall time over the candidate's;
- against round 2's S9 rerun (versions/v3/s9_summary.json and versions/v3/cumulative): for the workloads both reruns
  hold, whether v4's program equals v3's there, and the ratio of the two reruns' t_vr / t_v1 on the changed ones
  (cross-session reproduction of the same programs)."""
import glob
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import evaluate_gate as eg  # noqa: E402

RUNS = "versions/v4/cumulative"
GATE_RUNS = "rounds/r04/candidates/c2/runs"
PREV_RUNS = "versions/v3/cumulative"
PREV_SUMMARY = "versions/v3/s9_summary.json"


def side(path, name):
    if not os.path.exists(path):
        return None
    return eg.load(path)["sides"].get(name)


def main(argv):
    if len(argv) != 2 or argv[0] != "--json":
        raise SystemExit(__doc__)
    out = argv[1]
    if os.path.exists(out):
        raise SystemExit(f"{out} exists; this summary never overwrites")
    cfg = eg.load("config/experiment.json")["merge_gate"]
    limit = cfg["max_slowdown_vs_v1"]
    prev = {r["wid"]: r for r in eg.load(PREV_SUMMARY)["workloads"]}
    # eg.load_timing checks all three gate sides; an S9 record has two (v1, vr), so the records are read directly
    cold = {}
    for p in sorted(glob.glob(os.path.join(RUNS, "timing", "*__cold.json"))):
        rec = eg.load(p)
        if rec["mode"] != "cold" or rec["workload"] in cold:
            raise SystemExit(f"{p}: unexpected mode or duplicate workload")
        cold[rec["workload"]] = rec
    rows = []
    for rp in sorted(glob.glob(os.path.join(RUNS, "*", "run.json"))):
        run = eg.load(rp)
        wid = run["wid"]
        d = os.path.basename(os.path.dirname(rp))
        s = run["sides"]
        row = {"wid": wid, "suite": "model" if wid.startswith("model/") else "cumulative",
               "family": wid.split("/")[1] if wid.startswith("model/") else wid.split("/")[0],
               "passed_v1": s["v1"].get("check", {}).get("passed"), "passed_v4": s["vr"].get("check", {}).get("passed"),
               "identical": s["v1"].get("program_sha256") == s["vr"].get("program_sha256"),
               "compile_wall_s": [s["v1"].get("compile_wall_s"), s["vr"].get("compile_wall_s")]}
        g_cand = side(os.path.join(GATE_RUNS, d, "run.json"), "cand")
        g_v1 = side(os.path.join(GATE_RUNS, d, "run.json"), "v1")
        if g_cand is not None:
            row["v4_as_gate_cand"] = g_cand.get("program_sha256") == s["vr"].get("program_sha256")
            row["v1_as_gate_v1"] = g_v1 is not None and g_v1.get("program_sha256") == s["v1"].get("program_sha256")
            cw, vw = g_cand.get("compile_wall_s"), s["vr"].get("compile_wall_s")
            if cw and vw:
                row["compile_v4_over_gate_cand"] = vw / cw
        p_vr = side(os.path.join(PREV_RUNS, d, "run.json"), "vr")
        if p_vr is not None:
            row["v4_as_v3_in_r02_s9"] = p_vr.get("program_sha256") == s["vr"].get("program_sha256")
        rec = cold.get(wid)
        if rec is None:
            row["note"] = "no cold timing record"
        elif row["identical"]:
            row["ratio_v4_over_v1"] = 1.0
            row["aliases"] = rec.get("aliases") or run.get("timing", {}).get("aliases")
        else:
            c, r = eg.side_samples(rec, "vr"), eg.side_samples(rec, "v1")
            if c is None or r is None:
                row["note"] = "a side is untimed: " + json.dumps(rec.get("untimed", {}))[:300]
            else:
                row["t_v1_us"], row["t_v4_us"] = r["value"], c["value"]
                row["ratio_v4_over_v1"] = c["value"] / r["value"]
                row["kinds"] = [r["kind"], c["kind"]]
                if c["kind"] == r["kind"] == "full":
                    row["half_ratios"] = [eg.median(c["a"]) / eg.median(r["a"]), eg.median(c["b"]) / eg.median(r["b"])]
                    row["slower_than_limit"] = all(h > limit for h in row["half_ratios"])
                else:
                    row["slower_than_limit"] = row["ratio_v4_over_v1"] > limit
                pr = prev.get(wid, {}).get("ratio_v3_over_v1")
                if pr and not prev[wid].get("identical") and row.get("v4_as_v3_in_r02_s9"):
                    row["ratio_over_r02_s9"] = row["ratio_v4_over_v1"] / pr
        rows.append(row)

    def agg(sel):
        sp_all = [1.0 / r["ratio_v4_over_v1"] for r in sel if r.get("ratio_v4_over_v1")]
        sp_chg = [1.0 / r["ratio_v4_over_v1"] for r in sel if r.get("ratio_v4_over_v1") and not r["identical"]]
        res = {"n": len(sel), "passed_both": sum(bool(r["passed_v1"]) and bool(r["passed_v4"]) for r in sel),
               "failed_v1": [r["wid"] for r in sel if not r["passed_v1"]],
               "failed_v4": [r["wid"] for r in sel if not r["passed_v4"]],
               "identical": sum(r["identical"] for r in sel), "changed": len(sp_chg),
               "changed_all": [r["wid"] for r in sel if not r["identical"]],
               "untimed": [r["wid"] for r in sel if r.get("note")],
               "slower_than_limit": [r["wid"] for r in sel if r.get("slower_than_limit")]}
        for name, v in (("all", sp_all), ("changed_only", sp_chg)):
            if v:
                d = {"n": len(v), "geomean_speedup_v4_over_v1": eg.geomean(v), "min": min(v), "max": max(v)}
                if len(v) >= 2:
                    d["ci"] = list(eg.bootstrap_ci(v, cfg["aggregate_ci_level"], cfg["bootstrap_resamples"],
                                                   cfg["bootstrap_seed"]))
                res[name] = d
        chg = sorted((r for r in sel if r.get("ratio_v4_over_v1") and not r["identical"]),
                     key=lambda r: r["ratio_v4_over_v1"])
        res["best"] = [(r["wid"], 1.0 / r["ratio_v4_over_v1"]) for r in chg[:3]]
        res["worst"] = [(r["wid"], 1.0 / r["ratio_v4_over_v1"]) for r in chg[-3:][::-1]]
        fams = {}
        for r in sel:
            f = fams.setdefault(r["family"], {"n": 0, "changed": 0})
            f["n"] += 1
            f["changed"] += not r["identical"]
        res["families"] = fams
        g = [r for r in sel if "v4_as_gate_cand" in r]
        res["vs_c2_gate"] = {"n": len(g), "v4_as_gate_cand": sum(r["v4_as_gate_cand"] for r in g),
                             "v1_as_gate_v1": sum(r["v1_as_gate_v1"] for r in g),
                             "differ": [r["wid"] for r in g if not (r["v4_as_gate_cand"] and r["v1_as_gate_v1"])],
                             "missing": [r["wid"] for r in sel if "v4_as_gate_cand" not in r]}
        cr = sorted((r["compile_v4_over_gate_cand"], r["wid"]) for r in g if r.get("compile_v4_over_gate_cand"))
        if cr:
            res["vs_c2_gate"]["compile_v4_over_gate_cand"] = {
                "n": len(cr), "median": statistics.median(x for x, _ in cr),
                "above_2": [(w, x) for x, w in cr if x > 2.0], "below_0.5": [(w, x) for x, w in cr if x < 0.5]}
        p = [r for r in sel if "v4_as_v3_in_r02_s9" in r]
        rp = sorted(abs(r["ratio_over_r02_s9"] - 1.0) for r in sel if r.get("ratio_over_r02_s9"))
        res["vs_r02_s9"] = {"n": len(p), "v4_as_v3": sum(r["v4_as_v3_in_r02_s9"] for r in p),
                            "differ": [r["wid"] for r in p if not r["v4_as_v3_in_r02_s9"]]}
        if rp:
            res["vs_r02_s9"]["ratio_reproduction"] = {
                "n": len(rp), "median_abs_dev": statistics.median(rp), "max_abs_dev": rp[-1],
                "max_wid": max((r for r in sel if r.get("ratio_over_r02_s9")),
                               key=lambda r: abs(r["ratio_over_r02_s9"] - 1.0))["wid"]}
        return res

    doc = {"runs": RUNS, "limit": limit, "utc": __import__("time").strftime("%Y-%m-%dT%H:%M:%SZ", __import__("time").gmtime()),
           "cumulative": agg([r for r in rows if r["suite"] == "cumulative"]),
           "model": agg([r for r in rows if r["suite"] == "model"]), "workloads": rows}
    with open(out + ".tmp", "w") as f:
        json.dump(doc, f, indent=1)
    os.replace(out + ".tmp", out)
    for k in ("cumulative", "model"):
        print(k, json.dumps({x: doc[k][x] for x in doc[k] if x not in ("families", "changed_all")}, indent=1))
        print(k, "families", json.dumps(doc[k]["families"]))


if __name__ == "__main__":
    main(sys.argv[1:])
