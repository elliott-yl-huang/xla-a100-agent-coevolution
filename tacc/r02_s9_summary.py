#!/usr/bin/env python3
"""Summary of round r02's S9 rerun (versions/v3/cumulative: the cumulative suite and the model suite on v1 and v3).
Records only, no GPU; it never overwrites its output.

    python3 -I tacc/r02_s9_summary.py --json versions/v3/s9_summary.json

Per workload (run.json and the cold timing record): the oracle check on each side, whether the two generated programs
are identical (program_sha256; identical ones are timed once and aliased, so their ratio is 1 by construction), and for
the others t_v3 / t_v1 from the medians of the cold ABBA record (tools/evaluate_gate.py side_samples), with the per-half
ratios. A workload is listed as slower when both half ratios exceed the merge gate's per-workload limit (the noise rule
of MERGE_GATE section 3, without its re-measurement). Aggregates: geomean of t_v1 / t_v3 with the gate's bootstrap
(config merge_gate), over the changed workloads and over all (an unchanged one counts 1), for the cumulative suite and
the model suite separately."""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import evaluate_gate as eg  # noqa: E402

RUNS = "versions/v3/cumulative"


def main(argv):
    if len(argv) != 2 or argv[0] != "--json":
        raise SystemExit(__doc__)
    out = argv[1]
    if os.path.exists(out):
        raise SystemExit(f"{out} exists; this summary never overwrites")
    cfg = eg.load("config/experiment.json")["merge_gate"]
    limit = cfg["max_slowdown_vs_v1"]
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
        s = run["sides"]
        row = {"wid": wid, "suite": "model" if wid.startswith("model/") else "cumulative",
               "family": wid.split("/")[1] if wid.startswith("model/") else wid.split("/")[0],
               "passed_v1": s["v1"].get("check", {}).get("passed"), "passed_v3": s["vr"].get("check", {}).get("passed"),
               "identical": s["v1"].get("program_sha256") == s["vr"].get("program_sha256"),
               "compile_wall_s": [s["v1"].get("compile_wall_s"), s["vr"].get("compile_wall_s")]}
        rec = cold.get(wid)
        if rec is None:
            row["note"] = "no cold timing record"
        elif row["identical"]:
            row["ratio_v3_over_v1"] = 1.0
            row["aliases"] = rec.get("aliases") or run.get("timing", {}).get("aliases")
        else:
            c, r = eg.side_samples(rec, "vr"), eg.side_samples(rec, "v1")
            if c is None or r is None:
                row["note"] = "a side is untimed: " + json.dumps(rec.get("untimed", {}))[:300]
            else:
                row["t_v1_us"], row["t_v3_us"] = r["value"], c["value"]
                row["ratio_v3_over_v1"] = c["value"] / r["value"]
                row["kinds"] = [r["kind"], c["kind"]]
                if c["kind"] == r["kind"] == "full":
                    row["half_ratios"] = [eg.median(c["a"]) / eg.median(r["a"]), eg.median(c["b"]) / eg.median(r["b"])]
                    row["slower_than_limit"] = all(h > limit for h in row["half_ratios"])
                else:
                    row["slower_than_limit"] = row["ratio_v3_over_v1"] > limit
        rows.append(row)

    def agg(sel):
        sp_all = [1.0 / r["ratio_v3_over_v1"] for r in sel if r.get("ratio_v3_over_v1")]
        sp_chg = [1.0 / r["ratio_v3_over_v1"] for r in sel if r.get("ratio_v3_over_v1") and not r["identical"]]
        res = {"n": len(sel), "passed_both": sum(bool(r["passed_v1"]) and bool(r["passed_v3"]) for r in sel),
               "failed_v1": [r["wid"] for r in sel if not r["passed_v1"]],
               "failed_v3": [r["wid"] for r in sel if not r["passed_v3"]],
               "identical": sum(r["identical"] for r in sel), "changed": len(sp_chg),
               "untimed": [r["wid"] for r in sel if r.get("note")],
               "slower_than_limit": [r["wid"] for r in sel if r.get("slower_than_limit")]}
        for name, v in (("all", sp_all), ("changed_only", sp_chg)):
            if v:
                d = {"n": len(v), "geomean_speedup_v3_over_v1": eg.geomean(v), "min": min(v), "max": max(v)}
                if len(v) >= 2:
                    d["ci"] = list(eg.bootstrap_ci(v, cfg["aggregate_ci_level"], cfg["bootstrap_resamples"],
                                                   cfg["bootstrap_seed"]))
                res[name] = d
        chg = sorted((r for r in sel if r.get("ratio_v3_over_v1") and not r["identical"]),
                     key=lambda r: r["ratio_v3_over_v1"])
        res["best"] = [(r["wid"], 1.0 / r["ratio_v3_over_v1"]) for r in chg[:3]]
        res["worst"] = [(r["wid"], 1.0 / r["ratio_v3_over_v1"]) for r in chg[-3:][::-1]]
        fams = {}
        for r in sel:
            f = fams.setdefault(r["family"], {"n": 0, "changed": 0})
            f["n"] += 1
            f["changed"] += not r["identical"]
        res["families"] = fams
        return res

    doc = {"runs": RUNS, "limit": limit, "utc": __import__("time").strftime("%Y-%m-%dT%H:%M:%SZ", __import__("time").gmtime()),
           "cumulative": agg([r for r in rows if r["suite"] == "cumulative"]),
           "model": agg([r for r in rows if r["suite"] == "model"]), "workloads": rows}
    with open(out + ".tmp", "w") as f:
        json.dump(doc, f, indent=1)
    os.replace(out + ".tmp", out)
    for k in ("cumulative", "model"):
        print(k, json.dumps({x: doc[k][x] for x in doc[k] if x != "families"}, indent=1))
        print(k, "families", json.dumps(doc[k]["families"]))


if __name__ == "__main__":
    main(sys.argv[1:])
