#!/usr/bin/env python3
"""Turn run_workload.py results into the files evaluate_gate.py reads, and keep known-failure lists.

  gate_collect.py collect rNN cK --runs DIR --vr vK [--gate-run N]
      For every workload the gate requires (tools/suite.py required rNN), read DIR/<wid>/run.json
      and identity.json and write rounds/rNN/candidates/cK/workloads.json and correctness.json.
      Copies DIR/timing/<wid>__<mode>.json and DIR/remeasure/... of changed, timed workloads into
      the candidate's timing/ and remeasure/. Refuses unless the candidate is frozen. Gate run N > 1
      (PROTOCOL section 2) writes into candidates/cK/gate_runN/ instead, which must hold gate_run.json.
  gate_collect.py known-failures vK --runs DIR --side SIDE [--append]
      Write versions/vK/known_failures.json from DIR: every workload whose check failed on SIDE
      (compile failure, oracle failure or run timeout). With --append, add to the existing list
      (S9, after a rerun of the cumulative suite); entries are never removed.

Tiers: eval (the set opened for this candidate and gate run) > validation (sets opened for earlier
candidates or gate runs of the round) > train > cumulative > model, by where the workload id is first found.
"timed" is false for correctness-only kinds ("scaled").
"""
import argparse
import glob
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import suite  # noqa: E402
from harness import common as C  # noqa: E402


def known_failures(version):
    doc = C.load_json(os.path.join("versions", version, "known_failures.json"), {"entries": []})
    return {e["workload"] for e in doc["entries"]}


def tiers(r, cand, gate_run=1):
    """Only the evaluation set opened for this candidate and gate run is tier "eval" (M3, M4). Sets
    opened for earlier candidates or gate runs of the round are "validation" data (PROTOCOL section 2):
    still required for M2 and M5, never for M3 or M4."""
    out = {}
    m = suite.manifest(r)
    sets = suite.eval_sets(r)
    for s in sets:
        if s.get("opened_for_candidate") == cand and s.get("gate_run", 1) == gate_run:
            for e in s["workloads"]:
                out.setdefault(suite.wid(e), "eval")
    for s in sets:
        for e in s["workloads"]:
            out.setdefault(suite.wid(e), "validation")
    for e in m.get("train", []):
        out.setdefault(suite.wid(e), "train")
    for e in suite.cumulative()["workloads"]:
        out.setdefault(suite.wid(e), "cumulative")
    for x in C.load_json(os.path.join("inputs", "model_suite.json"), {"models": []})["models"]:
        out.setdefault(f"model/{x['name']}", "model")
    return out


def collect(r, cand, runs, vr, gate_run=1):
    cdir = os.path.join("rounds", r, "candidates", cand)
    if not os.path.exists(os.path.join(cdir, "freeze.json")):
        raise SystemExit(f"{cdir}/freeze.json missing: collect only for a frozen candidate")
    if gate_run > 1:
        cdir = os.path.join(cdir, f"gate_run{gate_run}")
        if not os.path.exists(os.path.join(cdir, "gate_run.json")):
            raise SystemExit(f"{cdir}/gate_run.json missing: a repeated gate run must record why")
    kf = known_failures(vr)
    workloads, corr, missing = {}, {}, []
    tier = tiers(r, cand, gate_run)
    for wid in suite.required(r):
        fam, _, kind = C.parse_wid(wid)
        run = C.load_json(os.path.join(runs, C.safe(wid), "run.json"))
        ident = C.load_json(os.path.join(runs, C.safe(wid), "identity.json"))
        if run is None or ident is None or "cand" not in run["sides"] or "vr" not in run["sides"]:
            missing.append(wid)
            continue
        changed = bool(ident.get("changed_vs_vr"))
        timed = kind != "scaled"
        workloads[wid] = {"family": fam if fam != "model" else wid, "tier": tier.get(wid, "cumulative"),
                          "kind": "model" if fam == "model" else "kernel", "changed": changed, "timed": timed,
                          "changed_dispatches": ident.get("changed_dispatches_vs_vr", [])}
        cchk, vchk = run["sides"]["cand"].get("check", {}), run["sides"]["vr"].get("check", {})
        corr[wid] = {"passed": bool(cchk.get("passed")), "known_failure_at_vr": wid in kf,
                     "failed_at_vr": not vchk.get("passed"), "needs_evidence": bool(cchk.get("check", {}).get("needs_evidence")),
                     "error": cchk.get("error") or cchk.get("check", {}).get("error")}
        if changed and timed:
            for sub in ("timing", "remeasure"):
                for p in glob.glob(os.path.join(runs, sub, f"{C.safe(wid)}__*.json")):
                    dst = os.path.join(cdir, sub, os.path.basename(p))
                    if not os.path.exists(dst):
                        os.makedirs(os.path.dirname(dst), exist_ok=True)
                        shutil.copy2(p, dst)
    if missing:
        print(f"WARNING: {len(missing)} required workloads have no complete run (M2 will be NEEDS_EVIDENCE): {missing[:10]}")
    for name, obj in (("workloads.json", workloads), ("correctness.json", corr)):
        p = os.path.join(cdir, name)
        if os.path.exists(p):
            os.rename(p, p + f".before_{C.utc().replace(':', '')}")
        with open(p, "w") as f:
            json.dump(obj, f, indent=1)
    C.append_jsonl(os.path.join("rounds", r, "ledger.jsonl"),
                   {"kind": "gate_collect", "round": r, "candidate": cand, "gate_run": gate_run, "runs": runs, "vr": vr,
                    "n": len(workloads),
                    "missing": missing, "changed": sum(v["changed"] for v in workloads.values())})
    print(f"{len(workloads)} workloads ({sum(v['changed'] for v in workloads.values())} changed), {len(missing)} missing")


def known(version, runs, side, append):
    p = os.path.join("versions", version, "known_failures.json")
    doc = C.load_json(p, {"entries": []})
    if os.path.exists(p) and not append:
        raise SystemExit(f"{p} exists; use --append to add entries")
    have = {e["workload"] for e in doc["entries"]}
    added = 0
    for rp in sorted(glob.glob(os.path.join(runs, "*", "run.json"))):
        run = C.load_json(rp)
        s = run["sides"].get(side)
        if s is None or run["wid"] in have:
            continue
        chk = s.get("check", {})
        if s["compile_rc"] != 0 or not chk.get("passed"):
            reason = ("compile failed" + (" (timeout)" if s.get("compile_timed_out") else "")) if s["compile_rc"] != 0 else \
                (chk.get("error") or chk.get("check", {}).get("error") or "oracle check failed")
            doc["entries"].append({"workload": run["wid"], "reason": reason, "run": rp, "found_utc": C.utc()})
            have.add(run["wid"])
            added += 1
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp", "w") as f:
        json.dump(doc, f, indent=1)
    os.replace(p + ".tmp", p)
    C.append_jsonl(os.path.join("versions", "ledger.jsonl"), {"kind": "known_failures", "version": version, "added": added,
                                                              "total": len(doc["entries"]), "runs": runs})
    print(f"{added} known failures added; {len(doc['entries'])} in total")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("collect")
    p.add_argument("round")
    p.add_argument("candidate")
    p.add_argument("--runs", required=True)
    p.add_argument("--vr", required=True)
    p.add_argument("--gate-run", type=int, default=1)
    k = sub.add_parser("known-failures")
    k.add_argument("version")
    k.add_argument("--runs", required=True)
    k.add_argument("--side", required=True)
    k.add_argument("--append", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "collect":
        collect(a.round, a.candidate, a.runs, a.vr, a.gate_run)
    else:
        known(a.version, a.runs, a.side, a.append)
    return 0


if __name__ == "__main__":
    sys.exit(main())
