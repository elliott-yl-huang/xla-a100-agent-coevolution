#!/usr/bin/env python3
"""Round evaluation sets and the cumulative regression suite (references/PROTOCOL.md section 2).

  suite.py make-eval rNN --candidate cK [--gate-run N] [--seed-offset N] [--generator module:function]
      Generate the round evaluation set. Refuses unless rounds/rNN/candidates/cK/freeze.json
      exists, because opening the set freezes the candidate. Shapes come from the contract
      generator (default tools/harness/shapes.py:generate_eval) with the round's frozen seed
      plus the seed offset. The offset is the number of evaluation sets already opened in the round,
      so every gate run of the round gets the next one, in order: a new candidate (after a rejection or
      after an accepted one), and gate run N > 1 of an unchanged candidate after a recorded rule change
      (PROTOCOL section 2), which needs rounds/rNN/candidates/cK/gate_runN/gate_run.json. One set per
      gate run. Omit --seed-offset; a given value must equal that next offset. Shapes already in the round's training batch, in the cumulative suite or in earlier
      evaluation sets are excluded.
  suite.py intake rNN
      Write rounds/rNN/manifest.json from inputs/batches.json and inputs/pairing_table.json: every
      shape and kind of the round's families as training workloads (with contract sha256), and the
      evaluation spec (families, the batch's eval_seed, config eval_shapes_per_family). Once.
  suite.py add-round rNN
      Append the round's training workloads and every opened evaluation set to
      suite/cumulative.json. Existing entries are never removed.
  suite.py required rNN
      Print the workload ids the gate requires for round rNN.

rounds/rNN/manifest.json must hold:
  {"round": "rNN", "train": [{"family", "shape": [...], "kind"}...],
   "eval": {"families": [...], "seed": int, "shapes_per_family": int}}
inputs/model_suite.json: {"models": [{"name": ...}, ...]}
"""
import argparse
import glob
import importlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ledger  # noqa: E402
from evaluate_gate import load  # noqa: E402

CUM = os.path.join("suite", "cumulative.json")


def rdir(r):
    return os.path.join("rounds", r)


def manifest(r):
    m = load(os.path.join(rdir(r), "manifest.json"))
    if m is None:
        raise SystemExit(f"{rdir(r)}/manifest.json missing")
    return m


def eval_sets(r):
    return [load(p) for p in sorted(glob.glob(os.path.join(rdir(r), "eval_sets", "*.json")))]


def wid(e):
    return ledger.workload_id(e["family"], e["shape"], e["kind"])


def cumulative():
    return load(CUM, {"workloads": []})


def seen_shapes():
    seen = set()
    for e in cumulative()["workloads"]:
        seen.add((e["family"], tuple(e["shape"])))
    for p in glob.glob(os.path.join("rounds", "*", "manifest.json")):
        for e in load(p).get("train", []):
            seen.add((e["family"], tuple(e["shape"])))
    for p in glob.glob(os.path.join("rounds", "*", "eval_sets", "*.json")):
        for e in load(p)["workloads"]:
            seen.add((e["family"], tuple(e["shape"])))
    return seen


def intake(r):
    out = os.path.join(rdir(r), "manifest.json")
    if os.path.exists(out):
        raise SystemExit(f"{out} exists; a round manifest is frozen once")
    batches = load(os.path.join("inputs", "batches.json"))
    rnd = next((x for x in batches["rounds"] if x["round"] == r), None)
    if rnd is None:
        raise SystemExit(f"{r} is not in inputs/batches.json")
    table = {f["family"]: f for f in load(os.path.join("inputs", "pairing_table.json"))["families"]}
    cfg = load(os.path.join("config", "experiment.json"))
    train = []
    for fam in rnd["families"]:
        f = table[fam]
        for s in f["shapes"]:
            for kind in s.get("kinds") or ["normal"]:
                train.append({"family": fam, "shape": list(s["shape"]), "kind": kind, "role": s.get("role"),
                              "contract_sha256": f["contract_sha256"], "status": f["status"]})
    doc = {"round": r, "families": rnd["families"], "train": train,
           "eval": {"families": rnd["families"], "seed": rnd["eval_seed"],
                    "shapes_per_family": cfg["rounds"]["eval_shapes_per_family"]["value"]},
           "inputs_sha256": {p: ledger.sha256_file(p) for p in ("inputs/batches.json", "inputs/pairing_table.json",
                                                                 "config/experiment.json")}}
    ledger.write_new(out, doc)
    ledger.append(os.path.join(rdir(r), "ledger.jsonl"), {"kind": "intake", "round": r, "families": rnd["families"],
                                                         "n_train": len(train), "sha256": ledger.sha256_file(out)})
    return doc


def make_eval(r, cand, offset=None, generator="harness.shapes:generate_eval", gate_run=1):
    cdir = os.path.join(rdir(r), "candidates", cand)
    if not os.path.exists(os.path.join(cdir, "freeze.json")):
        raise SystemExit(f"candidate {r}/{cand} is not frozen; the evaluation set stays sealed")
    runs = [s.get("gate_run", 1) for s in eval_sets(r) if s.get("opened_for_candidate") == cand]
    if gate_run in runs:
        raise SystemExit(f"an evaluation set was already opened for {r}/{cand} gate run {gate_run}")
    if runs and gate_run == 1 or gate_run > 1 and not os.path.exists(os.path.join(cdir, f"gate_run{gate_run}", "gate_run.json")):
        raise SystemExit(f"a repeated gate run of {r}/{cand} needs --gate-run N and {cdir}/gate_runN/gate_run.json")
    nxt = len(eval_sets(r))
    if offset is None:
        offset = nxt
    elif offset != nxt:
        raise SystemExit(f"seed offset must be {nxt}: the number of evaluation sets already opened in {r} "
                         "(one per gate run, in order); omit --seed-offset")
    spec = manifest(r)["eval"]
    seed = spec["seed"] + offset
    out = os.path.join(rdir(r), "eval_sets", f"seed{seed}.json")
    if os.path.exists(out):
        raise SystemExit(f"{out} exists; an evaluation set is generated once")
    mod, fn = generator.split(":")
    gen = getattr(importlib.import_module(mod), fn)
    exclude = seen_shapes()
    workloads = []
    for fam in spec["families"]:
        for e in gen(fam, seed, spec["shapes_per_family"], exclude):
            if (fam, tuple(e["shape"])) in exclude:
                raise SystemExit(f"generator returned an excluded shape for {fam}")
            exclude.add((fam, tuple(e["shape"])))
            workloads.append({"family": fam, "shape": list(e["shape"]), "kind": e.get("kind", "normal")})
    doc = {"round": r, "opened_for_candidate": cand, "gate_run": gate_run, "seed": seed, "seed_offset": offset,
           "workloads": workloads}
    ledger.write_new(out, doc)
    ledger.append(os.path.join(rdir(r), "ledger.jsonl"), {"kind": "open_eval_set", "round": r, "candidate": cand,
                                                         "gate_run": gate_run, "seed": seed, "n": len(workloads),
                                                         "sha256": ledger.sha256_file(out)})
    return doc


def add_round(r):
    cum = cumulative()
    have = {wid(e) for e in cum["workloads"]}
    added = 0
    m = manifest(r)
    sources = [(e, f"{r}/train") for e in m.get("train", [])]
    for s in eval_sets(r):
        sources += [(e, f"{r}/eval@seed{s['seed']}") for e in s["workloads"]]
    for e, src in sources:
        if wid(e) in have:
            continue
        cum["workloads"].append({"family": e["family"], "shape": list(e["shape"]), "kind": e["kind"], "source": src})
        have.add(wid(e))
        added += 1
    os.makedirs("suite", exist_ok=True)
    tmp = CUM + ".tmp"
    with open(tmp, "w") as f:
        json.dump(cum, f, indent=1)
    os.replace(tmp, CUM)
    ledger.append(os.path.join("suite", "ledger.jsonl"), {"kind": "add_round", "round": r, "added": added,
                                                         "total": len(cum["workloads"])})
    return added


def required(r):
    m = manifest(r)
    ids = [wid(e) for e in m.get("train", [])]
    for s in eval_sets(r):
        ids += [wid(e) for e in s["workloads"]]
    ids += [wid(e) for e in cumulative()["workloads"]]
    ids += [f"model/{x['name']}" for x in load(os.path.join("inputs", "model_suite.json"), {"models": []})["models"]]
    out, seen = [], set()
    for i in ids:
        if i not in seen:
            out.append(i)
            seen.add(i)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("make-eval")
    p.add_argument("round")
    p.add_argument("--candidate", required=True)
    p.add_argument("--seed-offset", type=int, default=None, help="default: the next offset in the round")
    p.add_argument("--gate-run", type=int, default=1)
    p.add_argument("--generator", default="harness.shapes:generate_eval")
    sub.add_parser("intake").add_argument("round")
    sub.add_parser("add-round").add_argument("round")
    sub.add_parser("required").add_argument("round")
    a = ap.parse_args(argv)
    if a.cmd == "make-eval":
        doc = make_eval(a.round, a.candidate, a.seed_offset, a.generator, a.gate_run)
        print(f"opened {len(doc['workloads'])} evaluation workloads, seed {doc['seed']}")
    elif a.cmd == "intake":
        doc = intake(a.round)
        print(f"{a.round}: {len(doc['families'])} families, {len(doc['train'])} training workloads")
    elif a.cmd == "add-round":
        print(f"added {add_round(a.round)} workloads to {CUM}")
    else:
        print("\n".join(required(a.round)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
