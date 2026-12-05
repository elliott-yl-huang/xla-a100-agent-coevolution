#!/usr/bin/env python3
"""Write the round inputs of the XLA part from the A100 expert corpus.

  make_round_inputs.py [--eval-seed-base 20262124]

Reads   inputs/expert_corpus_a100/corpus.json, batches.json
        inputs/reference/iree_sm120_pairing_table.json   (source of the frozen workload contracts)
Writes  inputs/pairing_table.json   one record per contract family that has A100-native experts in
                                    the corpus, with its contract, shapes and expert units, and
                                    NO measurements: status "unpaired"
        inputs/batches.json         the rounds, in corpus-batch order (tools/suite.py intake format)

A corpus family enters the pairing table only if the harness already has a workload contract for
it (tools/harness/workloads.py). The contract and its training shapes are the IREE part's, kept
byte-identical (same contract_sha256), so both stacks are measured on the same workloads. Every
timing, ratio and label of the IREE table is dropped: those are IREE-on-RTX-5060-Ti numbers and
say nothing about XLA on an A100. tools/pair.py fills the A100 numbers in.
Corpus families without a contract are listed in the output's "contracts_to_write".

--heldout-file names a JSON list of contract family ids kept by the user outside the repository.
Those families are left out of both outputs. The corpus files still show which corpus families map
to a harness contract, so an agent could work out what is missing: for a strict split, also remove
the held-out families' units from the corpus before the session (docs/XLA_PORT_NOTES.md section 7).
"""
import argparse
import collections
import hashlib
import json
import os

KEEP_SHAPE = ("shape", "role", "kinds")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--eval-seed-base", type=int, default=20262124)
    ap.add_argument("--heldout-file", help="JSON list of contract family ids to leave out (the hidden held-out split). "
                                           "The file must live outside this repository; its content is never copied into the outputs")
    a = ap.parse_args()
    held = set()
    if a.heldout_file:
        repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        if os.path.abspath(a.heldout_file).startswith(repo + os.sep):
            raise SystemExit("the held-out split must be kept outside the repository (references/PROTOCOL.md section 2)")
        held = set(json.load(open(a.heldout_file)))
    corpus = json.load(open("inputs/expert_corpus_a100/corpus.json"))
    cb = json.load(open("inputs/expert_corpus_a100/batches.json"))
    ref = {f["family"]: f for f in json.load(open("inputs/reference/iree_sm120_pairing_table.json"))["families"]}
    by_contract = collections.defaultdict(list)
    for u in corpus["units"]:
        if u["harness_contract"]:
            by_contract[u["harness_contract"]].append(u)
    wrappers = {d: sorted(os.listdir(os.path.join("inputs/expert_wrappers", d)))
                for d in sorted(os.listdir("inputs/expert_wrappers")) if os.path.isdir(os.path.join("inputs/expert_wrappers", d))}
    fams = []
    unknown = held - set(by_contract)
    if unknown:
        raise SystemExit(f"held-out ids that are not contract families of the corpus: {len(unknown)} (not printed)")
    for fid in sorted(by_contract):
        if fid in held:
            continue
        src, units = ref[fid], by_contract[fid]
        sha = hashlib.sha256(json.dumps(src["contract"], sort_keys=True).encode()).hexdigest()
        if sha != src["contract_sha256"]:
            raise SystemExit(f"{fid}: contract hash differs from the reference table")
        fams.append({
            "family": fid, "name": src["name"], "category": src["category"],
            "status": "unpaired",
            "status_note": "contract and shapes are frozen; no A100 measurement yet (run tools/pair.py, then relabel)",
            "contract": src["contract"], "contract_sha256": sha,
            "experts_a100": {
                "rule": "config/experiment.json expert_filter: sm80-native units of the A100 corpus only",
                "tuned_for": "sm_80 family",
                "corpus_families": sorted({u["family"] for u in units}),
                "corpus_batches": sorted({u["batch"] for u in units}),
                "n_units": len(units),
                "unit_ids": [u["id"] for u in units],
                "sources": sorted({f"{u['source']}@{u['commit'][:8]}" for u in units}),
                "wrapper_files": [f"inputs/expert_wrappers/{fid}/{w}" for w in wrappers.get(fid, [])],
                "wrapper_note": "the IREE part's wrapper instantiates the same sm80 kernel; rebuild it for sm_80 (inputs/expert_wrappers/README.md)"
                                if wrappers.get(fid) else "no wrapper yet: instantiate one corpus unit through the library's public template parameters",
            },
            "experts": [], "references": src.get("references", []),
            "shapes": [{k: s[k] for k in KEEP_SHAPE if k in s} for s in src["shapes"]],
            "outcome": None,
        })
    order = [b["batch"] for b in cb["batches"]]
    rounds, n = [], 0
    for b in order:
        here = [f["family"] for f in fams if f["experts_a100"]["corpus_batches"][0] == b]
        if not here:
            continue
        n += 1
        rounds.append({"round": f"r{n:02d}", "corpus_batch": b, "families": here, "eval_seed": a.eval_seed_base + 1000 * (n - 1)})
    have = {u["family"] for us in by_contract.values() for u in us}
    todo = sorted({(u["family"], u["operator"], u["precision"], u["batch"]) for u in corpus["units"] if u["family"] not in have})
    table = {"written_by": "tools/corpus/make_round_inputs.py", "compiler": "XLA v1 (config/experiment.json xla_v1)",
             "gpu": "NVIDIA A100 (sm_80)", "timing": "none yet: every family is unpaired",
             "note": "Contracts and training shapes are the IREE part's (same contract_sha256). Experts are sm80-native units of "
                     "inputs/expert_corpus_a100/corpus.json. " +
                     ("Held-out families were removed with --heldout-file; this file does not say which or how many."
                      if held else
                      "No held-out family has been removed: draw the hidden held-out split before any A100 result is read "
                      "(references/PROTOCOL.md section 2) and regenerate this file with --heldout-file."),
             "heldout_removed": bool(held),
             "families": fams,
             "contracts_to_write": [{"corpus_family": f, "operator": o, "precision": p, "corpus_batch": b} for f, o, p, b in todo]}
    with open("inputs/pairing_table.json", "w") as f:
        json.dump(table, f, indent=1)
        f.write("\n")
    with open("inputs/batches.json", "w") as f:
        json.dump({"rule": "one round per corpus batch that holds at least one contract family, in corpus-batch order "
                           "(inputs/expert_corpus_a100/batches.json); eval_seed is the seed tools/suite.py make-eval uses for that round",
                   "n_families": len(fams), "rounds": rounds}, f, indent=1)
        f.write("\n")
    print(json.dumps({"families": [f["family"] for f in fams], "rounds": [(r["round"], r["corpus_batch"], r["families"]) for r in rounds],
                      "units_with_contract": sum(len(v) for v in by_contract.values()), "corpus_families_without_contract": len(todo)}))


if __name__ == "__main__":
    main()
