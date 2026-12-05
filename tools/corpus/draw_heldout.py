#!/usr/bin/env python3
"""Draw the hidden held-out split without showing it (references/PROTOCOL.md section 2).

The protocol gives this draw to the user, so that no agent knows the split. On 2026-11-25 the user
delegated it to the agent: a random draw, the number of families left to the agent. This tool keeps
as much of the rule as a delegated draw can: nobody chooses the randomness, the result is written
outside the repository, and nothing that names a pick is printed. Whoever runs it must not open the
files it writes.

  draw_heldout.py --out-dir <new directory outside the repository> --n 2 --exclude fam01 fam17

Reads   inputs/expert_corpus_a100/corpus.json            the contract families that have A100 experts
        inputs/reference/iree_sm120_pairing_table.json   their operator categories and contracts
Writes  <out-dir>/heldout_families.json   JSON list of family ids, for make_round_inputs.py --heldout-file
        <out-dir>/heldout_package.json    the list, the seed for held-out shapes, and how the draw was made
        <out-dir>/README.txt              what the directory is; it names no family

Rule. Candidates: the contract families of the corpus, minus --exclude (a family whose A100 pairing
result has been read can no longer be held out). The sorted candidates are shuffled with a seed from
the operating system; the first one is taken, then each next one whose operator category is not
taken yet, until n are drawn. So the split is stratified by category: no two held-out families share
one. The seed is stored in the package, which makes the draw checkable after the release.
"""
import argparse
import hashlib
import json
import os
import random
import secrets
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RULE = ("candidates = contract families of the corpus minus the excluded ones, sorted; shuffled with random.Random(seed); "
        "taken in that order, skipping a family whose operator category is already taken, until n are drawn")

README = """Hidden held-out split of the XLA / A100 part of the project
=========================================================

What this is. A few workload families that no round of the experiment may use. After the last
compiler version is frozen, the final versions are measured on them once (Experiment 3). That is the
test of whether the compiler changes carry over to workloads they were never developed on.

Who may open it. The user. An agent that runs the rounds must not read heldout_families.json or
heldout_package.json before the user releases them (references/PROTOCOL.md section 2 of the
repository). This file names no family.

How it was made. Drawn on {utc} by tools/corpus/draw_heldout.py of the repository: {n} of
{n_cand} candidate families, at random, no two from the same operator category. The seed came from the
operating system and is stored in heldout_package.json, so the draw can be checked after the
release. The user delegated the draw to the agent on 2026-11-25; the tool printed nothing that names
a family, and the agent was told not to open these files.

Files.
  heldout_families.json   the family ids. The round inputs were rebuilt without them:
                          python3 tools/corpus/make_round_inputs.py --heldout-file <this file>
  heldout_package.json    the same ids, their contract hashes, the seed for the held-out shapes,
                          and the record of the draw

When it is used. Only at the end: the generalization stage asks the user for this package.
"""


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def pick(candidates, category, n, seed):
    """n families of n different categories, in the order of a seeded shuffle of the sorted candidates."""
    order = sorted(candidates)
    random.Random(seed).shuffle(order)
    out, used = [], set()
    for f in order:
        if category[f] in used:
            continue
        out.append(f)
        used.add(category[f])
        if len(out) == n:
            return sorted(out)
    raise ValueError(f"cannot draw {n} families of different categories: the candidates have {len(set(category.values()))} categories")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Draw the hidden held-out split without showing it")
    ap.add_argument("--out-dir", required=True, help="a new or empty directory outside the repository")
    ap.add_argument("--n", type=int, required=True, help="how many families to hold out")
    ap.add_argument("--exclude", nargs="*", default=[], help="contract families that can no longer be held out")
    ap.add_argument("--exclude-reason", default="", help="why they are excluded; stored in the package")
    a = ap.parse_args(argv)
    out = os.path.abspath(a.out_dir)
    if out == REPO or out.startswith(REPO + os.sep):
        raise SystemExit("the held-out split must be kept outside the repository (references/PROTOCOL.md section 2)")
    if os.path.exists(out) and os.listdir(out):
        raise SystemExit(f"{out} is not empty: a split may have been drawn there already, and a split is drawn once")
    corpus_path = os.path.join(REPO, "inputs", "expert_corpus_a100", "corpus.json")
    with open(corpus_path) as f:
        corpus = json.load(f)
    with open(os.path.join(REPO, "inputs", "reference", "iree_sm120_pairing_table.json")) as f:
        ref = {x["family"]: x for x in json.load(f)["families"]}
    contract_fams = sorted({u["harness_contract"] for u in corpus["units"] if u["harness_contract"]})
    unknown = sorted(set(a.exclude) - set(contract_fams))
    if unknown:
        raise SystemExit(f"--exclude names families that are not contract families of the corpus: {unknown}")
    if a.n < 1:
        raise SystemExit("--n must be at least 1")
    cands = [f for f in contract_fams if f not in set(a.exclude)]
    cat = {f: ref[f]["category"] for f in cands}
    seed = secrets.randbits(63)
    try:
        held = pick(cands, cat, a.n, seed)
    except ValueError as e:
        raise SystemExit(str(e))
    utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    package = {
        "what": "hidden held-out split of the XLA/A100 part (references/PROTOCOL.md section 2); the user releases it "
                "after the final freeze, for Experiment 3 only",
        "families": held,
        "contract_sha256": {f: ref[f]["contract_sha256"] for f in held},
        "shape_seed": secrets.randbits(31),
        "draw": {"utc": utc, "tool": "tools/corpus/draw_heldout.py", "tool_sha256": sha256_file(os.path.abspath(__file__)),
                 "python": sys.version.split()[0], "rule": RULE, "n": a.n, "seed": seed,
                 "candidates": cands, "categories": cat, "excluded": sorted(a.exclude), "exclude_reason": a.exclude_reason,
                 "corpus_sha256": sha256_file(corpus_path),
                 "delegation": "the user delegated the draw to the agent on 2026-11-25: at random, the number left to the agent"},
    }
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "heldout_families.json"), "w") as f:
        json.dump(held, f)
        f.write("\n")
    with open(os.path.join(out, "heldout_package.json"), "w") as f:
        json.dump(package, f, indent=1)
        f.write("\n")
    with open(os.path.join(out, "README.txt"), "w") as f:
        f.write(README.format(utc=utc, n=a.n, n_cand=len(cands)))
    # Nothing below names a pick or the seed.
    print(json.dumps({"written_to": out, "families_drawn": a.n, "candidates": len(cands),
                      "categories_among_candidates": len(set(cat.values()))}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
