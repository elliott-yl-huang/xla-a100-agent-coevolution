#!/usr/bin/env python3
"""Facts about chosen kernels in the PTX a side generated, read from the compile records of a runs
directory (no compile, no GPU): launch dimensions, counts of global loads and stores, barriers and
exponentials, and the order in which shared memory is written, read and synchronised.

    python tacc/ptx_facts.py <runs dir> <side> [kernel name regex, default ^fusion]

Used for the hardware-safety reading of a candidate's kernels (gate G6 of a design review). The order
is the order of the instructions in the PTX text, not a control-flow analysis: "a read directly after
a write with no barrier between" is a reason to read the kernel by hand, and its absence is evidence,
not proof. Repeated runs with bit-identical outputs (tacc/repeat_runs.py) are the complementary test."""
import glob
import json
import os
import re
import sys

PATS = {"ld.global": r"ld\.global", "ld.global.v4": r"ld\.global\.nc\.v4\.b32", "st.global": r"st\.global",
        "st.global.v4": r"st\.global\.v4\.b32", "bar.sync": r"bar\.sync", "shfl.sync": r"shfl\.sync",
        "ex2": r"ex2\.approx", "st.shared": r"st\.shared", "ld.shared": r"ld\.shared", "ldmatrix": r"ldmatrix",
        "mma.sync": r"mma\.sync"}


def main(argv):
    if len(argv) < 2:
        raise SystemExit(__doc__)
    runs, side = argv[0], argv[1]
    pat = re.compile(argv[2] if len(argv) > 2 else "^fusion")
    for rp in sorted(glob.glob(os.path.join(runs, "*", "run.json"))):
        with open(rp) as f:
            r = json.load(f)
        if side not in r["sides"]:
            continue
        dump = os.path.join("artifacts", "compile", r["sides"][side]["compile_key"][:32], "program", "dump")
        for p in sorted(glob.glob(os.path.join(dump, "*.ptx"))):
            with open(p, errors="replace") as f:
                text = f.read()
            ents = re.split(r"(?m)^(?=(?:\.visible\s+)?\.entry\s)", text)
            launch = re.search(r"block_counts \{ coordinates \{ x: (\d+)[^}]*\} \} thread_counts_per_block \{ coordinates \{ x: (\d+)", ents[0])
            for e in ents[1:]:
                name = re.match(r"(?:\.visible\s+)?\.entry\s+([\w$.]+)", e).group(1)
                if not pat.search(name):
                    continue
                seq = []
                for m in re.finditer(r"\b(st\.shared|ld\.shared|ldmatrix|bar\.sync)", e):
                    k = {"st.shared": "W", "ld.shared": "R", "ldmatrix": "R", "bar.sync": "|"}[m.group(1)]
                    if seq and seq[-1][0] == k:
                        seq[-1][1] += 1
                    else:
                        seq.append([k, 1])
                print(json.dumps({
                    "wid": r["wid"], "side": side, "kernel": name, "ptx_lines": len(e.splitlines()),
                    "grid": int(launch.group(1)) if launch else None, "block": int(launch.group(2)) if launch else None,
                    "counts": {k: len(re.findall(v, e)) for k, v in PATS.items()},
                    "shared_memory_order": " ".join(k + (str(n) if n > 1 else "") for k, n in seq),
                    "read_directly_after_write_without_barrier": any(a[0] == "W" and b[0] == "R" for a, b in zip(seq, seq[1:]))}))


if __name__ == "__main__":
    main(sys.argv[1:])
