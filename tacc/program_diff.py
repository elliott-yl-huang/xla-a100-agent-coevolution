#!/usr/bin/env python3
"""What differs between the programs two sides compiled for the same workloads, read from the compile
records of a runs directory (no compile, no GPU; light enough for a login node).

    python tacc/program_diff.py <runs dir> <side a> <side b> [--slices REGEX]

One JSON line per workload:
  kernels          number of PTX kernels of each side (library calls such as cuBLAS have no PTX)
  same_content     kernels whose PTX entry is the same on both sides once the kernel's own name is
                   replaced by a placeholder ("a=b" when the name differs)
  only_<side>      kernels with no counterpart of the same content, with their length in PTX lines
  buffer_bytes     "Total bytes" of XLA's memory-usage report of each side (all buffers the program
                   needs: parameters, outputs, temporaries), their ratio b / a and difference in MiB
  slices           with --slices: for every kernel whose name matches REGEX, its arguments as
                   (type and shape, allocation, offset, size, written) from the GpuKernelSpec comment at
                   the top of the dumped PTX, and whether all its argument slices are pairwise disjoint

Why this exists next to identity.json: run_workload.py hashes the PTX module header into every kernel
(MERGE_GATE section 5). The header holds the kernel's buffer slices, so a kernel whose code is unchanged
is listed as changed whenever buffer assignment moved its arguments. This script separates the two."""
import glob
import hashlib
import json
import os
import re
import sys


def program_dir(key):
    return os.path.join("artifacts", "compile", key[:32], "program")


def kernels(dump):
    """{kernel name: (content hash with the name replaced, PTX lines, GpuKernelSpec text or None)}"""
    out = {}
    for p in sorted(glob.glob(os.path.join(dump, "*.ptx"))):
        with open(p, errors="replace") as f:
            text = f.read()
        ents = re.split(r"(?m)^(?=(?:\.visible\s+)?\.entry\s)", text)
        spec = re.search(r'// GpuKernelSpec: name: "([^"]+)" (.*)', ents[0])
        for e in ents[1:]:
            name = re.match(r"(?:\.visible\s+)?\.entry\s+([\w$.]+)", e).group(1)
            body = e.replace(name, "K")
            out[name] = (hashlib.sha256(body.encode()).hexdigest()[:16], len(e.splitlines()),
                         spec.group(2) if spec and spec.group(1) == name else None)
    return out


def buffer_bytes(dump):
    total = 0
    for p in glob.glob(os.path.join(dump, "*memory-usage-report.txt")):
        with open(p, errors="replace") as f:
            total += sum(int(x) for x in re.findall(r"Total bytes: (\d+)", f.read()))
    return total or None


def arguments(spec):
    args = []
    for a in re.split(r"(?=args \{ shape \{)", spec)[1:]:
        et = re.search(r"element_type: (\w+)", a).group(1)
        dims = re.findall(r"dimensions: (\d+)", a.split("layout")[0])
        sl = re.search(r"slice \{([^}]*)\}", a).group(1)
        num = {k: (int(m.group(1)) if m else 0) for k in ("offset", "size", "buffer_allocation_index")
               for m in [re.search(k + r": (\d+)", sl)]}
        args.append({"value": f"{et.lower()}[{','.join(dims)}]", "allocation": num["buffer_allocation_index"],
                     "offset": num["offset"], "size": num["size"], "written": "written: true" in a})
    return args


def disjoint(args):
    for i, x in enumerate(args):
        for y in args[i + 1:]:
            if x["allocation"] == y["allocation"] and x["offset"] < y["offset"] + y["size"] and y["offset"] < x["offset"] + x["size"]:
                return False
    return True


def main(argv):
    pat = None
    if "--slices" in argv:
        i = argv.index("--slices")
        pat = re.compile(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    if len(argv) != 3:
        raise SystemExit(__doc__)
    runs, a, b = argv
    for rp in sorted(glob.glob(os.path.join(runs, "*", "run.json"))):
        with open(rp) as f:
            r = json.load(f)
        if a not in r["sides"] or b not in r["sides"]:
            continue
        dumps = {s: os.path.join(program_dir(r["sides"][s]["compile_key"]), "dump") for s in (a, b)}
        ks = {s: kernels(dumps[s]) for s in (a, b)}
        by_hash = {s: {v[0]: n for n, v in ks[s].items()} for s in (a, b)}
        common = set(by_hash[a]) & set(by_hash[b])
        row = {"wid": r["wid"], "kernels": {s: len(ks[s]) for s in (a, b)},
               "same_content": sorted(by_hash[a][h] if by_hash[a][h] == by_hash[b][h] else f"{by_hash[a][h]}={by_hash[b][h]}" for h in common)}
        for s in (a, b):
            row["only_" + s] = sorted([n, v[1]] for n, v in ks[s].items() if v[0] not in common)
        bb = {s: buffer_bytes(dumps[s]) for s in (a, b)}
        row["buffer_bytes"] = bb
        if bb[a] and bb[b]:
            row["buffer_bytes_ratio"] = round(bb[b] / bb[a], 4)
            row["buffer_bytes_delta_mib"] = round((bb[b] - bb[a]) / 2 ** 20, 2)
        if pat is not None:
            row["slices"] = {}
            for s in (a, b):
                for n, v in sorted(ks[s].items()):
                    if pat.search(n) and v[2]:
                        args = arguments(v[2])
                        row["slices"][f"{s}:{n}"] = {"arguments": args, "pairwise_disjoint": disjoint(args)}
        print(json.dumps(row))


if __name__ == "__main__":
    main(sys.argv[1:])
