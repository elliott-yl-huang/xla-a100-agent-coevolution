# Does any v3 program of c1's gate workloads hold a dot on 8-bit integer data? Reads the vr side's optimized HLO of
# every run record (rounds/r04/candidates/c1/runs/*/run.json). A program "has int8 data" when an s8 or u8 array type
# appears anywhere; for those, list each computation that holds a dot and an s8/u8 array, with its dot lines.
import glob, json, os, re, sys

runs = sorted(glob.glob("rounds/r04/candidates/c1/runs/*/run.json"))
n = n_hlo = 0
with_int8 = []
dot_int8 = []
for rp in runs:
    r = json.load(open(rp))
    side = r["sides"].get("vr")
    if not side or not side.get("compile_key"):
        continue
    n += 1
    p = f"artifacts/compile/{side['compile_key'][:32]}/program/optimized_hlo.txt"
    if not os.path.exists(p):
        continue
    n_hlo += 1
    text = open(p).read()
    if not re.search(r"\b[su]8\[", text):
        continue
    with_int8.append(r["wid"])
    # split into computations: blocks that start at a line ending with "{" and end at a line "}"
    blocks = re.split(r"\n(?=\S[^\n]*\{\s*$)", text, flags=re.M)
    for b in blocks:
        if " dot(" in b and re.search(r"\b[su]8\[", b):
            dot_int8.append((r["wid"], b.splitlines()[0][:120], [l.strip()[:160] for l in b.splitlines() if " dot(" in l][:3]))
print(f"run records with a vr compile: {n}; optimized HLO found: {n_hlo}")
print(f"programs with any s8/u8 array: {len(with_int8)}")
for w in with_int8[:40]:
    print("   ", w)
print(f"computations holding a dot and an s8/u8 array: {len(dot_int8)}")
for w, head, dots in dot_int8[:20]:
    print("   ", w, "|", head)
    for d in dots:
        print("        ", d)
