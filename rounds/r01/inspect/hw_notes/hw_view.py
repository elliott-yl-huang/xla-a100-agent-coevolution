"""Per-kernel ncu medians and static PTX instruction counts for a few r01 workloads (records only; login node).
Run from the repo root: python3 rounds/r01/inspect/hw_notes/hw_view.py > rounds/r01/inspect/hw_notes/hw_view.txt"""
import csv, glob, io, json, os, re, statistics

X2 = "rounds/r01/inspect/experiments/x2_no_dot_strength_reduction"
GATE = "rounds/r01/candidates/c1/runs"
CSV_TAG = {"v1": ["v1", "v1+vr"]}  # the gate timed v1 and v_r (= v1) as one side
CASES = [  # (label, run dir, sides)
    ("K0303 dec f16 2x32x8x1x16384x96", X2 + "/v2a_dec_f16__2x32x8x1x16384x96x0x0x4__normal", ("v1", "exp")),
    ("K0628 dec f16 16x32x32x1x4096x64", X2 + "/v2a_dec_f16__16x32x32x1x4096x64x0x0x32__normal", ("v1", "exp")),
    ("K0621 dec f16 1x16x16x1x16384x128", X2 + "/v2a_dec_f16__1x16x16x1x16384x128x0x0x2__normal", ("v1", "exp")),
    ("K0310 paged f16 2x32x8x1x16384x96", X2 + "/v2a_paged_f16__2x32x8x1x16384x96x0x0x64__normal", ("v1", "exp")),
    ("K0328 prefill f16 4x32x32x2048x64 causal", GATE + "/v2a_prefill_f16__4x32x32x2048x64x1x0__normal", ("v1", "cand")),
    ("K0308 prefill f16 4x32x8x2048x96", GATE + "/v2a_prefill_f16__4x32x8x2048x96x0x0__normal", ("v1", "cand")),
]
PAT = {
    "mma": r"\bmma\.sync", "ldmatrix": r"\bldmatrix", "cp.async": r"\bcp\.async\.c[ag]\b",
    "ldg.v4": r"\bld\.global(?:\.\w+)*?\.v4", "ldg.v2": r"\bld\.global(?:\.\w+)*?\.v2", "ldg.all": r"\bld\.global",
    "stg": r"\bst\.global", "lds": r"\bld\.shared", "sts": r"\bst\.shared", "shfl": r"\bshfl\.sync",
    "bar": r"\bbar\.sync", "atom/red": r"\b(?:atom|red)\.", "ex2": r"\bex2\.approx", "fma.f32": r"\bfma\.rn\.f32",
    "fma.f16x2": r"\bfma\.rn\.(?:f16x2|bf16x2)",
}


def ncu(path):
    rows = [l for l in open(path).read().splitlines() if l.startswith('"')]
    rd = csv.reader(io.StringIO("\n".join(rows)))
    hdr = next(rd)
    out = []
    for r in rd:
        d = dict(zip(hdr, r))
        if d.get("Metric Name") == "gpu__time_duration.sum":
            out.append((d["Kernel Name"], d["Grid Size"], d["Block Size"], float(d["Metric Value"].replace(",", "")) / 1e3))
    return out


def ptx_entries(prog):
    res = {}
    for p in sorted(glob.glob(prog + "/dump/*.ptx")):
        txt = open(p).read()
        parts = re.split(r"\.entry\s+", txt)[1:]
        for part in parts:
            name = re.match(r"(\w+)", part).group(1)
            c = {k: len(re.findall(v, part)) for k, v in PAT.items()}
            shapes = sorted(set(re.findall(r"mma\.sync\.aligned\.(m\d+n\d+k\d+\.\w+\.\w+\.\w+\.\w+\.\w+)", part)))
            nt = re.search(r"\.(?:reqntid|maxntid)\s+([\d, ]+)", part)
            res[name] = {"counts": {k: v for k, v in c.items() if v}, "mma_shapes": shapes,
                         "ntid": nt.group(1).strip() if nt else None, "file": os.path.basename(p)}
    return res


for label, d, sides in CASES:
    print("\n=====", label, d)
    if not os.path.isdir(d):
        print("  no dir"); continue
    run = json.load(open(d + "/run.json"))
    for s in sides:
        sd = run["sides"].get(s) or {}
        key = (sd.get("compile_key") or "")[:32]
        prog = "artifacts/compile/%s/program" % key
        calls = []
        for h in ("a", "b"):
            for tag in CSV_TAG.get(s, [s]):
                f = "%s/t_cold_%s_%s.csv" % (d, h, tag)
                if os.path.exists(f):
                    calls += ncu(f)
        per = {}
        order = []
        for name, grid, block, us in calls:
            if name not in per:
                order.append(name)
            per.setdefault(name, {"grid": grid, "block": block, "us": []})["us"].append(us)
        print("  -- side %s (program %s): %d kernel launches recorded" % (s, key, len(calls)))
        tot = 0.0
        for n in order:
            m = statistics.median(per[n]["us"])
            tot += m
            print("     %-28s grid %-16s block %-12s median %9.1f us  (n %d)" % (n, per[n]["grid"], per[n]["block"], m, len(per[n]["us"])))
        print("     sum of medians %.1f us" % tot)
        ent = ptx_entries(prog) if key else {}
        for n, e in ent.items():
            print("     PTX %-24s ntid %-10s %s %s" % (n, e["ntid"], json.dumps(e["counts"]), e["mma_shapes"]))
