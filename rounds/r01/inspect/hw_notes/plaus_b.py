"""Plausibility of B's speed-ups: v1's decode kernels against a simple memory model, and B's kernels (X2 per-kernel
ncu CSVs, cold, both halves). Records only; run from the repo root on the cluster:
  python3 rounds/r01/inspect/hw_notes/plaus_b.py > rounds/r01/inspect/hw_notes/plaus_b.txt"""
import csv, glob, io, json, os, statistics
X2 = "rounds/r01/inspect/experiments/x2_no_dot_strength_reduction"
PEAK_B = 1.555e12


def ncu(path):
    rows = [l for l in open(path).read().splitlines() if l.startswith('"')]
    rd = csv.reader(io.StringIO("\n".join(rows)))
    hdr = next(rd)
    out = []
    for r in rd:
        d = dict(zip(hdr, r))
        if d.get("Metric Name") == "gpu__time_duration.sum":
            out.append((d["Kernel Name"], d["Grid Size"], float(d["Metric Value"].replace(",", "")) / 1e3))
    return out


def kernels(d, side):
    per, order = {}, []
    for h in ("a", "b"):
        f = "%s/t_cold_%s_%s.csv" % (d, h, side)
        if os.path.exists(f):
            for n, g, us in ncu(f):
                if n not in per:
                    order.append(n)
                per.setdefault(n, {"grid": g, "us": []})["us"].append(us)
    return [(n, per[n]["grid"], statistics.median(per[n]["us"])) for n in order]


dirs = sorted(set(glob.glob(X2 + "/v2a_*__normal") + glob.glob(X2 + "/interrupted_job3615866/v2a_*__normal")))
print("%-46s %5s %4s %8s %8s %6s | %-34s | %8s %7s | %-30s" % ("workload", "group", "D", "v1 us", "B us", "S", "v1 largest kernel: us (model us)",
                                                             "copy us", "gemm us", "B floor us (ceiling)"))
for d in dirs:
    wid = os.path.basename(d).replace("__", "/", 2)
    fam, shp, kind = wid.split("/")
    s = [int(x) for x in shp.split("x")]
    B, Hq, Hkv, Sq, Sk, D = s[:6]
    if Sq != 1:
        continue
    k1, ke = kernels(d, "v1"), kernels(d, "exp")
    if not k1 or not ke:
        continue
    t1, te = sum(x[2] for x in k1), sum(x[2] for x in ke)
    if abs(t1 / te - 1) < 0.02:
        continue
    kv = 2.0 * B * Sk * Hkv * D * 2
    group = Hq // Hkv
    big = max(k1, key=lambda x: x[2])
    # model of the strided p.V reduce: V read once per query head, 2 useful bytes per 32-byte sector
    model = (kv / 2) * group * 16 / PEAK_B * 1e6
    copy = sum(x[2] for x in ke if "gather" in x[0] or "transpose" in x[0])
    gemm = sum(x[2] for x in ke if x[0].startswith("gemm_fusion"))
    floor = ((3 if copy else 1) * kv) / PEAK_B * 1e6
    print("%-46s %5d %4d %8.1f %8.1f %6.3f | %-22s %6.1f (%6.1f) | %8.1f %7.1f | %6.1f (%5.2f)" % (
        wid, group, D, t1, te, t1 / te, big[0][:22], big[2], model, copy, gemm, floor, t1 / floor))
