"""Plausibility of c1's speed-ups (strategy A): what v1 wastes on the S x S intermediates vs what c1 still computes.
Gate timing records (same ABBA session for v1 and c1), training and evaluation tiers. Records only.
  python3 rounds/r01/inspect/hw_notes/plaus_a.py rounds/r01 > rounds/r01/inspect/hw_notes/plaus_a.txt"""
import json, glob, os, statistics, sys
R = sys.argv[1]
C = R + "/candidates/c1"
PEAK_F, PEAK_B = 2048 * 108 * 765e6, 1.555e12
tiers = {k: v["tier"] for k, v in json.load(open(C + "/workloads.json")).items()}
er = {w["wid"]: w for w in json.load(open(C + "/expert_report.json"))["workloads"]}


def med(h, s):
    return statistics.median(h["a"][s] + h["b"][s])


rows = []
for p in sorted(glob.glob(C + "/timing/*__cold.json")):
    t = json.load(open(p))
    wid = t["workload"]
    fam, shp, kind = wid.split("/")
    s = [int(x) for x in shp.split("x")]
    if fam.startswith("v2a_prefill"):
        B, Hq, Hkv, S, D, causal = s[:6]; Sq = Sk = S
    else:
        B, Hq, Hkv, Sq, Sk, D, causal = s[:7]
    v1, c1 = med(t["halves"], "v1"), med(t["halves"], "cand")
    pairs = Sq * Sk - (Sq * (Sq - 1) // 2 if causal else 0)
    flop = 4.0 * B * Hq * D * pairs
    ss_bytes = 4.0 * B * Hq * Sq * Sk * 2          # scores written + read, probabilities written + read (16-bit)
    floor_us = ss_bytes / PEAK_B * 1e6
    peak_us = flop / PEAK_F * 1e6
    ex = er.get(wid, {}).get("pairing", {})
    rows.append(dict(wid=wid, tier=tiers.get(wid, "?"), D=D, causal=causal, v1=v1, c1=c1, S=v1 / c1,
                     ss_gb=ss_bytes / 1e9, floor_share=floor_us / v1, peak_us=peak_us, ceiling=v1 / peak_us,
                     c1_eff=peak_us / c1, best=(v1 / ex["t_best_us"]) if ex.get("t_best_us") else None))
print("%-52s %-5s %4s %3s %8s %8s %6s %6s %6s %7s %6s %6s" % ("workload", "tier", "D", "cau", "v1 us", "c1 us", "S", "SxS GB",
                                                              "floor%", "ceiling", "c1eff", "best"))
for r in sorted(rows, key=lambda r: (r["tier"] != "train", -r["S"])):
    print("%-52s %-5s %4d %3d %8.1f %8.1f %6.3f %6.2f %5.0f%% %7.2f %5.0f%% %6s" % (
        r["wid"], r["tier"], r["D"], r["causal"], r["v1"], r["c1"], r["S"], r["ss_gb"], 100 * r["floor_share"],
        r["ceiling"], 100 * r["c1_eff"], "%.2f" % r["best"] if r["best"] else "-"))
for tier in ("train", "eval"):
    e = [r["c1_eff"] for r in rows if r["tier"] == tier]
    if e:
        print("%s: c1 at %.0f%%-%.0f%% of the tensor peak (median %.0f%%), n %d" % (tier, 100 * min(e), 100 * max(e), 100 * statistics.median(e), len(e)))
