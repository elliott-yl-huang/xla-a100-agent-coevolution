"""Achieved rates of v1, the strategies and the experts on r01's changed training workloads (local records only).
Times: pairing session (v1, own expert, fastest expert); strategy time = v1 pairing time / the strategy's speed-up
(gate for A, X2 for B), so cross-session (v1's program agrees within 0.07% between sessions).
Peaks at the 765 MHz base clock (ncu --clock-control base): dense f16/bf16 tensor MMA 2048 FLOP/clk/SM x 108 SMs;
DRAM 1.555 TB/s (the device's stated peak)."""
import json, sys
R = sys.argv[1]
er = json.load(open(R + "/candidates/c1/expert_report.json"))
sn = json.load(open(R + "/strategy_numbers_provisional.json"))
PEAK_F = 2048 * 108 * 765e6
PEAK_B = 1.555e12
units = {u["wid"]: u for u in er["units"]}
work = {w["wid"]: w for w in er["workloads"]}
rows = {r["wid"]: r for r in sn["workloads"]}


def parse(wid):
    fam, shp, kind = wid.split("/")
    return fam, [int(x) for x in shp.split("x")], kind


def prefill_flop(fam, s):
    if fam.startswith("v2a_prefill"):
        B, Hq, Hkv, S, D, causal = s[:6]
        Sq = Sk = S
    else:  # paged prefill / decode layout [B,Hq,Hkv,Sq,Sk,D,causal,...]
        B, Hq, Hkv, Sq, Sk, D, causal = s[:7]
    pairs = Sq * Sk - (Sq * (Sq - 1) // 2 if causal else 0)
    return 4.0 * B * Hq * D * pairs


def decode_bytes(fam, s):
    B, Hq, Hkv, Sq, Sk, D = s[:6]
    return 2.0 * B * Sk * Hkv * D * 2 + 2.0 * B * Hq * Sq * D * 2  # K and V rows used, q and out


def line(label, t_us, amount, kind):
    if not t_us:
        return "%s -" % label
    rate = amount / (t_us * 1e-6)
    if kind == "F":
        return "%s %8.1f us %6.1f TFLOP/s %3.0f%%" % (label, t_us, rate / 1e12, 100 * rate / PEAK_F)
    return "%s %8.1f us %6.0f GB/s %3.0f%%" % (label, t_us, rate / 1e9, 100 * rate / PEAK_B)


print("peaks at base clock: %.1f TFLOP/s, %.0f GB/s, ridge %.0f FLOP/byte" % (PEAK_F / 1e12, PEAK_B / 1e9, PEAK_F / PEAK_B))
for lab, sel in (("A", lambda r: r["A"] != 1.0), ("B", lambda r: r["B"] != 1.0)):
    print("\n== strategy %s" % lab)
    for wid, r in sorted(rows.items(), key=lambda kv: -kv[1][lab]):
        if not sel(r):
            continue
        fam, s, kind = parse(wid)
        w, u = work[wid], units.get(wid, {})
        tx, tb = w["pairing"]["t_xla_us"], w["pairing"]["t_best_us"]
        tu = u.get("t_unit_us")
        ts = tx / r[lab]
        if lab == "A":
            amt, k = prefill_flop(fam, s), "F"
        else:
            amt, k = decode_bytes(fam, s), "B"
        inten = (prefill_flop(fam, s) / decode_bytes(fam, s)) if lab == "B" else None
        print("%-6s %-45s S %.3f" % (u.get("unit", "?"), wid, r[lab]) + ("  (FLOP/byte %.1f)" % inten if inten else ""))
        print("   " + line("v1      ", tx, amt, k))
        print("   " + line("strategy", ts, amt, k))
        print("   " + line("own exp ", tu, amt, k) + "  (%s)" % u.get("unit_side"))
        print("   " + line("fastest ", tb, amt, k) + "  (%s)" % w["pairing"].get("best_side"))
