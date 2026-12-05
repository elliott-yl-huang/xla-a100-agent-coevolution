import json, statistics as st
rows = json.load(open("rounds/r04/inspect/experiments/x5/summary.json"))
m = st.mean
print("| Tier | Workload | Multiply-adds | v3 (µs) | c1, split as chosen (µs, ÷ v3) | c1 unsplit (µs, ÷ v3) | Unsplit ÷ split | Kernels v3 / c1 / unsplit | Unsplit backend |")
print("|---|---|---|---|---|---|---|---|---|")
for r in rows:
    fam, shape = r["wid"].split("/")[:2]
    mul = r["macs"]
    ms = f"{mul/1e6:.1f} M" if mul < 1e9 else f"{mul/1e9:.2f} G"
    fam = fam.replace("v2e_gemm_", "")
    print(f"| {r['tier']} | {fam} {shape} | {ms} | {r['v3_us']:.1f} | {r['c1_us']:.1f} ({m(r['c1_vs_v3']):.3f}) | "
          f"{r['exp_us']:.1f} ({m(r['exp_vs_v3']):.3f}) | {r['unsplit_vs_split']:.3f} | "
          f"{r['k']['v3']} / {r['k']['c1']} / {r['k']['exp']} | {r['exp_backend']} |")
