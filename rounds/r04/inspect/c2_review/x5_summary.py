# Summary of experiment x5 (run on the login node from the repository root, python3 -I, reads records only).
# Per int8 workload: x5b's cold (and warm) medians per half for v3 (= v1, aliased) and the exp side (c1's snapshot with
# xla_gpu_experimental_force_split_k=1); c1's gate cold medians for the candidate (split as SplitkRewriter chose) and v3;
# kernels per call; backend of the exp side's dot; and the ratio of the two programs through v3 (each against the same
# v3 program in its own session).
import glob, json, os, re, statistics, sys

X = "rounds/r04/inspect/experiments/x5/x5b"
G = "rounds/r04/candidates/c1/runs"
TRAIN = {"v2e_gemm_s8/32x8192x4096x1x0x1x14/normal", "v2e_gemm_s8/512x512x8192x1x0x1x14/normal",
         "v2e_gemm_s8/4096x4096x4096x1x0x1x14/normal", "v2e_gemm_s8f16/2048x4096x4096x1x0x1/normal",
         "v2e_gemm_s8s32/4096x4096x4096x1x0x0/normal"}


def med_halves(path, side):
    t = json.load(open(path))
    h = t["halves"]
    return [statistics.median(h[x][side]) for x in ("a", "b")], t


def backend(run_path, side):
    r = json.load(open(run_path))
    key = r["sides"][side].get("compile_key")
    if not key:
        return "?", None
    p = f"artifacts/compile/{key[:32]}/program/optimized_hlo.txt"
    if not os.path.exists(p):
        return "no hlo", None
    t = open(p).read()
    kinds = []
    if "__cublas$lt$matmul" in t or "__cublas$gemm" in t:
        kinds.append("cublas")
    if "__triton_nested_gemm_fusion" in t:
        kinds.append("triton")
    split = bool(re.search(r"s32\[\d+,\d+,\d+\][^ ]* dot\(", t)) and "lhs_batch_dims" in t
    return "+".join(kinds) or "other", split


rows = []
for p in sorted(glob.glob(os.path.join(X, "timing", "*__cold.json"))):
    safe = os.path.basename(p)[: -len("__cold.json")]
    wid = safe.replace("__", "/")
    if not os.path.exists(os.path.join(X, safe, "run.json")):
        print("in progress:", wid)
        continue
    fam, shape = wid.split("/")[0], wid.split("/")[1]
    dims = [int(v) for v in shape.split("x")[:3]]
    m, n, k = dims
    exp_c, tx = med_halves(p, "exp")
    vr_c, _ = med_halves(p, "vr" if "vr" in tx["halves"]["a"] else "v1")
    gp = os.path.join(G, "timing", safe + "__cold.json")
    cand_c, tg = med_halves(gp, "cand")
    gvr_c, _ = med_halves(gp, "vr")
    wp = os.path.join(X, "timing", safe + "__warm.json")
    warm = None
    if os.path.exists(wp):
        ew, tw = med_halves(wp, "exp")
        vw, _ = med_halves(wp, "vr" if "vr" in tw["halves"]["a"] else "v1")
        warm = [ew[i] / vw[i] for i in range(2)]
    be, split = backend(os.path.join(X, safe, "run.json"), "exp")
    r_exp = [exp_c[i] / vr_c[i] for i in range(2)]
    r_cand = [cand_c[i] / gvr_c[i] for i in range(2)]
    rows.append(dict(wid=wid, tier="train" if wid in TRAIN else "val", macs=m * n * k, mnk=(m + n) * k,
                     v3_us=round(statistics.mean(vr_c), 2), exp_us=round(statistics.mean(exp_c), 2),
                     c1_us=round(statistics.mean(cand_c), 2), gate_v3_us=round(statistics.mean(gvr_c), 2),
                     exp_vs_v3=[round(x, 4) for x in r_exp], c1_vs_v3=[round(x, 4) for x in r_cand],
                     unsplit_vs_split=round(statistics.mean(r_exp) / statistics.mean(r_cand), 4),
                     warm_exp_vs_v3=[round(x, 4) for x in warm] if warm else None,
                     k=dict(v3=tx["k"].get("vr", tx["k"].get("v1")), exp=tx["k"]["exp"], c1=tg["k"]["cand"]),
                     exp_backend=be, exp_split=split, clock=tx.get("ncu_clock_control"), backend=tx.get("timing_backend")))
rows.sort(key=lambda r: r["macs"])
print(f"{'workload':48} {'tier':5} {'MACs':>8} {'v3us':>9} {'unsplit':>9} {'c1(gate)':>9} {'unsplit/v3 a,b':>16} "
      f"{'c1/v3 a,b':>16} {'uns/split':>9} k(v3,uns,c1) be")
for r in rows:
    print(f"{r['wid'][:48]:48} {r['tier']:5} {r['macs']/1e6:8.1f}M {r['v3_us']:9.1f} {r['exp_us']:9.1f} {r['c1_us']:9.1f} "
          f"{str(r['exp_vs_v3']):>16} {str(r['c1_vs_v3']):>16} {r['unsplit_vs_split']:9.3f} "
          f"{r['k']['v3']},{r['k']['exp']},{r['k']['c1']} {r['exp_backend']}{' SPLIT' if r['exp_split'] else ''}")
print("clock/backend:", sorted({(r['clock'], r['backend']) for r in rows}))
if len(sys.argv) > 1:
    json.dump(rows, open(sys.argv[1], "w"), indent=1)
    print("wrote", sys.argv[1])
