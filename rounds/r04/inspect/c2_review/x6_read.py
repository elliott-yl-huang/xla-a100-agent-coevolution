# Read experiment x6's four runs: the exp side's compile, check record, chosen backend and contraction tile.
import glob, json, os, re

X = "rounds/r04/inspect/experiments/x6"
for name in ("x6a", "x6b", "x6c", "x6d"):
    rp = glob.glob(os.path.join(X, name, "*", "run.json"))
    if not rp:
        print(name, "no run.json"); continue
    r = json.load(open(rp[0]))
    e = r["sides"]["exp"]
    print(f"== {name}: compile_rc={e.get('compile_rc')} flags={e.get('extra_flags')} input={os.path.basename(e.get('input') or '')}")
    chk = e.get("check") or {}
    print("   check:", json.dumps(chk)[:900])
    key = e.get("compile_key")
    p = f"artifacts/compile/{key[:32]}/program/optimized_hlo.txt" if key else None
    if p and os.path.exists(p):
        t = open(p).read()
        kinds = sorted(set(re.findall(r'"kind":"(__[a-z_]+)"', t)))
        tiles = re.findall(r'dot\([^\n]*backend_config=\{"sizes":\["(\d+)"\]\}', t)
        cub = "cublas" in t
        print(f"   program: fusion kinds {kinds}, dot contraction tiles {tiles}, cublas={cub}")
        bl = re.findall(r'"output_tiles":\[\{"sizes":\[([^\]]*)\]\}\][^\n]{0,200}?"num_warps":"?(\d+)', t)
        print(f"   output tiles / warps: {bl[:2]}")
