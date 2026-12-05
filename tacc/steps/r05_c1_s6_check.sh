# v2 node step, round r05 S6 development check of candidate c1 (the int8 requantization kept in its producer:
# FuseConvertToS8 with round-nearest-even, GemmFusion's ShouldFuseUser with converted parameters; written 2026-12-02).
# references/TOOLS.md "S6 development check": tools/run_workload.py --side vr=<v4> --side cand=<r05-c1> --steps check into
# rounds/r05/candidates/c1/s6_dev/runs, training data only; the evaluation set stays sealed. Nothing is timed.
#   1. The gaps' families: the four training workloads of v2f_b2b2d_s8 and v2f_b2b_gemm_s8 (normal kind; the int8 families
#      have no scaled kind), --steps check,count (exact integer rule; kernels per call).
#   2. Identity: the first normal training workload of every other r05 family (19), one workload of each r04 int8 family of
#      the cumulative suite, and v2a_dec_f16/1x16x16x4x32768x32x1x0x2/normal (the one site of the S4 scan): their programs
#      should be identical to v4's (identity.json changed_vs_vr false); a change is reported and explained before the freeze.
#   3. G6 (proposals/c1_design.md section 5 and c1.json): the candidate's programs of the four workloads: convolution custom
#      calls with s8 results, and in the PTX of the GEMM pair the store instructions of every kernel (GEMM 1's must store
#      8-bit values and no f32).
# Waits for the snapshot of the S6 build for at most 3 h.
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds
module load cuda/12.8 >/dev/null 2>&1
p=$(command -v ptxas)
[ "$p" = /opt/apps/cuda/12.8/bin/ptxas ] || { echo "ptxas on PATH is '$p', not CUDA 12.8's: refusing to compile on $(hostname)"; exit 7; }
echo "guard ok: $p on $(hostname) job $NODE_JOB_ID"
PY=$ROOT/venvs/xla/bin/python
VR=$ROOT/snapshots/v4; CAND=$ROOT/snapshots/${SNAP:-r05-c1}
for n in $(seq 360); do [ -f $CAND/lib/xla_cuda_plugin.so ] && [ -f $CAND/SHA256SUMS ] && break; sleep 30; done
[ -f $CAND/lib/xla_cuda_plugin.so ] || { echo "snapshot $CAND not there after 3 h"; exit 5; }
C=rounds/r05/candidates/c1/s6_dev
OUT=$C/${RUNS:-runs}; mkdir -p $OUT/logs
summ() {  # run dir of one workload: each side's check and whether the candidate's program differs from v4's
  $PY -I -c "
import json, sys
d = sys.argv[1]
try:
    r = json.load(open(d + '/run.json')); i = json.load(open(d + '/identity.json'))
    out = ['%s: rc=%s passed=%s max_ratio=%s tuned_here=%s' % (s, c.get('compile_rc'), (c.get('check') or {}).get('passed'),
           ((c.get('check') or {}).get('check') or {}).get('max_ratio_to_bound'), (c.get('autotune') or {}).get('autotune_tuned_here'))
           for s, c in r['sides'].items()]
    k = {s: (c.get('count') or {}).get('kernels_per_call') for s, c in r['sides'].items() if c.get('count')}
    print(' | '.join(out) + ' | changed_vs_vr=%s' % i.get('changed_vs_vr') + (' | kernels %s' % k if k else ''))
except Exception as ex:
    print('no record: ' + repr(ex)[:150])
" $1
}
GAP=(v2f_b2b2d_s8/32x56x56x64x64x128x12x9/normal v2f_b2b2d_s8/32x56x56x64x64x256x12x9/normal
     v2f_b2b_gemm_s8/81920x576x64x128x12x9/normal v2f_b2b_gemm_s8/81920x576x64x256x12x9/normal)
mapfile -t OTHER < <($PY -I - <<'PYEOF'
import json, sys
sys.path.insert(0, "tools")
import ledger
m = json.load(open("rounds/r05/manifest.json"))
seen = set()
for e in m["train"]:
    if e["kind"] != "normal" or e["family"] in seen or e["family"] in ("v2f_b2b2d_s8", "v2f_b2b_gemm_s8"):
        continue
    seen.add(e["family"]); print(ledger.workload_id(e["family"], e["shape"], e["kind"]))
PYEOF
)
[ ${#OTHER[@]} -eq 19 ] || { echo "expected 19 other families, got ${#OTHER[@]}"; exit 2; }
CUM=(v2a_dec_f16/1x16x16x4x32768x32x1x0x2/normal)
mapfile -t -O 1 CUM < <($PY -I - <<'PYEOF'
import json, sys
sys.path.insert(0, "tools")
import ledger
c = json.load(open("suite/cumulative.json"))
seen = set()
for w in c["workloads"]:
    f = w["family"]
    if f in ("v2e_gemm_s8s32", "v2e_gemm_s8f16", "v2e_gemm_s8") and f not in seen and w["kind"] == "normal":
        seen.add(f); print(ledger.workload_id(f, w["shape"], w["kind"]))
PYEOF
)
[ ${#CUM[@]} -eq 4 ] || { echo "expected 4 cumulative workloads, got ${#CUM[@]}: ${CUM[*]}"; exit 2; }
$PY -I - "${GAP[@]}" <<'PYEOF' || exit 2
import json, sys
sys.path.insert(0, "tools")
import ledger
m = json.load(open("rounds/r05/manifest.json"))
train = {ledger.workload_id(e["family"], e["shape"], e["kind"]) for e in m["train"]}
bad = [w for w in sys.argv[1:] if w not in train]
if bad:
    raise SystemExit("not r05 training workloads: %s" % bad)
PYEOF
echo "## 1. the gaps' families (check, count)"
for w in "${GAP[@]}"; do
  safe=$(echo $w | sed 's|/|__|g'); t0=$(date +%s)
  $PY tools/run_workload.py $w --side vr=$VR --side cand=$CAND --steps check,count --out $OUT >> $OUT/logs/$safe.log 2>&1 < /dev/null
  echo "rc=$?" >> $OUT/logs/$safe.log
  echo "--- $w (wall_s=$(( $(date +%s) - t0 ))): $(summ $OUT/$safe)"
done
echo "## 2. identity: one workload of every other r05 family, the r04 int8 families, the scan site (check)"
for w in "${OTHER[@]}" "${CUM[@]}"; do
  safe=$(echo $w | sed 's|/|__|g'); t0=$(date +%s)
  $PY tools/run_workload.py $w --side vr=$VR --side cand=$CAND --steps check --out $OUT >> $OUT/logs/$safe.log 2>&1 < /dev/null
  echo "rc=$?" >> $OUT/logs/$safe.log
  echo "--- $w (wall_s=$(( $(date +%s) - t0 ))): $(summ $OUT/$safe)"
done
echo "## 3. G6: the candidate's programs of the four workloads"
for w in "${GAP[@]}"; do
  safe=$(echo $w | sed 's|/|__|g')
  $PY -I - $OUT/$safe $ROOT/repo/artifacts/compile <<'PYEOF'
import glob, json, os, re, sys
d, art = sys.argv[1], sys.argv[2]
r = json.load(open(d + "/run.json"))
k = r["sides"]["cand"]["compile_key"][:32]
prog = os.path.join(art, k, "program")
hlo = open(os.path.join(prog, "optimized_hlo.txt")).read()
convs = re.findall(r"= \((\w+)\[[^\]]*\][^,]*, u8\[\d*\]\{0\}\) custom-call\([^)]*\)[^\n]*custom_call_target=\"(__cudnn\$\w+)\"", hlo)
print("  %s: cand %s; cudnn convolutions (result type, target): %s" % (os.path.basename(d), k[:12], convs or "none"))
for ptx in sorted(glob.glob(os.path.join(prog, "dump", "*.ptx"))):
    text = open(ptx).read()
    for entry in re.split(r"\n\.visible \.entry ", text)[1:]:
        name = entry.split("(")[0]
        st = {}
        for t in re.findall(r"\bst\.global((?:\.\w+)+)", entry):
            st[t] = st.get(t, 0) + 1
        print("    %s %s: global stores %s" % (os.path.basename(ptx), name[:60], st))
PYEOF
done
echo "## done"
