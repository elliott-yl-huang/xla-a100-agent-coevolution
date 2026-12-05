# v2 node step, round r04 S6 development check of candidate c1 (IntegerDotConvertFolding: widened s8 operands folded into
# s32 dots on CUDA >= 8.0, commit 1e68605; written 2026-11-30). references/TOOLS.md "S6 development check":
# tools/run_workload.py --side vr=<v3> --side cand=<r04-c1> --steps check on every training workload of the gap's families
# (v2e_gemm_s8s32, v2e_gemm_s8f16, v2e_gemm_s8; normal kind, the int families have no scaled kind), into
# rounds/r04/candidates/c1/s6_dev/runs. Correctness only, training data only; the evaluation set stays sealed. Also the
# rule's counterexamples, whose programs must be identical to v3's (identity.json changed_vs_vr false): an f16, f16->f32,
# bf16, f32 and f64 GEMM, a grouped f16 GEMM and the bias+GELU family. Then the design's G6 plan: a static read of the
# changed int8 programs' PTX (instruction counts; reviewed by hand). Waits for the snapshot of the S6 build (job 3625460)
# for at most 3 h.
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds
module load cuda/12.8 >/dev/null 2>&1
p=$(command -v ptxas)
[ "$p" = /opt/apps/cuda/12.8/bin/ptxas ] || { echo "ptxas on PATH is '$p', not CUDA 12.8's: refusing to compile on $(hostname)"; exit 7; }
PY=$ROOT/venvs/xla/bin/python
VR=$ROOT/snapshots/v3; CAND=$ROOT/snapshots/${SNAP:-r04-c1}
for n in $(seq 360); do [ -f $CAND/lib/xla_cuda_plugin.so ] && [ -f $CAND/SHA256SUMS ] && break; sleep 30; done
[ -f $CAND/lib/xla_cuda_plugin.so ] || { echo "snapshot $CAND not there after 3 h"; exit 5; }
OUT=rounds/r04/candidates/c1/s6_dev/${RUNS:-runs}; mkdir -p $OUT/logs
summ() {  # run dir of one workload: each side's check and whether the candidate's program differs from v3's
  $PY -I -c "
import json, sys
d = sys.argv[1]
try:
    r = json.load(open(d + '/run.json')); i = json.load(open(d + '/identity.json'))
    out = ['%s: rc=%s passed=%s max_ratio=%s tuned_here=%s' % (s, c.get('compile_rc'), (c.get('check') or {}).get('passed'),
           ((c.get('check') or {}).get('check') or {}).get('max_ratio_to_bound'), (c.get('autotune') or {}).get('autotune_tuned_here'))
           for s, c in r['sides'].items()]
    print(' | '.join(out) + ' | changed_vs_vr=%s' % i.get('changed_vs_vr'))
except Exception as ex:
    print('no record: ' + repr(ex)[:150])
" $1
}
W=(v2e_gemm_s8s32/4096x4096x4096x1x0x0/normal v2e_gemm_s8f16/2048x4096x4096x1x0x1/normal
   v2e_gemm_s8/32x8192x4096x1x0x1x14/normal v2e_gemm_s8/512x512x8192x1x0x1x14/normal
   v2e_gemm_s8/4096x4096x4096x1x0x1x14/normal
   v2e_gemm_f16/64x4096x4096x1x0x1/normal v2e_gemm_f16f32/1024x1024x4096x1x0x1/normal
   v2e_gemm_bf16/1024x2048x8192x1x1x1/normal v2e_gemm_f32/1024x1024x1024x0x0x0/normal
   v2e_gemm_f64/1024x1024x1024x0x1x1/normal v2e_grouped_f16/8x1024x4096x4096x1x0x1/normal
   v2e_gemm_bias_gelu_f16/4096x4096x1024x1x1x1/normal)
$PY -I - "${W[@]}" <<'PYEOF' || exit 2
import json, sys
sys.path.insert(0, "tools")
import ledger
m = json.load(open("rounds/r04/manifest.json"))
train = {ledger.workload_id(e["family"], e["shape"], e["kind"]) for e in m["train"]}
bad = [w for w in sys.argv[1:] if w not in train]
if bad:
    raise SystemExit("not r04 training workloads: %s" % bad)
PYEOF
for w in "${W[@]}"; do
  safe=$(echo $w | sed 's|/|__|g'); t0=$(date +%s)
  $PY tools/run_workload.py $w --side vr=$VR --side cand=$CAND --steps check --out $OUT >> $OUT/logs/$safe.log 2>&1 < /dev/null
  echo "rc=$?" >> $OUT/logs/$safe.log
  echo "--- $w (wall_s=$(( $(date +%s) - t0 ))): $(summ $OUT/$safe)"
done
echo "## G6: PTX of the candidate's int8 programs (instruction counts)"
for w in v2e_gemm_s8s32/4096x4096x4096x1x0x0/normal v2e_gemm_s8/32x8192x4096x1x0x1x14/normal; do
  safe=$(echo $w | sed 's|/|__|g')
  k=$($PY -I -c "import json; print(json.load(open('$OUT/$safe/run.json'))['sides']['cand']['compile_key'][:32])")
  D=artifacts/compile/$k/program/dump
  for f in $D/*.ptx; do
    echo "== $w $(basename $f): $(grep -c -E '^\.(visible|weak) \.entry' $f) entries"
    grep -o -E "mma\.sync\.aligned\.[a-z0-9.]+|ldmatrix\.[a-z0-9.]+|cp\.async\.[a-z0-9.]+|bar\.sync|st\.global\.[a-z0-9.]+|atom\.[a-z0-9.]+|red\.[a-z0-9.]+|cvt\.rn\.f16\.s32|cvt\.[a-z0-9.]+" $f | sort | uniq -c | sort -rn | head -14
  done
done
echo "## done"
