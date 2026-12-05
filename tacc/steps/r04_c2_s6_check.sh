# v2 node step, round r04 S6 development check of candidate c2 (c1's int8 fold with a size bound of 2^24 multiply-adds,
# and a guard that widens 8-bit integer Triton K tiles below 32 to 32 in ConvertTritonGemmConfig; written 2026-11-30).
# references/TOOLS.md "S6 development check": tools/run_workload.py --side vr=<v3> --side cand=<r04-c2> --steps check
# on every training workload of the gap's families (v2e_gemm_s8s32, v2e_gemm_s8f16, v2e_gemm_s8; normal kind, the int
# families have no scaled kind) and c1's counterexamples, whose programs must be identical to v3's (an f16, f16->f32,
# bf16, f32 and f64 GEMM, a grouped f16 GEMM, the bias+GELU family), into rounds/r04/candidates/c2/s6_dev/runs.
# Also the three int8 shapes of c1's opened evaluation set (validation data since; PROTOCOL section 2) below the bound,
# whose programs must be identical to v3's. Correctness and identity only; nothing is timed; the next evaluation set
# stays sealed.
# Then the design's G6 plan (proposals/c2_design.md section 7): experiment x6's two failing runs repeated on the c2
# snapshot (forced block_k 16 at autotune level 1 without cuBLAS fallback: the direct s8 dot module and the widened 4096^3
# training workload; both must pass the exact integer rule), and the PTX of the widened workload's forced program.
# Waits for the snapshot of the S6 build for at most 3 h.
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds
module load cuda/12.8 >/dev/null 2>&1
p=$(command -v ptxas)
[ "$p" = /opt/apps/cuda/12.8/bin/ptxas ] || { echo "ptxas on PATH is '$p', not CUDA 12.8's: refusing to compile on $(hostname)"; exit 7; }
echo "guard ok: $p on $(hostname) job $NODE_JOB_ID"
PY=$ROOT/venvs/xla/bin/python
V1=$ROOT/snapshots/v1; VR=$ROOT/snapshots/v3; CAND=$ROOT/snapshots/${SNAP:-r04-c2}
for n in $(seq 360); do [ -f $CAND/lib/xla_cuda_plugin.so ] && [ -f $CAND/SHA256SUMS ] && break; sleep 30; done
[ -f $CAND/lib/xla_cuda_plugin.so ] || { echo "snapshot $CAND not there after 3 h"; exit 5; }
C=rounds/r04/candidates/c2/s6_dev
OUT=$C/${RUNS:-runs}; mkdir -p $OUT/logs
summ() {  # run dir of one workload: each side's check and whether the candidate's program differs from v3's
  $PY -I -c "
import json, sys
d = sys.argv[1]
try:
    r = json.load(open(d + '/run.json')); i = json.load(open(d + '/identity.json'))
    out = ['%s: rc=%s passed=%s max_ratio=%s tuned_here=%s' % (s, c.get('compile_rc'), (c.get('check') or {}).get('passed'),
           ((c.get('check') or {}).get('check') or {}).get('max_ratio_to_bound'), (c.get('autotune') or {}).get('autotune_tuned_here'))
           for s, c in r['sides'].items()]
    print(' | '.join(out) + ' | changed_vs_vr=%s exp_changed_vs_v1=%s' % (i.get('changed_vs_vr'), i.get('exp_changed_vs_v1')))
except Exception as ex:
    print('no record: ' + repr(ex)[:150])
" $1
}
TRAIN=(v2e_gemm_s8s32/4096x4096x4096x1x0x0/normal v2e_gemm_s8f16/2048x4096x4096x1x0x1/normal
   v2e_gemm_s8/32x8192x4096x1x0x1x14/normal v2e_gemm_s8/512x512x8192x1x0x1x14/normal
   v2e_gemm_s8/4096x4096x4096x1x0x1x14/normal
   v2e_gemm_f16/64x4096x4096x1x0x1/normal v2e_gemm_f16f32/1024x1024x4096x1x0x1/normal
   v2e_gemm_bf16/1024x2048x8192x1x1x1/normal v2e_gemm_f32/1024x1024x1024x0x0x0/normal
   v2e_gemm_f64/1024x1024x1024x0x1x1/normal v2e_grouped_f16/8x1024x4096x4096x1x0x1/normal
   v2e_gemm_bias_gelu_f16/4096x4096x1024x1x1x1/normal)
VAL=(v2e_gemm_s8s32/32x192x864x1x0x0/normal v2e_gemm_s8f16/64x480x320x1x0x1/normal v2e_gemm_s8s32/32x576x704x1x0x0/normal)
$PY -I - "${TRAIN[@]}" <<'PYEOF' || exit 2
import json, sys
sys.path.insert(0, "tools")
import ledger
m = json.load(open("rounds/r04/manifest.json"))
train = {ledger.workload_id(e["family"], e["shape"], e["kind"]) for e in m["train"]}
bad = [w for w in sys.argv[1:] if w not in train]
if bad:
    raise SystemExit("not r04 training workloads: %s" % bad)
PYEOF
for w in "${VAL[@]}"; do
  [ -d rounds/r04/candidates/c1/runs/$(echo $w | sed 's|/|__|g') ] || { echo "not in c1's opened evaluation set: $w"; exit 2; }
done
for w in "${TRAIN[@]}" "${VAL[@]}"; do
  safe=$(echo $w | sed 's|/|__|g'); t0=$(date +%s)
  $PY tools/run_workload.py $w --side vr=$VR --side cand=$CAND --steps check --out $OUT >> $OUT/logs/$safe.log 2>&1 < /dev/null
  echo "rc=$?" >> $OUT/logs/$safe.log
  echo "--- $w (wall_s=$(( $(date +%s) - t0 ))): $(summ $OUT/$safe)"
done
echo "## G6: forced block_k 16 at autotune level 1 without cuBLAS fallback (x6a and x6d repeated on c2; both must pass)"
G=$C/g6_forced; mkdir -p $G/logs
W=v2e_gemm_s8s32/4096x4096x4096x1x0x0/normal; safe=$(echo $W | sed 's|/|__|g')
IN=rounds/r04/inspect/experiments/x6/inputs/v2e_gemm_s8s32__4096x4096x4096x1x0x0__direct_s8_dot.mlir
T16=block_m:128,block_n:128,block_k:16,split_k:1,num_stages:3,num_warps:4,num_ctas:1
F="xla_gpu_override_triton_config=$T16 xla_gpu_cublas_fallback=false xla_gpu_autotune_level=1"
for name in direct widened; do
  extra=(); [ $name = direct ] && extra=(--exp-input $IN)
  t0=$(date +%s)
  $PY tools/run_workload.py $W --side v1=$V1 --side exp=$CAND "${extra[@]}" "--exp-flags=$F" --steps check --out $G/$name >> $G/logs/$name.log 2>&1 < /dev/null
  echo "rc=$?" >> $G/logs/$name.log
  echo "--- g6 $name (wall_s=$(( $(date +%s) - t0 ))): $(summ $G/$name/$safe)"
done
echo "## G6: PTX of the forced program (widened 4096^3) and of the default program (instruction counts, K-loop step)"
for d in $G/widened/$safe $OUT/$safe; do
  side=exp; [ $d = $OUT/$safe ] && side=cand
  k=$($PY -I -c "import json; print(json.load(open('$d/run.json'))['sides']['$side']['compile_key'][:32])")
  D=artifacts/compile/$k/program/dump
  grep -h -o -E '"sizes":\["[0-9]+"\]|block_k[^,]{0,12}' artifacts/compile/$k/program/optimized_hlo.txt | sort | uniq -c | head -6
  for f in $D/*.ptx; do
    echo "== $d $(basename $f): $(grep -c -E '^\.(visible|weak) \.entry' $f) entries"
    grep -o -E "mma\.sync\.aligned\.[a-z0-9.]+|ldmatrix\.[a-z0-9.]+|cp\.async\.[a-z0-9.]+|bar\.sync|st\.global\.[a-z0-9.]+|atom\.[a-z0-9.]+|red\.global\.[a-z0-9.]+" $f | sort | uniq -c | sort -rn | head -12
  done
done
echo "## done"
