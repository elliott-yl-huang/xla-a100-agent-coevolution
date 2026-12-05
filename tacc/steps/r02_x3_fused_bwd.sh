# v2 node step, round r02 S2-S4 (written 2026-11-28; training workloads only, no evaluation data). Discriminating
# experiment X3 for gap r02-g1 (attention backward materializes the [S, S] matrices and computes masked tiles): the
# fused form as three hand-written Triton IR kernels in one module (rounds/r02/inspect/experiments/inputs/x3_fused_bwd/
# gen_x3.py: K1 row statistics, K2 dq, K3 dk/dv; no atomics), run by XLA v2 on the exp side of tools/run_workload.py
# against v1's own program. Checked against the float64 oracle (normal and scaled kinds), then timed (normal kind) when
# it passes. Head sizes <= 128 (the scope of round r01's fused forward; 192 and 256 are out of this experiment).
# The first workload is a compile probe: if the module does not compile, the step stops and prints the error.
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
V1=$ROOT/snapshots/v1; V2=$ROOT/snapshots/v2
[ -f $V1/lib/xla_cuda_plugin.so ] && [ -f $V2/lib/xla_cuda_plugin.so ] || { echo "a snapshot is missing"; exit 2; }
X=rounds/r02/inspect/experiments
IN=$X/inputs/x3_fused_bwd
NAME=${X3_NAME:-x3_fused_bwd}
CFG=${X3_CFG:-}
WIDS=${WIDS:-"v2b_bwd_f16/2x32x32x2048x64x1x0/normal v2b_bwd_f16/2x32x32x2048x32x1x0/normal v2b_bwd_f16/2x32x32x2048x32x0x0/normal \
v2b_bwd_f16/2x32x32x2048x96x0x0/normal v2b_bwd_f16/2x32x32x2048x96x1x0/normal v2b_bwd_f16/2x32x8x2048x128x0x0/normal \
v2b_bwd_f16/2x32x8x2048x64x1x0/normal v2b_bwd_f16/2x32x8x2048x96x0x0/normal v2b_bwd_bf16/2x32x32x2048x128x0x0/normal \
v2b_bwd_bf16/2x32x32x2048x64x0x0/normal v2b_bwd_bf16/2x32x8x2048x128x0x50/normal v2b_bwd_bf16/2x32x8x2048x64x0x50/normal \
v2b_bwd_f16/2x32x32x2048x64x1x0/scaled v2b_bwd_bf16/2x32x32x2048x64x0x0/scaled v2b_bwd_bf16/2x32x8x2048x128x0x50/scaled"}
mkdir -p $IN/$NAME $X/$NAME/logs
args=(); [ -n "$CFG" ] && args=(--cfg "$CFG")
$PY -I $IN/gen_x3.py $IN/$NAME "${args[@]}" $WIDS || { echo "generator failed"; exit 3; }

run_exp() {
  local w=$1; shift
  local out=$X/$NAME safe=$(echo $w | sed 's|/|__|g') kind=${w##*/}
  local LOG=$out/logs/$safe.log t0=$(date +%s)
  $PY tools/run_workload.py $w --side v1=$V1 --side exp=$V2 --exp-input $IN/$NAME/$safe.x3.mlir --steps check --out $out >> $LOG 2>&1 < /dev/null; echo "rc=$? (check)" >> $LOG
  local st=$($PY -I tacc/steps/exp_summary.py $out $w)
  if [ "$kind" = normal ] && echo "$st" | grep -q "exp: rc=0 passed=True"; then
    $PY tools/run_workload.py $w --side v1=$V1 --side exp=$V2 --exp-input $IN/$NAME/$safe.x3.mlir --steps check,time --out $out >> $LOG 2>&1 < /dev/null; echo "rc=$? (time)" >> $LOG
    st=$($PY -I tacc/steps/exp_summary.py $out $w)
  fi
  echo "--- [$NAME] $w (wall_s=$(( $(date +%s) - t0 ))): $st"
}

first=1
for w in $WIDS; do
  run_exp $w
  if [ $first = 1 ]; then
    first=0
    safe=$(echo $w | sed 's|/|__|g')
    if ! $PY -I tacc/steps/exp_summary.py $X/$NAME $w | grep -q "exp: rc=0"; then
      echo "## compile probe failed; the error:"
      $PY -I -c "
import json, sys
r = json.load(open(sys.argv[1]))
print(str(r['sides']['exp'].get('compile_error'))[-4000:])
" $X/$NAME/$safe/run.json 2>&1 | tail -60
      grep -a -i -E "error|Error|failed|expected" $X/$NAME/logs/$safe.log | tail -25 | cut -c1-600
      exit 4
    fi
  fi
done
echo "## done"
