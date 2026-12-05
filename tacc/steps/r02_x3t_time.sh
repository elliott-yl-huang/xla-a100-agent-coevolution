# v2 node step, round r02 S2-S4 (written 2026-11-28; training workloads only). Timing pass of experiment X3 (fused
# attention backward, tacc/steps/r02_x3_fused_bwd.sh, step 122), in a new directory x3_fused_bwd_t: step 122's own
# timing pass reused its check directory and did nothing (ledger correction of 2026-11-28T16:53Z). Times every
# normal-kind workload whose check run in x3_fused_bwd/ passed with a changed program, against v1's program, with the
# same module files (rounds/r02/inspect/experiments/inputs/x3_fused_bwd/x3_fused_bwd/<wid>.x3.mlir).
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
V1=$ROOT/snapshots/v1; V2=$ROOT/snapshots/v2
[ -f $V1/lib/xla_cuda_plugin.so ] && [ -f $V2/lib/xla_cuda_plugin.so ] || { echo "a snapshot is missing"; exit 2; }
X=rounds/r02/inspect/experiments
NAME=${X3_NAME:-x3_fused_bwd}
IN=$X/inputs/x3_fused_bwd/$NAME
for n in $(seq 180); do [ -f $ROOT/node_queue/done/122_r02_x3_fused_bwd.rc ] && break; sleep 30; done
[ -f $ROOT/node_queue/done/122_r02_x3_fused_bwd.rc ] || { echo "step 122 not done after 90 min"; exit 5; }
OUT=$X/${NAME}_t; mkdir -p $OUT/logs
for f in $IN/*__normal.x3.mlir; do
  safe=$(basename $f .x3.mlir); w=$(echo $safe | sed 's|__|/|g')
  st=$($PY -I tacc/steps/exp_summary.py $X/$NAME $w)
  if ! echo "$st" | grep -q "exp: rc=0 passed=True" || ! echo "$st" | grep -q "exp_changed_vs_v1=True"; then
    echo "--- [${NAME}_t] $w: not timed (check run: $st)"; continue
  fi
  t0=$(date +%s)
  $PY tools/run_workload.py $w --side v1=$V1 --side exp=$V2 --exp-input $f --steps check,time --out $OUT >> $OUT/logs/$safe.log 2>&1 < /dev/null
  echo "rc=$? (time)" >> $OUT/logs/$safe.log
  echo "--- [${NAME}_t] $w (wall_s=$(( $(date +%s) - t0 ))): $($PY -I tacc/steps/exp_summary.py $OUT $w)"
done
echo "## done"
