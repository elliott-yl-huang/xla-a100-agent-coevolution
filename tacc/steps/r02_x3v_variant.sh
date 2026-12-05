# v2 node step, round r02 S2-S4 (written 2026-11-28; training workloads only). A variant of experiment X3 (fused
# attention backward): GEN (a generator under rounds/r02/inspect/experiments/inputs/x3_fused_bwd/), NAME (output name),
# optional CFG (the generator's --cfg) and WIDS. Each workload is checked against the float64 oracle in $X/$NAME and,
# for the normal kind when it passes, timed against v1's program in a separate directory $X/${NAME}_t (a second
# tools/run_workload.py call into the same directory does nothing: ledger correction 2026-11-28T16:53Z).
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
V1=$ROOT/snapshots/v1; V2=$ROOT/snapshots/v2
[ -f $V1/lib/xla_cuda_plugin.so ] && [ -f $V2/lib/xla_cuda_plugin.so ] || { echo "a snapshot is missing"; exit 2; }
X=rounds/r02/inspect/experiments
IN=$X/inputs/x3_fused_bwd
: ${GEN:?} ${NAME:?} ${WIDS:?}
mkdir -p $IN/$NAME $X/$NAME/logs $X/${NAME}_t/logs
args=(); [ -n "$CFG" ] && args=(--cfg "$CFG")
$PY -I $IN/$GEN $IN/$NAME "${args[@]}" $WIDS || { echo "generator failed"; exit 3; }
sha256sum $IN/$GEN
for w in $WIDS; do
  safe=$(echo $w | sed 's|/|__|g'); kind=${w##*/}; f=$IN/$NAME/$safe.x3.mlir; t0=$(date +%s)
  $PY tools/run_workload.py $w --side v1=$V1 --side exp=$V2 --exp-input $f --steps check --out $X/$NAME >> $X/$NAME/logs/$safe.log 2>&1 < /dev/null
  st=$($PY -I tacc/steps/exp_summary.py $X/$NAME $w)
  if ! echo "$st" | grep -q "exp: rc=0"; then
    echo "--- [$NAME] $w: exp did not compile or run: $st"
    $PY -I -c "
import json, sys
r = json.load(open(sys.argv[1]))
print(str(r['sides']['exp'].get('compile_error'))[-3000:])
" $X/$NAME/$safe/run.json 2>&1 | tail -40
    continue
  fi
  if [ "$kind" = normal ] && echo "$st" | grep -q "exp: rc=0 passed=True"; then
    $PY tools/run_workload.py $w --side v1=$V1 --side exp=$V2 --exp-input $f --steps check,time --out $X/${NAME}_t >> $X/${NAME}_t/logs/$safe.log 2>&1 < /dev/null
    st=$($PY -I tacc/steps/exp_summary.py $X/${NAME}_t $w)
  fi
  echo "--- [$NAME] $w (wall_s=$(( $(date +%s) - t0 ))): $st"
done
echo "## done"
