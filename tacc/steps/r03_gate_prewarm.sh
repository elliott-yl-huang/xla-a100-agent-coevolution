# v2 node step, round r03 S7: warm the shared compile and check caches for the rest of one gate shard, from another
# node (written 2026-11-29). Gate shard 160_r03_c1_gate_s5 lost about 1.5 h in pass 1: one newly opened evaluation shape
# does not compile within the run limit (1800 s) on v1 and v3, so its three compiles each run to the limit. This step
# runs, for that shard's workloads from the LAST one backwards down to index FROM (1-based in the shard's list), the
# same three-side command as the shard's pass 2 (tools/run_workload.py with --side v1/vr/cand, --dispatches for models,
# --steps check), into its own directory candidates/<cand>/gate_prewarm_s<k>/, which gate_collect.py never reads.
# run_workload.py compiles each (compiler, module, flags, autotune seed) once and checks each program once, whatever
# number of jobs ask (tools/harness/common.py once/cache_lock: an atomic mkdir lock, safe across nodes), so the shard
# then reads the same compile and check records instead of making them; its own records, its identity check and all of
# its timing (pass 3, on its own node) are unchanged. Nothing is timed here. The step stops when the shard has reached
# a workload already (its own record exists) or has ended. Env: CAND, SNAP, SHARD (k/n), FROM.
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
: ${CAND:?} ${SNAP:?} ${SHARD:?} ${FROM:?}
K=${SHARD%/*}; N=${SHARD#*/}
V1=$ROOT/snapshots/v1; VR=$ROOT/snapshots/v3; CS=$ROOT/snapshots/$SNAP
CDIR=rounds/r03/candidates/$CAND; IDN=$CDIR/gate_identity; RUNS=$CDIR/runs; M2=$CDIR/gate_m2
OUT=$CDIR/gate_prewarm_s$K; LOGS=$OUT/logs
L=$CDIR/required_shard${K}of${N}.txt
[ -f $CS/lib/xla_cuda_plugin.so ] || { echo "no gate snapshot $CS"; exit 2; }
[ -f $CDIR/freeze.json ] && [ -f $L ] || { echo "not frozen, or no shard list $L"; exit 3; }
grep -q '"changes_autotuning": false' $CDIR/freeze.json || { echo "freeze.json does not say changes_autotuning false: the shard would run --fresh-autotune; not warmed"; exit 4; }
mkdir -p $LOGS
SIDES=(--side v1=$V1 --side vr=$VR --side cand=$CS)
TOTAL=$(wc -l < $L)
echo "candidate $CAND snapshot $SNAP; shard $SHARD list $L: $TOTAL workloads; warming $TOTAL down to $FROM"
i=$TOTAL
for w in $(tac $L); do
  [ $i -lt $FROM ] && break
  safe=$(echo $w | sed 's|/|__|g')
  if [ -e $ROOT/node_queue/done/160_r03_${CAND}_gate_s$K.rc ]; then echo "--- the shard has ended: stop at #$i"; break; fi
  if [ -f $RUNS/$safe/run.json ] || [ -f $M2/$safe/run.json ]; then echo "--- #$i $w: the shard's own check record exists: stop"; break; fi
  extra=(); case $w in model/*) extra=(--dispatches) ;; esac
  t0=$(date +%s)
  $PY tools/run_workload.py $w "${SIDES[@]}" "${extra[@]}" --steps check --out $OUT >> $LOGS/$safe.log 2>&1 < /dev/null
  echo "--- #$i $w rc=$? wall_s=$(( $(date +%s) - t0 ))"
  i=$((i - 1))
done
echo "## done"
