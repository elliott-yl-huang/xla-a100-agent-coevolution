# v2 node step, round r04 S9 (c2 approved by the user 2026-11-30): rerun the full cumulative suite and the model suite
# on the new version v4 (snapshot built from tag v4 = e605e44, the squash of c2's frozen commit 27fe56f, same tree), with
# the v1 side beside it: oracle check and timing (references/TOOLS.md, "S9 rerun"). Copy of tacc/steps/r02_s9_v3_rerun.sh
# (the fixed one, md5 61ffa1f7) with v4 and the ptxas guard every compiling node step carries since 2026-11-29 (node
# c302-004). suite/cumulative.json holds rounds 1 to 3 (490 workloads); models get --dispatches.
# SHARD=k/n runs every n-th workload from index k (several node steps in parallel; disjoint workload directories).
# known-failures v4 runs after all shards, on the login node (light).
# Time guard (new here): before each workload the step reads its node job's time left (squeue %L). Below 45 minutes it
# puts STOP_<node job> (the node takes no further step) and exits with rc 6, so no run is cut off by the job's limit;
# a re-queued step of the same shard finishes it (run_workload.py skips every workload whose record is there).
module load cuda/12.8 >/dev/null 2>&1
p=$(command -v ptxas)
[ "$p" = /opt/apps/cuda/12.8/bin/ptxas ] || { echo "guard: ptxas on PATH is '$p', not /opt/apps/cuda/12.8/bin/ptxas, on $(hostname): nothing run"; exit 7; }
echo "guard ok: $p on $(hostname) job $NODE_JOB_ID"
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8
PY=$ROOT/venvs/xla/bin/python
SHARD=${SHARD:-0/1}; K=${SHARD%/*}; N=${SHARD#*/}
V1=$ROOT/snapshots/v1; V4=$ROOT/snapshots/v4
OUT=versions/v4/cumulative; mkdir -p $OUT/logs
[ -f $V4/lib/xla_cuda_plugin.so ] && [ -f $V4/SHA256SUMS ] && [ -f versions/v4/manifest.json ] || {
  echo "v4 is not built and registered (snapshots/v4, versions/v4/manifest.json)"; exit 2; }
echo "v4 snapshot: $(grep xla_source_commit $V4/snapshot.json | tr -d ' ,')"
$PY -I - > $OUT/wids_shard${K}of${N}.txt $K $N <<'PYX' || { echo "the workload list failed"; exit 3; }
import json, os, sys
sys.path.insert(0, "tools")
import suite
k, n = int(sys.argv[1]), int(sys.argv[2])
ids = [suite.wid(e) for e in suite.cumulative()["workloads"]]
ids += ["model/%s" % m["name"] for m in json.load(open("inputs/model_suite.json"))["models"]]
print("cumulative and models: %d" % len(ids), file=sys.stderr)
print("\n".join(w for i, w in enumerate(ids) if i % n == k))
PYX
[ -s $OUT/wids_shard${K}of${N}.txt ] || { echo "no workloads in shard $SHARD"; exit 4; }
echo "S9 rerun shard $SHARD: $(wc -l < $OUT/wids_shard${K}of${N}.txt) workloads"
left_s() {  # seconds left on this node job; 999999 when squeue gives no usable answer
  local L d=0 a b c
  L=$(squeue -h -j "$NODE_JOB_ID" -o %L 2>/dev/null | head -1)
  [[ "$L" =~ ^([0-9]+-)?[0-9]+(:[0-9]+){0,2}$ ]] || { echo 999999; return; }
  case $L in *-*) d=${L%%-*}; L=${L#*-} ;; esac
  IFS=: read -r a b c <<< "$L"
  if [ -n "$c" ]; then echo $(( 10#$d*86400 + 10#$a*3600 + 10#$b*60 + 10#$c ))
  elif [ -n "$b" ]; then echo $(( 10#$d*86400 + 10#$a*60 + 10#$b ))
  else echo $(( 10#$d*86400 + 10#$a )); fi
}
echo "node job $NODE_JOB_ID: $(left_s) s left at the start (squeue %L: $(squeue -h -j "$NODE_JOB_ID" -o %L 2>&1 | head -1))"
while read w; do
  t=$(left_s)
  if [ "$t" -lt 2700 ]; then
    touch $ROOT/node_queue/STOP_$NODE_JOB_ID
    echo "--- time guard: node job $NODE_JOB_ID has ${t} s left (< 45 min); stopped before $w; STOP_$NODE_JOB_ID put"
    exit 6
  fi
  safe=$(echo $w | sed 's|/|__|g'); LOG=$OUT/logs/$safe.log
  extra=(); case $w in model/*) extra=(--dispatches) ;; esac
  $PY tools/run_workload.py $w --side v1=$V1 --side vr=$V4 "${extra[@]}" --out $OUT >> $LOG 2>&1 < /dev/null
  echo "--- $w: rc=$? $(tail -1 $LOG | cut -c1-160)"
done < $OUT/wids_shard${K}of${N}.txt
echo "## done"
