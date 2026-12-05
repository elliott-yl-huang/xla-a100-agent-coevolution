# v2 node step, round r02 S9 (c2 approved by the user 2026-11-29): rerun the full cumulative suite and the model suite
# on the new version v3 (snapshot built from tag v3 = 4b036b3, the squash of c2's frozen commit d3d284f, same tree),
# with the v1 side beside it: oracle check and timing (references/TOOLS.md, "S9 rerun"). Generalized from
# tacc/steps/r01_s9_v2_rerun.sh: suite/cumulative.json now holds round 1's 139 workloads; models get --dispatches.
# SHARD=k/n runs every n-th workload from index k (several node steps in parallel; disjoint workload directories).
# known-failures v3 runs after all shards, on the login node (light).
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
SHARD=${SHARD:-0/1}; K=${SHARD%/*}; N=${SHARD#*/}
V1=$ROOT/snapshots/v1; V3=$ROOT/snapshots/v3
OUT=versions/v3/cumulative; mkdir -p $OUT/logs
[ -f $V3/lib/xla_cuda_plugin.so ] && [ -f $V3/SHA256SUMS ] && [ -f versions/v3/manifest.json ] || {
  echo "v3 is not built and registered (snapshots/v3, versions/v3/manifest.json)"; exit 2; }
echo "v3 snapshot: $(grep xla_source_commit $V3/snapshot.json | tr -d ' ,')"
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
while read w; do
  safe=$(echo $w | sed 's|/|__|g'); LOG=$OUT/logs/$safe.log
  extra=(); case $w in model/*) extra=(--dispatches) ;; esac
  $PY tools/run_workload.py $w --side v1=$V1 --side vr=$V3 "${extra[@]}" --out $OUT >> $LOG 2>&1 < /dev/null
  echo "--- $w: rc=$? $(tail -1 $LOG | cut -c1-160)"
done < $OUT/wids_shard${K}of${N}.txt
echo "## done"
