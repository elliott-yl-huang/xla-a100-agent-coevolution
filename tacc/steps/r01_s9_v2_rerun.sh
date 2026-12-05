# v2 node step, round r01 S9 (c1 approved by the user 2026-11-27): rerun the full cumulative suite on the new
# version v2 (snapshot built from tag v2 = c385181, the squash of c1's frozen commit e8d7996, same tree), with the v1
# side beside it: oracle check and timing (references/TOOLS.md, "S9 rerun"). suite/cumulative.json does not exist
# yet (r01 is the run's first round; S10 adds r01's workloads), so the cumulative suite is the model suite alone.
# Models get --dispatches. Then the known-failures list of v2. Waits at most 20 min for the v2 snapshot.
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
V1=$ROOT/snapshots/v1; V2=$ROOT/snapshots/v2
OUT=versions/v2/cumulative; mkdir -p $OUT/logs
for i in $(seq 1 20); do [ -f $V2/lib/xla_cuda_plugin.so ] && break; sleep 60; done
[ -f $V2/lib/xla_cuda_plugin.so ] || { echo "no v2 snapshot after 20 min"; exit 2; }
echo "v2 snapshot: $(grep xla_source_commit $V2/snapshot.json | tr -d ' ,')"
$PY - > $OUT/wids.txt <<'PYX'
import json, os
ids = []
if os.path.exists("suite/cumulative.json"):
    import sys; sys.path.insert(0, "tools")
    import suite
    ids += [suite.wid(e) for e in suite.cumulative()]
ids += ["model/%s" % m["name"] for m in json.load(open("inputs/model_suite.json"))["models"]]
print("\n".join(ids))
PYX
echo "S9 rerun: $(wc -l < $OUT/wids.txt) workloads"
while read w; do
  safe=$(echo $w | sed 's|/|__|g'); LOG=$OUT/logs/$safe.log
  extra=(); case $w in model/*) extra=(--dispatches) ;; esac
  $PY tools/run_workload.py $w --side v1=$V1 --side vr=$V2 "${extra[@]}" --out $OUT >> $LOG 2>&1 < /dev/null
  echo "--- $w: rc=$? $(tail -1 $LOG | cut -c1-160)"
done < $OUT/wids.txt
$PY tools/gate_collect.py known-failures v2 --runs $OUT --side vr; echo "known-failures rc=$?"
echo "## done"
