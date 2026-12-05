# v2 node step: round r04, S1b pairing (tools/pair.py run) of the training workloads of the families in FAMS (required),
# against XLA v3 (snapshots/v3). tacc/steps/r03_pair.sh with the round changed and the ptxas guard of 2026-11-29 added
# (rounds/r03 ledger harness_mistake 20:06Z: a node without CUDA 12.8's ptxas compiles other programs) (2026-11-30); as there:
#   - one step per family, so two nodes never pair the same workload;
#   - no intake here (two nodes could race on it): tools/suite.py intake r04 ran on the login node before;
#   - no table here (two nodes would rewrite the same file): tools/pair.py table r04 runs once, after the last family.
# A workload that already has a pairing record is skipped by pair.py's own cache; records are never overwritten.
export CUDA_VISIBLE_DEVICES=0 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds CUDA_HOME=/opt/apps/cuda/12.8
module load cuda/12.8 >/dev/null 2>&1
p=$(command -v ptxas)
[ "$p" = /opt/apps/cuda/12.8/bin/ptxas ] || { echo "ptxas on PATH is '$p', not CUDA 12.8's: refusing to compile on $(hostname)"; exit 7; }
PY=$ROOT/venvs/xla/bin/python
R=r04
[ -n "$FAMS" ] || { echo "FAMS is empty"; exit 2; }
[ -f rounds/$R/manifest.json ] || { echo "rounds/$R/manifest.json is missing: run tools/suite.py intake $R first"; exit 2; }
[ -f $ROOT/snapshots/v3/lib/xla_cuda_plugin.so ] || { echo "no v3 snapshot"; exit 2; }
OUT=rounds/$R/pairing; mkdir -p $OUT/logs
$PY - "$FAMS" "$R" > $OUT/wids_$STEP_NAME.txt <<'PY' || exit 2
import json, sys
sys.path.insert(0, "tools")
import ledger
fams, r = sys.argv[1].split(), sys.argv[2]
m = json.load(open(f"rounds/{r}/manifest.json"))
bad = [f for f in fams if f not in m["families"]]
if bad:
    raise SystemExit(f"not families of {r}: {bad}")
for fam in fams:
    for e in m["train"]:
        if e["family"] == fam:
            print(ledger.workload_id(e["family"], e["shape"], e["kind"]))
PY
if [ -n "$PART" ]; then
  # PART=i/n: this step takes every n-th workload of the list, starting at the i-th, so that a large family can be
  # split over several steps (and nodes) without two steps sharing a workload
  i=${PART%/*}; n=${PART#*/}
  awk -v i=$i -v n=$n '(NR - 1) % n == i - 1' $OUT/wids_$STEP_NAME.txt > $OUT/wids_$STEP_NAME.part && mv $OUT/wids_$STEP_NAME.part $OUT/wids_$STEP_NAME.txt
fi
echo "step $STEP_NAME, node job $NODE_JOB_ID on $(hostname): $(wc -l < $OUT/wids_$STEP_NAME.txt) workloads of $FAMS${PART:+ (part $PART)}"
while read w; do
  echo "--- $w"; LOG=$OUT/logs/$(echo $w | tr / _).log
  echo "== step $STEP_NAME (node job $NODE_JOB_ID, $(hostname))" >> $LOG
  t0=$(date +%s)
  $PY tools/pair.py run $w --xla $ROOT/snapshots/v3 --out $OUT >> $LOG 2>&1 < /dev/null; echo "rc=$?" >> $LOG
  grep -a -v "^rc=" $LOG | tail -1 | cut -c1-1500; echo "wall_s=$(( $(date +%s) - t0 ))"
done < $OUT/wids_$STEP_NAME.txt
echo "## done"
