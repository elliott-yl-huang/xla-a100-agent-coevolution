# v2 node step: round r05, S1b pairing (tools/pair.py run) of the training workloads of the families in FAMS (required),
# against XLA v4 (snapshots/v4). tacc/steps/r04_pair.sh with the round and the version changed (2026-12-01); r04_pair.sh was
# tacc/steps/r03_pair.sh with the round changed and the ptxas guard of 2026-11-29 added
# (rounds/r03 ledger harness_mistake 20:06Z: a node without CUDA 12.8's ptxas compiles other programs) (2026-11-30); as there:
#   - one step per family, so two nodes never pair the same workload;
#   - no intake here (two nodes could race on it): tools/suite.py intake r05 runs on the login node before;
#   - no table here (two nodes would rewrite the same file): tools/pair.py table r05 runs once, after the last family.
# A workload that already has a pairing record is skipped by pair.py's own cache; records are never overwritten.
# Time guard (2026-12-02, as tacc/steps/r04_s9_v4_rerun.sh): the round's pairing also runs on 2 h gpu-a100-dev node jobs, so before
# each workload the step reads its node job's time left (squeue %L); below 25 minutes it puts STOP_<node job> (the node takes no
# further step) and exits with rc 6, so that no workload is cut off by the job's limit; a re-queued step finishes the rest.
export CUDA_VISIBLE_DEVICES=0 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds CUDA_HOME=/opt/apps/cuda/12.8
module load cuda/12.8 >/dev/null 2>&1
p=$(command -v ptxas)
[ "$p" = /opt/apps/cuda/12.8/bin/ptxas ] || { echo "ptxas on PATH is '$p', not CUDA 12.8's: refusing to compile on $(hostname)"; exit 7; }
PY=$ROOT/venvs/xla/bin/python
R=r05
[ -n "$FAMS" ] || { echo "FAMS is empty"; exit 2; }
[ -f rounds/$R/manifest.json ] || { echo "rounds/$R/manifest.json is missing: run tools/suite.py intake $R first"; exit 2; }
[ -f $ROOT/snapshots/v4/lib/xla_cuda_plugin.so ] || { echo "no v4 snapshot"; exit 2; }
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
while read w; do
  t=$(left_s)
  if [ "$t" -lt 1500 ]; then
    touch $ROOT/node_queue/STOP_$NODE_JOB_ID
    echo "--- time guard: node job $NODE_JOB_ID has ${t} s left (< 25 min); stopped before $w; STOP_$NODE_JOB_ID put"
    exit 6
  fi
  echo "--- $w"; LOG=$OUT/logs/$(echo $w | tr / _).log
  echo "== step $STEP_NAME (node job $NODE_JOB_ID, $(hostname))" >> $LOG
  t0=$(date +%s)
  $PY tools/pair.py run $w --xla $ROOT/snapshots/v4 --out $OUT >> $LOG 2>&1 < /dev/null; echo "rc=$?" >> $LOG
  grep -a -v "^rc=" $LOG | tail -1 | cut -c1-1500; echo "wall_s=$(( $(date +%s) - t0 ))"
done < $OUT/wids_$STEP_NAME.txt
echo "## done"
