# experiment X2c, rest (gap r01-g2): step 094 (tacc/steps/r01_x2c_flag_rest.sh) was cut off by node job 3615866's
# 16 h time limit (2026-11-27 00:53Z) after 40 of its 48 workloads, in the middle of one timing. This step checks the
# workloads of the same list ($OUT/wids_x2c.txt, written by step 094) that have no check record: v1 with and without
# the option, both against the float64 oracle, the exp side from an empty autotune cache as in X2 and X2c. Changed
# before it ran (ledger): no timing here. X2's exp side was never seeded with v1's autotune cache, so a v1/exp
# difference can be the autotuner's choice alone (MEASUREMENT.md section 9); step 094c (X2e) recompiles every changed
# program seeded and times only what still differs. The interrupted timing's partial directory stays, unchanged, in
# $OUT/interrupted_job3615866/. No evaluation workload. Runs before steps 094c and 095; nothing else on the node.
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
SNAP=$ROOT/snapshots/v1
OUT=rounds/r01/inspect/experiments/x2_no_dot_strength_reduction
FL="--exp-flags=xla_disable_hlo_passes=dot-strength-reduction"
echo "X2c rest: list of $(wc -l < $OUT/wids_x2c.txt) workloads (step 094's); checking those without a check record"
while read w; do
  safe=$(echo $w | sed 's|/|__|g'); LOG=$OUT/logs/$safe.log
  [ -f $OUT/check/$safe/identity.json ] && continue
  extra=(); case $w in model/*) extra=(--dispatches) ;; esac
  echo "== step $STEP_NAME (node job $NODE_JOB_ID)" >> $LOG
  $PY tools/run_workload.py $w --side v1=$SNAP --side exp=$SNAP "$FL" "${extra[@]}" --steps check --out $OUT/check >> $LOG 2>&1 < /dev/null
  echo "rc=$? (check)" >> $LOG
  $PY -c "
import json, sys
try:
    i = json.load(open(sys.argv[1] + '/identity.json')); r = json.load(open(sys.argv[1] + '/run.json'))
    e = r['sides']['exp']; v = r['sides']['v1']
    print('--- %s: changed %d, passed exp %d v1 %d, compile_rc %s, ratio %s' % (sys.argv[2], bool(i.get('exp_changed_vs_v1')),
          bool((e.get('check') or {}).get('passed')), bool((v.get('check') or {}).get('passed')), e.get('compile_rc'),
          json.dumps(((e.get('check') or {}).get('check') or {}).get('max_ratio_to_bound'))))
except Exception as ex:
    print('--- %s: no record %r' % (sys.argv[2], repr(ex)[:200]))
" $OUT/check/$safe $w
done < $OUT/wids_x2c.txt
echo "## done"
