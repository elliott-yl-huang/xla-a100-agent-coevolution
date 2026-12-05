# experiment X2c (gap r01-g2, decode attention; the reach of the rung-1 option): X2's option
# xla_disable_hlo_passes=dot-strength-reduction applies to a whole compile, so before it is offered as a strategy, find
# what else it changes. For every r01 training workload that X2 and X2b did not check (the 24 normal workloads outside
# decode and paged, and the 12 scaled kinds, decode and paged ones included) and for the 12 models of the suite: compile
# v1 with and without the option, check both against the float64 oracle, and time (ABBA, cold and warm) only a normal
# workload or model whose program changed and passed. No evaluation workload: the list is the training tier and the
# model kind of candidates/c1/workloads.json. Runs after step 093; nothing else on the node.
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
SNAP=$ROOT/snapshots/v1
OUT=rounds/r01/inspect/experiments/x2_no_dot_strength_reduction; mkdir -p $OUT/logs
FL="--exp-flags=xla_disable_hlo_passes=dot-strength-reduction"
$PY - $OUT > $OUT/wids_x2c.txt <<'PYX'
import json, os, sys
out = sys.argv[1]
w = json.load(open("rounds/r01/candidates/c1/workloads.json"))
done = set(os.listdir(os.path.join(out, "check")))
for k, v in sorted(w.items()):
    if v["tier"] in ("train", "model") and k.replace("/", "__") not in done:
        print(k)
PYX
echo "X2c: $(wc -l < $OUT/wids_x2c.txt) workloads (training outside X2/X2b, scaled kinds, models)"
while read w; do
  safe=$(echo $w | sed 's|/|__|g'); LOG=$OUT/logs/$safe.log
  extra=(); case $w in model/*) extra=(--dispatches) ;; esac
  args=(--side v1=$SNAP --side exp=$SNAP "$FL")
  $PY tools/run_workload.py $w "${args[@]}" "${extra[@]}" --steps check --out $OUT/check >> $LOG 2>&1 < /dev/null; echo "rc=$? (check)" >> $LOG
  st=$($PY -c "
import json, sys
try:
    i = json.load(open(sys.argv[1] + '/identity.json')); r = json.load(open(sys.argv[1] + '/run.json'))
    e = r['sides']['exp']; v = r['sides']['v1']
    print(int(bool(i.get('exp_changed_vs_v1'))), int(bool((e.get('check') or {}).get('passed'))),
          'v1_passed', int(bool((v.get('check') or {}).get('passed'))), 'compile_rc', e.get('compile_rc'),
          'ratio', json.dumps(((e.get('check') or {}).get('check') or {}).get('max_ratio_to_bound')))
except Exception as ex:
    print('x', 'x', repr(ex)[:200])
" $OUT/check/$safe 2>/dev/null)
  echo "--- $w: changed, passed: $st"
  case "$w:$st" in
    */scaled:*) ;;
    *:"1 1 "*) $PY tools/run_workload.py $w "${args[@]}" "${extra[@]}" --steps check,time --out $OUT >> $LOG 2>&1 < /dev/null; echo "rc=$? (time)" >> $LOG ;;
    *:"x x"*) grep -a -i "error\|exceed\|failed" $LOG | tail -3 | cut -c1-300 ;;
  esac
done < $OUT/wids_x2c.txt
echo "## done"
