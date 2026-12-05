# v2 node step, round r01 S7 of c1: the merge gate's runs on the three sides v1, vr (= v1, the current version) and
# cand (the gate snapshot r01-c1-gate), for every workload of tools/suite.py required r01, with decision reuse
# (freeze.json: changes_autotuning false):
#   pass 1, identity: compile every side (content-addressed; nothing is timed) -> candidates/c1/gate_identity/;
#   pass 2, M2 before any timing (MERGE_GATE section 1): every workload checked against its float64 oracle on the three
#     sides; unchanged workloads and the scaled kind -> candidates/c1/runs/ (what gate_collect.py reads), changed normal
#     workloads -> candidates/c1/gate_m2/ (their check results are cached by program under artifacts/checks/);
#   pass 3, timing: every changed normal workload (ABBA, cold, warm where the rule requires it) -> candidates/c1/runs/,
#     reusing its cached checks. Models get --dispatches.
# run_workload.py does nothing for a workload whose run.json exists, so each workload enters candidates/c1/runs once,
# with its final steps.
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
V1=$ROOT/snapshots/v1; CAND=$ROOT/snapshots/r01-c1-gate
[ -f $CAND/lib/xla_cuda_plugin.so ] || { echo "no gate snapshot $CAND"; exit 2; }
CDIR=rounds/r01/candidates/c1; IDN=$CDIR/gate_identity; RUNS=$CDIR/runs; LOGS=$CDIR/gate_logs
[ -f $CDIR/freeze.json ] || { echo "not frozen"; exit 3; }
mkdir -p $LOGS
SIDES=(--side v1=$V1 --side vr=$V1 --side cand=$CAND)
$PY tools/suite.py required r01 > $CDIR/required.txt || exit 4
echo "candidate snapshot r01-c1-gate ($(grep xla_source_commit $CAND/snapshot.json | tr -d ' ,')); required: $(wc -l < $CDIR/required.txt)"
summ() {  # dir
  $PY -c "
import json, sys
d = sys.argv[1]
try:
    i = json.load(open(d + '/identity.json')); r = json.load(open(d + '/run.json'))
    out = ['changed_vs_vr=%s' % i.get('changed_vs_vr')]
    for s in ('v1', 'vr', 'cand'):
        c = r['sides'].get(s, {})
        out.append('%s:rc=%s,check=%s,ratio=%s' % (s, c.get('compile_rc'), (c.get('check') or {}).get('passed'),
                   ((c.get('check') or {}).get('check') or {}).get('max_ratio_to_bound')))
    t = r.get('timing') or {}
    out.append('timed=%s %s' % (t.get('done'), t.get('skipped') or ''))
    print(' '.join(out))
except Exception as ex:
    print('no record:', repr(ex)[:150])
" $1
}
echo "## pass 1: identity (compile only)"
while read w; do
  safe=$(echo $w | sed 's|/|__|g'); LOG=$LOGS/$safe.log
  $PY tools/run_workload.py $w "${SIDES[@]}" --steps compile --out $IDN >> $LOG 2>&1 < /dev/null; echo "rc=$? (identity)" >> $LOG
done < $CDIR/required.txt
$PY - $IDN $CDIR/required.txt > $CDIR/changed.txt <<'PYX'
import json, sys
idn, req = sys.argv[1], sys.argv[2]
for w in open(req).read().split():
    try:
        i = json.load(open(f"{idn}/{w.replace('/', '__')}/identity.json"))
    except Exception:
        print(w, "unknown")
        continue
    if i.get("changed_vs_vr"):
        print(w, "changed")
PYX
echo "changed against vr: $(grep -c " changed" $CDIR/changed.txt); without an identity record: $(grep -c " unknown" $CDIR/changed.txt)"
cat $CDIR/changed.txt
timed() {  # wid: changed and not the scaled kind
  grep -q "^$1 changed$" $CDIR/changed.txt && case $1 in */scaled) false ;; *) true ;; esac
}
echo "## pass 2: correctness (M2) on every required workload, before any timing"
while read w; do
  safe=$(echo $w | sed 's|/|__|g'); LOG=$LOGS/$safe.log
  extra=(); case $w in model/*) extra=(--dispatches) ;; esac
  if timed $w; then out=$CDIR/gate_m2; else out=$RUNS; fi
  $PY tools/run_workload.py $w "${SIDES[@]}" "${extra[@]}" --steps check --out $out >> $LOG 2>&1 < /dev/null; echo "rc=$? (check -> $out)" >> $LOG
  echo "--- $w [check] $(summ $out/$safe)"
done < $CDIR/required.txt
echo "## pass 3: timing of the changed workloads"
while read w; do
  timed $w || continue
  safe=$(echo $w | sed 's|/|__|g'); LOG=$LOGS/$safe.log
  extra=(); case $w in model/*) extra=(--dispatches) ;; esac
  $PY tools/run_workload.py $w "${SIDES[@]}" "${extra[@]}" --steps check,time --out $RUNS >> $LOG 2>&1 < /dev/null; echo "rc=$? (check,time)" >> $LOG
  echo "--- $w [check,time] $(summ $RUNS/$safe)"
done < $CDIR/required.txt
echo "## done"
