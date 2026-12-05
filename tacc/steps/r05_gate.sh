# v2 node step, round r05 S7 (merge gate runs) of one candidate: the three sides v1, vr (= v4, the current version) and
# cand (the candidate's gate snapshot), for every workload of `tools/suite.py required r05`, with decision reuse unless
# FRESH=1 (freeze.json: changes_autotuning). Copy of tacc/steps/r04_gate.sh for round r05 (v_r = v4; same three passes;
# written 2026-12-02):
#   pass 1, identity: compile every side (nothing timed) -> candidates/<cand>/gate_identity/;
#   pass 2, M2 before any timing: every workload checked against its float64 oracle on the three sides; unchanged
#     workloads and the scaled kind -> candidates/<cand>/runs/ (what gate_collect.py reads), changed normal workloads ->
#     candidates/<cand>/gate_m2/ (their checks are cached by program under artifacts/checks/);
#   pass 3, timing: every changed normal workload (ABBA, cold; warm where the rule requires it) -> candidates/<cand>/runs/.
# run_workload.py does nothing for a workload whose run.json exists, so each workload enters runs/ once, with its final
# steps. SHARD=k/n runs every n-th workload of required.txt from index k (several node steps in parallel); the shards
# write disjoint workload directories. Env: CAND (c1, ...), SNAP (gate snapshot name), SHARD (default 0/1), FRESH.
# Time guard (2026-12-02, as tacc/steps/r05_pair.sh): shards may run on 2 h gpu-a100-dev node jobs, so before each
# workload of every pass the step reads its node job's time left; below 25 minutes it puts STOP_<node job> and exits
# with rc 6, and a re-queued shard continues (finished workloads are skipped by run_workload.py).
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds
module load cuda/12.8 >/dev/null 2>&1
p=$(command -v ptxas)   # the c302-004 lesson (rounds/r03 ledger harness_mistake 2026-11-29T20:06Z)
[ "$p" = /opt/apps/cuda/12.8/bin/ptxas ] || { echo "ptxas on PATH is '$p', not CUDA 12.8's: refusing to compile on $(hostname)"; exit 7; }
PY=$ROOT/venvs/xla/bin/python
: ${CAND:?} ${SNAP:?}
SHARD=${SHARD:-0/1}; K=${SHARD%/*}; N=${SHARD#*/}
V1=$ROOT/snapshots/v1; VR=$ROOT/snapshots/v4; CS=$ROOT/snapshots/$SNAP
CDIR=rounds/r05/candidates/$CAND; IDN=$CDIR/gate_identity; RUNS=$CDIR/runs; LOGS=$CDIR/gate_logs
# M1 comes first: wait (at most 2 h) for the gate snapshot and the gate-phase step records of the build and of a test,
# and stop if a step failed
m1_recorded() {
  [ -f $CS/lib/xla_cuda_plugin.so ] && [ -f $CDIR/build_and_tests/summary.json ] && $PY -I -c "
import json, sys
s = json.load(open(sys.argv[1]))
names = [x.get('name', '') for x in (s if isinstance(s, list) else s.get('steps', []))]
sys.exit(0 if any(n.startswith('build') for n in names) and any(n.startswith('test_') for n in names) else 1)
" $CDIR/build_and_tests/summary.json
}
for n in $(seq 240); do m1_recorded && break; sleep 30; done
m1_recorded || { echo "no gate snapshot or M1 records for $CS after 2 h"; exit 2; }
$PY -I -c "
import json, sys
s = json.load(open(sys.argv[1]))
steps = s if isinstance(s, list) else s.get('steps', [])
bad = [x for x in steps if x.get('exit_code') != 0]
print('M1 steps:', [(x.get('name'), x.get('exit_code')) for x in steps])
sys.exit(1 if bad or not steps else 0)
" $CDIR/build_and_tests/summary.json || { echo "M1 failed or has no steps: no gate runs"; exit 6; }
[ -f $CDIR/freeze.json ] || { echo "not frozen"; exit 3; }
[ -f $CDIR/required.txt ] || { echo "no required.txt (written at the eval-set opening)"; exit 4; }
mkdir -p $LOGS
SIDES=(--side v1=$V1 --side vr=$VR --side cand=$CS)
[ "${FRESH:-0}" = 1 ] && SIDES+=(--fresh-autotune)
awk -v k=$K -v n=$N '(NR - 1) % n == k' $CDIR/required.txt > $CDIR/required_shard${K}of${N}.txt
echo "candidate $CAND snapshot $SNAP ($(grep xla_source_commit $CS/snapshot.json | tr -d ' ,')); shard $SHARD: $(wc -l < $CDIR/required_shard${K}of${N}.txt) of $(wc -l < $CDIR/required.txt)"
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
guard() {  # pass name
  local t; t=$(left_s)
  if [ "$t" -lt 1500 ]; then
    touch $ROOT/node_queue/STOP_$NODE_JOB_ID
    echo "--- time guard ($1): node job $NODE_JOB_ID has ${t} s left (< 25 min); stopped; STOP_$NODE_JOB_ID put"
    exit 6
  fi
}
summ() {  # dir
  $PY -I -c "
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
  guard identity
  safe=$(echo $w | sed 's|/|__|g'); LOG=$LOGS/$safe.log
  $PY tools/run_workload.py $w "${SIDES[@]}" --steps compile --out $IDN >> $LOG 2>&1 < /dev/null; echo "rc=$? (identity)" >> $LOG
done < $CDIR/required_shard${K}of${N}.txt
$PY -I - $IDN $CDIR/required_shard${K}of${N}.txt > $CDIR/changed_shard${K}of${N}.txt <<'PYX'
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
echo "changed against vr: $(grep -c " changed" $CDIR/changed_shard${K}of${N}.txt); without an identity record: $(grep -c " unknown" $CDIR/changed_shard${K}of${N}.txt)"
cat $CDIR/changed_shard${K}of${N}.txt
timed() {  # wid: changed and not the scaled kind
  grep -q "^$1 changed$" $CDIR/changed_shard${K}of${N}.txt && case $1 in */scaled) false ;; *) true ;; esac
}
echo "## pass 2: correctness (M2) on every required workload of the shard, before any timing"
while read w; do
  guard M2
  safe=$(echo $w | sed 's|/|__|g'); LOG=$LOGS/$safe.log
  extra=(); case $w in model/*) extra=(--dispatches) ;; esac
  if timed $w; then out=$CDIR/gate_m2; else out=$RUNS; fi
  $PY tools/run_workload.py $w "${SIDES[@]}" "${extra[@]}" --steps check --out $out >> $LOG 2>&1 < /dev/null; echo "rc=$? (check -> $out)" >> $LOG
  echo "--- $w [check] $(summ $out/$safe)"
done < $CDIR/required_shard${K}of${N}.txt
echo "## pass 3: timing of the changed workloads of the shard"
while read w; do
  timed $w || continue
  guard timing
  safe=$(echo $w | sed 's|/|__|g'); LOG=$LOGS/$safe.log
  extra=(); case $w in model/*) extra=(--dispatches) ;; esac
  $PY tools/run_workload.py $w "${SIDES[@]}" "${extra[@]}" --steps check,time --out $RUNS >> $LOG 2>&1 < /dev/null; echo "rc=$? (check,time)" >> $LOG
  echo "--- $w [check,time] $(summ $RUNS/$safe)"
done < $CDIR/required_shard${K}of${N}.txt
echo "## done"
