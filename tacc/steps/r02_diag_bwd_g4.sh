# v2 node step, round r02, follow-up to S1b pairing (written 2026-11-28; training workloads only, no evaluation data):
# in pairing step 101, XLA v2 failed G4 on v2b_bwd_f16/2x16x16x2048x192x0x0/normal (largest error 1.29x the bound, on
# output 2; the expert sides were at 0.17x). This step runs the S2-S4 inspect command of references/TOOLS.md with
# --steps check (no timing) on v1 and v2 for that workload and for the two with the next-largest XLA margins in
# pairing (0.909: the same shape, causal; 0.858: 2x32x32x2048x96x0x0, non-causal), to see whether v1 shares the
# failure and whether r01's patch changed these programs (identity.json). Each side's compile record (optimized HLO,
# dump) lands in artifacts/compile/<key>/program/ for triage.
export CUDA_VISIBLE_DEVICES=0 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds CUDA_HOME=/opt/apps/cuda/12.8
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
V1=$ROOT/snapshots/v1; V2=$ROOT/snapshots/v2
[ -f $V1/lib/xla_cuda_plugin.so ] && [ -f $V2/lib/xla_cuda_plugin.so ] || { echo "a snapshot is missing"; exit 2; }
OUT=rounds/r02/inspect/g4_check; LOGS=$OUT/logs; mkdir -p $LOGS
summ() {  # run directory of one workload
  $PY -c "
import json, sys
d = sys.argv[1]
try:
    r = json.load(open(d + '/run.json'))
    out = []
    for s in ('v1', 'vr'):
        c = r['sides'].get(s, {})
        ck = c.get('check', {})
        out.append('%s: compile_rc=%s passed=%s max_ratio=%s' % (s, c.get('compile_rc'), ck.get('passed'),
                                                               (ck.get('check') or {}).get('max_ratio_to_bound')))
    try:
        i = json.load(open(d + '/identity.json'))
        out.append('identity: ' + ', '.join('%s=%s' % (k, v) for k, v in i.items() if k.startswith('changed')))
    except Exception as ex:
        out.append('no identity.json: ' + repr(ex)[:80])
    print(' | '.join(out))
except Exception as ex:
    print('no record:', repr(ex)[:150])
" $1
}
for w in v2b_bwd_f16/2x16x16x2048x192x0x0/normal v2b_bwd_f16/2x16x16x2048x192x1x0/normal v2b_bwd_f16/2x32x32x2048x96x0x0/normal; do
  safe=$(echo $w | sed 's|/|__|g'); LOG=$LOGS/$safe.log; t0=$(date +%s)
  $PY tools/run_workload.py $w --side v1=$V1 --side vr=$V2 --steps check --out $OUT >> $LOG 2>&1 < /dev/null; echo "rc=$?" >> $LOG
  echo "--- $w (wall_s=$(( $(date +%s) - t0 ))): $(summ $OUT/$safe)"
done
echo "## done"
