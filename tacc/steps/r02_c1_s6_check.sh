# v2 node step, round r02 S6 development check of candidate c1 (16-bit 3-D convolutions get NHWC on compute capability
# 8.x; written 2026-11-28). references/TOOLS.md "S6 development check": tools/run_workload.py --side vr=<v2>
# --side cand=<r02-c1> --steps check on every training workload of the gap's families, normal and scaled
# (v2c_dgrad3d_f16f32, v2c_wgrad3d_f16f32), into rounds/r02/candidates/c1/s6_dev/runs. Correctness only, training data
# only; the evaluation set stays sealed. Also the counterexamples of the rule (f32 3-D and 2-D, 2-D f16), whose programs
# must be identical to v2's (identity.json changed_vs_vr false). Waits for the snapshot of the S6 build (job 3620246)
# for at most 3 h.
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
VR=$ROOT/snapshots/v2; CAND=$ROOT/snapshots/${SNAP:-r02-c1}
for n in $(seq 360); do [ -f $CAND/lib/xla_cuda_plugin.so ] && [ -f $CAND/SHA256SUMS ] && break; sleep 30; done
[ -f $CAND/lib/xla_cuda_plugin.so ] || { echo "snapshot $CAND not there after 3 h"; exit 5; }
OUT=rounds/r02/candidates/c1/s6_dev/${RUNS:-runs}; mkdir -p $OUT/logs
summ() {  # run dir of one workload: each side's check and whether the candidate's program differs from v2's
  $PY -I -c "
import json, sys
d = sys.argv[1]
try:
    r = json.load(open(d + '/run.json')); i = json.load(open(d + '/identity.json'))
    out = ['%s: rc=%s passed=%s max_ratio=%s' % (s, c.get('compile_rc'), (c.get('check') or {}).get('passed'),
           ((c.get('check') or {}).get('check') or {}).get('max_ratio_to_bound')) for s, c in r['sides'].items()]
    print(' | '.join(out) + ' | changed_vs_vr=%s' % i.get('changed_vs_vr'))
except Exception as ex:
    print('no record: ' + repr(ex)[:150])
" $1
}
for w in v2c_dgrad3d_f16f32/4x16x28x28x64x64x3x3x3x1x1/normal v2c_dgrad3d_f16f32/4x16x28x28x64x64x3x3x3x1x1/scaled \
         v2c_wgrad3d_f16f32/4x16x28x28x64x128x3x3x3x1x1/normal v2c_wgrad3d_f16f32/4x16x28x28x64x128x3x3x3x1x1/scaled \
         v2c_dgrad3d_f32/2x16x28x28x32x64x3x3x3x2x1/normal v2c_dgrad3d_f32/4x16x28x28x64x64x3x3x3x1x1/normal \
         v2c_wgrad3d_f32/2x8x28x28x64x64x3x3x3x1x1/normal v2c_wgrad3d_f32/4x16x28x28x64x64x3x3x3x1x1/normal \
         v2c_dgrad2d_f16/16x56x56x128x128x3x3x1x1/normal v2c_dgrad2d_f16f32/32x56x56x128x256x3x3x2x1/normal; do
  safe=$(echo $w | sed 's|/|__|g'); t0=$(date +%s)
  $PY tools/run_workload.py $w --side vr=$VR --side cand=$CAND --steps check --out $OUT >> $OUT/logs/$safe.log 2>&1 < /dev/null
  echo "rc=$?" >> $OUT/logs/$safe.log
  echo "--- $w (wall_s=$(( $(date +%s) - t0 ))): $(summ $OUT/$safe)"
done
echo "## done"
