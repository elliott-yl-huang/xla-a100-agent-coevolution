# v2 node step, round r02 S7 of candidate c2 (fused attention backward; written 2026-11-28). Hardware-safety checks
# beyond the G6 plan of proposal c2.json, on training and development-only shapes; c2 is frozen, nothing here feeds back.
# 1. a development-only shape for the padded-head-size-128 tiling (T4) whose lengths are not multiples of the tiles,
#    v2b_bwd_f16/2x8x2x1000x96x1x0/normal (grouped-query, causal): oracle check on v2 and the candidate, PTX facts and
#    the static scan of rounds/r02/candidates/c2/s6_dev/g6/g6_ptx_scan.py;
# 2. compute-sanitizer racecheck, memcheck, synccheck and initcheck, backward kernels only, on the two T4 programs:
#    the training workload v2b_bwd_f16/2x32x32x2048x96x1x0/normal (its 129e check record) and the shape of 1;
# 3. a control for the kernel filter of 129e: racecheck and memcheck with no --kernel-name (every kernel of the
#    program) on the development-only shape v2b_bwd_f16/2x8x2x1000x64x1x0/normal (T1), and synccheck and initcheck on
#    its backward kernels.
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
VR=$ROOT/snapshots/v2; CAND=$ROOT/snapshots/r02-c2
SAN=$CUDA_HOME/bin/compute-sanitizer
S6=rounds/r02/candidates/c2/s6_dev; OUT=rounds/r02/candidates/c2/g6_extra; RUNS=$OUT/runs; LOGS=$OUT/logs
mkdir -p $LOGS /tmp/$USER
echo "candidate snapshot r02-c2 ($(grep xla_source_commit $CAND/snapshot.json | tr -d ' ,'))"
DEV96=v2b_bwd_f16/2x8x2x1000x96x1x0/normal
s=$(echo $DEV96 | sed 's|/|__|g')
$PY tools/run_workload.py $DEV96 --side vr=$VR --side cand=$CAND --steps check --out $RUNS >> $LOGS/$s.log 2>&1 < /dev/null
echo "rc=$?" >> $LOGS/$s.log
echo "## 1. development-only $DEV96: $($PY -I -c "
import json, sys
d = sys.argv[1]
try:
    r = json.load(open(d + '/run.json')); i = json.load(open(d + '/identity.json'))
    bwd = sum(1 for k in i['sides']['cand'].get('executables', {}) if k.startswith('ptx::fused_attention_bwd'))
    out = ['%s: rc=%s passed=%s max_ratio=%s' % (s, c.get('compile_rc'), (c.get('check') or {}).get('passed'),
           ((c.get('check') or {}).get('check') or {}).get('max_ratio_to_bound')) for s, c in r['sides'].items()]
    print(' | '.join(out) + ' | bwd_kernels=%d changed_vs_vr=%s' % (bwd, i.get('changed_vs_vr')))
except Exception as ex:
    print('no record: ' + repr(ex)[:150])
" $RUNS/$s)"
prog_of() {  # run dir -> "<program dir> <case dir>"
  $PY -I -c "
import json, sys
r = json.load(open(sys.argv[1] + '/run.json'))
print('artifacts/compile/' + r['sides']['cand']['compile_key'][:32] + '/program', r['case_dir'])
" $1
}
san() {  # tool, filter (kns=... or none), program dir, case dir, log
  local flt=""; [ "$2" = none ] || flt="--kernel-name $2"
  XLA_SIDE_PLUGIN=$CAND/lib/xla_cuda_plugin.so JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
    timeout 3000 $SAN --tool $1 $flt --print-limit 50 \
    $PY -I tools/harness/xla_side.py run $3 $4 /tmp/$USER/c2san_$1_out > $5 2>&1 < /dev/null
  echo "    $1 (filter $2) rc=$? | $(grep -a "ERROR SUMMARY\|RACECHECK SUMMARY\|SYNCCHECK SUMMARY\|INITCHECK SUMMARY\|Hazard\|Invalid\|Uninitialized\|rror" $5 | head -3 | tr '\n' ' ' | cut -c1-300)"
}
read prog case_dir <<< $(prog_of $RUNS/$s)
echo "   program $prog"
$PY -I $S6/g6/g6_ptx_scan.py $prog | grep -v "^   trace"
echo "## 2. T4 programs: racecheck, memcheck, synccheck, initcheck (backward kernels)"
for w in v2b_bwd_f16/2x32x32x2048x96x1x0/normal $DEV96; do
  sw=$(echo $w | sed 's|/|__|g')
  if [ $w = $DEV96 ]; then d=$RUNS/$sw; else d=$S6/runs/$sw; fi
  [ -f $d/run.json ] || { echo "--- $w: no check record"; continue; }
  read prog case_dir <<< $(prog_of $d)
  ls $prog/dump/*.ptx | xargs grep -l "\.entry\s*fused_attention_bwd" > /dev/null || { echo "--- $w: no backward kernel, not run"; continue; }
  echo "--- $w: $prog"
  for tool in racecheck memcheck synccheck initcheck; do
    san $tool kns=fused_attention_bwd $prog $case_dir $LOGS/$sw.sanitizer_$tool.log
  done
done
echo "## 3. control for the kernel filter: T1 development-only shape"
DEV64=v2b_bwd_f16/2x8x2x1000x64x1x0/normal; sw=$(echo $DEV64 | sed 's|/|__|g')
read prog case_dir <<< $(prog_of $S6/runs/$sw)
echo "--- $DEV64: $prog"
for tool in racecheck memcheck; do san $tool none $prog $case_dir $LOGS/$sw.sanitizer_${tool}_all_kernels.log; done
for tool in synccheck initcheck; do san $tool kns=fused_attention_bwd $prog $case_dir $LOGS/$sw.sanitizer_$tool.log; done
rm -f /tmp/$USER/c2san_*_out*
echo "## done"
