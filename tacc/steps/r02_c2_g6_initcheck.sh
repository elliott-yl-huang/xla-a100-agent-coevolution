# v2 node step, round r02 S7 of candidate c2 (written 2026-11-28): resolve the initcheck finding of step 134. There,
# with --kernel-name kns=fused_attention_bwd, initcheck reported a host cudaMemcpy reading uninitialized device memory
# on the two grouped-query development shapes, of exactly the size of the reduced dK/dV outputs (768,000 B for
# 2x8x2x1000x96, 512,000 B for 2x8x2x1000x64), and nothing on the head-size-96 training workload without groups.
# Hypothesis: the group sum that writes those buffers is an XLA reduce kernel outside the filter, whose stores initcheck
# does not track. Test: initcheck with no kernel filter (every kernel instrumented) on the same two programs and on the
# grouped-query training workload v2b_bwd_f16/2x32x8x2048x64x1x0/normal (also with the filter, for the comparison).
# A clean unfiltered run means the report came from the filter; a device-side uninitialized read in any kernel, or the
# same host report, means a real gap. Training and development-only shapes; c2 is frozen.
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
CAND=$ROOT/snapshots/r02-c2
SAN=$CUDA_HOME/bin/compute-sanitizer
S6=rounds/r02/candidates/c2/s6_dev; OUT=rounds/r02/candidates/c2/g6_extra; LOGS=$OUT/logs
mkdir -p $LOGS /tmp/$USER
prog_of() {
  $PY -I -c "
import json, sys
r = json.load(open(sys.argv[1] + '/run.json'))
print('artifacts/compile/' + r['sides']['cand']['compile_key'][:32] + '/program', r['case_dir'])
" $1
}
for spec in v2b_bwd_f16/2x8x2x1000x96x1x0/normal:$OUT/runs v2b_bwd_f16/2x8x2x1000x64x1x0/normal:$S6/runs \
            v2b_bwd_f16/2x32x8x2048x64x1x0/normal:$S6/runs; do
  w=${spec%%:*}; d=${spec#*:}/$(echo $w | sed 's|/|__|g'); sw=$(echo $w | sed 's|/|__|g')
  [ -f $d/run.json ] || { echo "--- $w: no check record"; continue; }
  read prog case_dir <<< $(prog_of $d)
  echo "--- $w: $prog"
  for flt in none kns=fused_attention_bwd; do
    [ $flt != none ] && [ $w != v2b_bwd_f16/2x32x8x2048x64x1x0/normal ] && continue
    f=""; [ $flt = none ] || f="--kernel-name $flt"
    slog=$LOGS/$sw.sanitizer_initcheck_$( [ $flt = none ] && echo all_kernels || echo bwd_kernels ).log
    XLA_SIDE_PLUGIN=$CAND/lib/xla_cuda_plugin.so JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
      timeout 3000 $SAN --tool initcheck $f --print-limit 50 \
      $PY -I tools/harness/xla_side.py run $prog $case_dir /tmp/$USER/c2init_out > $slog 2>&1 < /dev/null
    echo "    initcheck (filter $flt) rc=$? | $(grep -a "ERROR SUMMARY" $slog | tr '\n' ' ') | host-API reports $(grep -ac "Host API memory access error" $slog), device-side uninitialized reads $(grep -ac "Uninitialized __global__ memory read" $slog)"
    grep -a "Uninitialized\|by thread\|in kernel\|Saved host backtrace\|Kernel\b" $slog | head -6 | cut -c1-200 | sed 's/^/      /'
  done
done
rm -f /tmp/$USER/c2init_out*
echo "## done"
