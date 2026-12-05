# experiment X2b, slice 2 (gap r01-g2, decode attention): X2 on the 20 decode and paged training workloads of r01 that
# X2 (step 088, 8 workloads) and X2b slice 1 (step 088c, 3 workloads) did not cover: q_len 1 decode, q_len 4 decode and
# paged prefill, which the pass may leave unchanged. Same method as step 088: compile with the existing option
# xla_disable_hlo_passes=dot-strength-reduction (tuning rung 1, no patch), check against the float64 oracle, and time
# against v1 (ABBA, cold and warm) only when the program changed and passed. Training workloads only; the c1 gate has
# finished (steps 091, 092), so nothing else runs on the node.
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
SNAP=$ROOT/snapshots/v1
OUT=rounds/r01/inspect/experiments/x2_no_dot_strength_reduction; mkdir -p $OUT/logs
FL="--exp-flags=xla_disable_hlo_passes=dot-strength-reduction"
for w in v2a_dec_bf16/1x16x4x1x16384x192x0x50x2/normal v2a_dec_bf16/8x32x32x1x4096x96x0x0x16/normal \
         v2a_dec_f16/16x32x32x1x8192x32x0x0x32/normal v2a_dec_f16/1x16x16x1x16384x192x0x0x2/normal \
         v2a_dec_f16/1x16x16x1x16384x96x0x0x2/normal v2a_dec_f16/8x32x32x1x2048x256x0x0x16/normal \
         v2a_paged_f16/2x16x4x1x16384x192x0x0x64/normal \
         v2a_dec_bf16/8x32x32x4x4096x96x1x0x16/normal v2a_dec_f16/1x16x16x4x16384x128x1x0x2/normal \
         v2a_dec_f16/1x16x16x4x16384x192x1x0x2/normal v2a_dec_f16/1x16x16x4x16384x256x1x0x2/normal \
         v2a_dec_f16/1x16x16x4x16384x96x1x0x2/normal v2a_dec_f16/1x16x16x4x32768x32x1x0x2/normal \
         v2a_dec_f16/8x32x32x4x2048x256x1x0x16/normal v2a_dec_f16/8x32x32x4x4096x128x1x0x16/normal \
         v2a_paged_f16/2x32x8x4x16384x96x1x50x64/normal \
         v2a_paged_bf16/4x16x4x512x4096x192x1x0x64/normal v2a_paged_bf16/4x16x8x512x4096x256x1x0x64/normal \
         v2a_paged_bf16/4x16x8x512x4096x256x1x50x64/normal v2a_paged_bf16/4x32x8x512x4096x64x1x0x64/normal; do
  safe=$(echo $w | sed 's|/|__|g'); LOG=$OUT/logs/$safe.log
  args=(--side v1=$SNAP --side exp=$SNAP "$FL")
  $PY tools/run_workload.py $w "${args[@]}" --steps check --out $OUT/check >> $LOG 2>&1 < /dev/null; echo "rc=$? (check)" >> $LOG
  st=$($PY -c "
import json, re, sys
try:
    i = json.load(open(sys.argv[1] + '/identity.json')); r = json.load(open(sys.argv[1] + '/run.json'))
    e = r['sides']['exp']; c = e.get('check', {})
    h = open('artifacts/compile/' + e['compile_key'][:32] + '/program/optimized_hlo.txt').read()
    kinds = {k: len(re.findall(p, h)) for k, p in (('gemm_fusion', r'kind=kCustom, calls=%gemm_fusion'), ('cublas', r'__cublas'),
             ('input_reduce', r'kind=kInput'), ('dot', r' dot\('))}
    print(int(bool(i.get('exp_changed_vs_v1'))), int(bool(c.get('passed'))), 'compile_rc', e.get('compile_rc'), kinds,
          json.dumps((c.get('check') or {}).get('max_ratio_to_bound')))
except Exception as ex:
    print('x', 'x', repr(ex)[:200])
" $OUT/check/$safe 2>/dev/null)
  echo "--- $w: changed, passed: $st"
  case "$st" in "1 1 "*) $PY tools/run_workload.py $w "${args[@]}" --steps check,time --out $OUT >> $LOG 2>&1 < /dev/null; echo "rc=$? (time)" >> $LOG ;; *) grep -a -i "error\|exceed\|failed" $LOG | tail -3 | cut -c1-300 ;; esac
done
