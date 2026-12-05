# v2 node step, round r01 S2-S4: discriminating experiment X1b (hand-written Triton IR template, gen_x1b.py) for the gap "prefill attention materializes the score
# matrix" (rounds/r01/inspect/experiments/inputs/x1_fused_attention/gen_x1.py): the fused form stated explicitly as one
# Triton flash-attention kernel (__gpu$xla.gpu.triton custom call), compiled and run by XLA v1; oracle check, then ABBA
# timing against v1's own program (tools/run_workload.py --exp-input). Training workloads only.
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
SNAP=$ROOT/snapshots/v1
IN=rounds/r01/inspect/experiments/inputs/x1_fused_attention
OUT=rounds/r01/inspect/experiments/x1b_template; mkdir -p $OUT/logs
WIDS=${WIDS:-"v2a_prefill_f16/4x32x8x2048x64x1x0/normal v2a_prefill_f16/16x12x12x1024x64x0x0/normal v2a_prefill_f16/4x32x8x2048x96x1x50/normal v2a_prefill_f16/2x16x16x2048x192x0x0/normal v2a_prefill_f16/2x16x8x2048x256x1x50/normal v2a_prefill_bf16/2x32x8x2048x128x1x0/normal v2a_prefill_bf16/4x32x32x2048x32x1x0/normal v2a_prefill_f16/2x16x16x2048x192x0x0/scaled v2a_prefill_bf16/4x32x32x2048x32x1x0/scaled"}
# modules written by gen_x1b.py on the Mac (string formatting only) and copied here
for w in $WIDS; do
  safe=$(echo $w | sed 's|/|__|g'); kind=${w##*/}
  f=$IN/$safe.x1b.mlir; LOG=$OUT/logs/$safe.log
  [ -f $f ] || { echo "--- $w: no module"; continue; }
  args=(--side v1=$SNAP --side exp=$SNAP --exp-input $f)
  $PY tools/run_workload.py $w "${args[@]}" --steps check --out $OUT/check >> $LOG 2>&1 < /dev/null; echo "rc=$? (check)" >> $LOG
  st=$($PY -c "
import json, sys
try:
    i = json.load(open(sys.argv[1] + '/identity.json')); r = json.load(open(sys.argv[1] + '/run.json'))
    e = r['sides']['exp'].get('check', {})
    print(int(bool(i.get('exp_changed_vs_v1'))), int(bool(e.get('passed'))), json.dumps(e.get('check', e))[:300])
except Exception as ex:
    print('x', 'x', repr(ex)[:200])
" $OUT/check/$safe 2>/dev/null)
  echo "--- $w: program changed, exp passed its check: $st"
  case "$st" in "1 1 "*) [ "$kind" = normal ] && { $PY tools/run_workload.py $w "${args[@]}" --steps check,time --out $OUT >> $LOG 2>&1 < /dev/null; echo "rc=$? (time)" >> $LOG; } ;; esac
  grep -a "ratio\|speedup\|exp_vs_v1\|error" $LOG | tail -3 | cut -c1-400
done
