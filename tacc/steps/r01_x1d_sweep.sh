# v2 node step, round r01 S2-S4: experiment X1d, the X1b template with the untested entries of the head-size <= 128 table (8 warps for non-causal d96/128; 128-row key tiles for d64)
# (X1b's 64x64 / 4 warps / 2 stages was 0.57x and 1.01x of v1 there) and with the hardware tanh approximation for
# softcap. Each variant: oracle check, then ABBA timing against v1 (tools/run_workload.py --exp-input). Training only.
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
SNAP=$ROOT/snapshots/v1
IN=rounds/r01/inspect/experiments/inputs/x1_fused_attention
OUT0=rounds/r01/inspect/experiments/x1d_sweep
W1=v2a_prefill_f16/2x16x16x2048x192x0x0/normal; W2=v2a_prefill_f16/2x16x8x2048x256x1x50/normal; W3=v2a_prefill_f16/4x32x8x2048x96x1x50/normal
W4=v2a_prefill_f16/4x32x8x2048x96x0x0/normal; W5=v2a_prefill_f16/4x32x8x2048x64x1x0/normal
RUNS="c128_64_4_2:$W4 c128_64_8_2:$W4 c64_64_4_2:$W4 c128_128_4_2:$W5 c128_128_8_2:$W5"
for r in $RUNS; do
  v=${r%%:*}; w=${r#*:}
  safe=$(echo $w | sed 's|/|__|g'); f=$IN/$safe.$v.x1b.mlir; OUT=$OUT0/$v; mkdir -p $OUT/logs; LOG=$OUT/logs/$safe.log
  [ -f $f ] || { echo "--- $v $w: no module"; continue; }
  args=(--side v1=$SNAP --side exp=$SNAP --exp-input $f)
  $PY tools/run_workload.py $w "${args[@]}" --steps check --out $OUT/check >> $LOG 2>&1 < /dev/null; echo "rc=$? (check)" >> $LOG
  st=$($PY -c "
import json, sys
try:
    i = json.load(open(sys.argv[1] + '/identity.json')); r = json.load(open(sys.argv[1] + '/run.json'))
    e = r['sides']['exp']; c = e.get('check', {})
    print(int(bool(i.get('exp_changed_vs_v1'))), int(bool(c.get('passed'))), 'compile_rc', e.get('compile_rc'), json.dumps(c.get('check', c))[:200])
except Exception as ex:
    print('x', 'x', repr(ex)[:200])
" $OUT/check/$safe 2>/dev/null)
  echo "--- $v $w: changed, passed: $st"
  case "$st" in "1 1 "*) $PY tools/run_workload.py $w "${args[@]}" --steps check,time --out $OUT >> $LOG 2>&1 < /dev/null; echo "rc=$? (time)" >> $LOG ;; *) grep -a -i "error\|exceed\|failed" $LOG | tail -3 | cut -c1-300 ;; esac
done
