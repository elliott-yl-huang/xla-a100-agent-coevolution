# v2 node step: end-to-end smoke test of the batch-4 dense GEMM families on small shapes (NOT round data): case + float64 oracle,
# XLA v3 export/compile/check, every CUTLASS unit and example side of the family (a side that refuses the problem is recorded,
# not timed) and the vendor reference (torch's cuBLAS; torch._int_mm for s8), through tools/pair.py run. Written 2026-11-30 at
# r04's intake, so that a wrapper or contract defect can still change the round's shapes before the manifest is frozen.
#   MODE=check (default): scaled kinds, which pair.py checks against the oracle on every side and does not time (fast); the shapes
#     give every unit at least one problem it takes: each unit's own layout flags, multiples of the tutorial's 128 x 128 x 64
#     tile, of 32 for the interleaved int8 unit, example 19's fixed 27 x 31 x 17, both grouped schedules' layouts
#   MODE=check2: the families the 2026-11-30 03:59Z fixes touch, again (scaled kinds)
#   MODE=check3: the f32 smoke workloads once more, after their cached XLA and vendor checks of the old rule were moved aside
#     (artifacts/checks/<wid> is keyed by the side's identity, not by the check rule)
#   MODE=timed: four normal kinds (ABBA timing of every passing side): a plain, an int8, a grouped and a two-output family
# Guarded on CUDA 12.8's ptxas (the c302-004 lesson, rounds/r03 ledger harness_mistake 2026-11-29T20:06Z).
export CUDA_VISIBLE_DEVICES=0 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds CUDA_HOME=/opt/apps/cuda/12.8
module load cuda/12.8 >/dev/null 2>&1
p=$(command -v ptxas)
[ "$p" = /opt/apps/cuda/12.8/bin/ptxas ] || { echo "ptxas on PATH is '$p', not CUDA 12.8's: refusing to compile on $(hostname)"; exit 7; }
PY=$ROOT/venvs/xla/bin/python
MPY=$ROOT/venvs/main/bin/python
MODE=${MODE:-check}
OUT=$ROOT/validation/v2_smoke_gemm_$MODE/pairing; mkdir -p $OUT/logs
[ -f $ROOT/snapshots/v3/lib/xla_cuda_plugin.so ] || { echo "no v3 snapshot"; exit 2; }
echo "## families and sides registered"
$MPY -I -c "import sys; sys.path.insert(0,'tools'); from harness import workloads as W, references as R, shapes as S; v=[k for k in W.FAMILIES if k.startswith('v2e')]; print(v); print({k: sorted(R.SIDES[k]) for k in v}); print([k for k in S.GEN if k.startswith('v2e')])"
S=256x256
if [ "$MODE" = check3 ]; then   # the f32 smoke workloads again, after their cached checks (old rule) were moved aside
  W=(v2e_gemm_f32/128x${S}x0x0x1/scaled v2e_gemm_f32/128x${S}x1x0x1/scaled v2e_gemm_f32/128x${S}x0x0x0/scaled
     v2e_gemm_f32/128x${S}x0x1x1/scaled v2e_grouped_f32/4x128x${S}x1x1x0/scaled)
elif [ "$MODE" = check2 ]; then   # after the 03:59Z fixes: f32 rule, broadcast unit call, interleaved B reorder
  W=(v2e_gemm_f32/128x${S}x0x0x1/scaled v2e_gemm_f32/128x${S}x1x0x1/scaled v2e_gemm_f32/128x${S}x0x0x0/scaled
     v2e_gemm_f32/128x${S}x0x1x1/scaled v2e_grouped_f32/4x128x${S}x1x1x0/scaled
     v2e_gemm_bias_gelu_f16/128x${S}x1x1x1/scaled v2e_gemm_bias_gelu_f16/96x${S}x1x1x1/scaled
     v2e_gemm_s8/128x${S}x1x0x1x12/scaled v2e_gemm_s8/96x${S}x1x0x1x12/scaled)
elif [ "$MODE" = check ]; then
  W=(v2e_gemm_f16/128x${S}x1x0x1/scaled v2e_gemm_f16/128x${S}x0x1x1/scaled v2e_gemm_f16/${S}x256x1x1x1/scaled
     v2e_gemm_f16/${S}x256x1x0x0/scaled
     v2e_gemm_f16f32/128x${S}x1x0x1/scaled v2e_gemm_f16f32/128x${S}x1x1x0/scaled
     v2e_gemm_bf16/128x${S}x1x1x1/scaled v2e_gemm_bf16f32/128x${S}x0x0x1/scaled
     v2e_gemm_f32/128x${S}x0x0x1/scaled v2e_gemm_f32/128x${S}x1x0x1/scaled v2e_gemm_f32/128x${S}x0x0x0/scaled
     v2e_gemm_f32/128x${S}x0x1x1/scaled
     v2e_gemm_f64/128x${S}x0x1x1/scaled v2e_gemm_f64/27x31x17x1x0x1/scaled
     v2e_gemm_s8s32/128x${S}x1x0x0/scaled v2e_gemm_s8f16/128x${S}x1x0x1/scaled v2e_gemm_s8/128x${S}x1x0x1x12/scaled
     v2e_grouped_f16/4x128x${S}x1x0x1/scaled v2e_grouped_f16/4x128x${S}x0x0x0/scaled
     v2e_grouped_f32/4x128x${S}x1x1x0/scaled v2e_grouped_f64/4x128x${S}x1x1x0/scaled
     v2e_gemm_bias_gelu_f16/128x${S}x1x1x1/scaled v2e_gemm_kreduce_bf16/128x${S}x0x1x0/scaled
     v2e_gemm_bias_res2_f16/${S}x256x1x1x1/scaled)
else
  W=(v2e_gemm_f16/${S}x256x1x0x1/normal v2e_gemm_s8s32/128x${S}x1x0x0/normal v2e_grouped_f16/4x128x${S}x1x0x1/normal
     v2e_gemm_bias_gelu_f16/128x${S}x1x1x1/normal)
fi
# SHARD=k/n runs every n-th workload of the list from index k (pair.py run writes per-workload records only)
SHARD=${SHARD:-0/1}; K=${SHARD%/*}; N=${SHARD#*/}
echo "mode $MODE, shard $SHARD of ${#W[@]} workloads, ptxas $p"
for i in "${!W[@]}"; do
  [ $((i % N)) -eq $K ] || continue; w=${W[$i]}
  echo "--- $w"; LOG=$OUT/logs/$(echo $w | tr / _).log
  $PY tools/pair.py run $w --xla $ROOT/snapshots/v3 --out $OUT >> $LOG 2>&1 < /dev/null; echo "rc=$?" >> $LOG
  grep -a -v "^rc=" $LOG | tail -1 | cut -c1-3000
done
echo "## done"
