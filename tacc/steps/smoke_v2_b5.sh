# v2 node step: end-to-end smoke test of the batch-5 families on small shapes (NOT round data): case + float64 oracle, XLA v4
# export/compile/check, every CUTLASS unit and example side of the family (a side that refuses the problem is recorded, not
# timed) and the vendor references (torch's cuBLAS / cuDNN; torch._int_mm for the int8 GEMMs; torch's 2:4 sparse matmul),
# through tools/pair.py run. Written 2026-12-01 at r05's intake (copy of tacc/steps/smoke_v2_gemm.sh), so that a wrapper or
# contract defect can still change the round's shapes before the manifest is frozen.
#   MODE=check (default): scaled kinds, which pair.py checks against the oracle on every side and does not time (fast); the shapes
#     give every unit at least one problem it takes: each unit's own layout flags, integer side and signedness, conjugations,
#     side and fill mode; the fused pairs' tile-tied widths (N0 64, N1 128 or 256); the gather convolution's static shape
#   MODE=timed: four normal kinds (ABBA timing of every passing side): a mixed-input GEMM, a sparse GEMM, a fused pair, a SYRK
#   MODE=check2 (2026-12-01, after the first smoke): the cases the fixes touch, on new shapes (so that no cached case or check of
#     the first run is reused): u8 inputs and complex dtypes (the harness's dtype tables), the planar complex unit (the adapter's
#     transposed view), the int8 fused pairs (C1 as a full matrix), the torch sides of the shape-free modules (fused fp16 pair,
#     gather convolution); and the two int8 workloads shard s0 did not reach (its node job ended at its time limit)
#   MODE=check3 (2026-12-02, after check2): the complex experts (their outputs' NaN fill) and the planar complex unit (zero-filled
#     outputs: its epilogue reads C at beta 0), on new shapes
#   MODE=check4 (2026-12-02, after check3): the planar complex unit with fp32 D planes converted to the contract's fp16 inside the
#     timed call (check3 showed the zero-fill diagnosis wrong: the unit's epilogue writes fp32), on a new scaled shape (checked)
#     and a normal one (checked and timed, so that the conversion runs in the timed path too); before r05's complex pairing step
# Guarded on CUDA 12.8's ptxas (the c302-004 lesson, rounds/r03 ledger harness_mistake 2026-11-29T20:06Z).
export CUDA_VISIBLE_DEVICES=0 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds CUDA_HOME=/opt/apps/cuda/12.8
module load cuda/12.8 >/dev/null 2>&1
p=$(command -v ptxas)
[ "$p" = /opt/apps/cuda/12.8/bin/ptxas ] || { echo "ptxas on PATH is '$p', not CUDA 12.8's: refusing to compile on $(hostname)"; exit 7; }
PY=$ROOT/venvs/xla/bin/python
MPY=$ROOT/venvs/main/bin/python
MODE=${MODE:-check}
OUT=$ROOT/validation/v2_smoke_b5_$MODE/pairing; mkdir -p $OUT/logs
[ -f $ROOT/snapshots/v4/lib/xla_cuda_plugin.so ] || { echo "no v4 snapshot"; exit 2; }
echo "## families and sides registered"
$MPY -I -c "import sys; sys.path.insert(0,'tools'); from harness import workloads as W, references as R, shapes as S; v=[k for k in W.FAMILIES if k.startswith('v2f')]; print(v); print({k: sorted(R.SIDES[k]) for k in v}); print([k for k in S.GEN if k.startswith('v2f')])"
S=256x256
if [ "$MODE" = check4 ]; then   # 2026-12-02: the planar unit's fp32 planes, converted to fp16 in the timed call
  W=(v2f_cgemm_planar_f16/128x256x448x1x0x1x1x1/scaled v2f_cgemm_planar_f16/1024x1024x1024x1x0x1x1x1/normal)
elif [ "$MODE" = check3 ]; then   # 2026-12-02: the complex experts' output fill and the planar unit's zero-filled outputs
  W=(v2f_cgemm_c64/128x256x384x1x0x1x0x0/scaled v2f_cgemm_c64/128x256x384x0x1x1x0x0/scaled
     v2f_cgemm_c128/128x256x384x1x1x0x1x0/scaled v2f_cgemm_planar_f16/128x256x384x1x0x1x1x1/scaled)
elif [ "$MODE" = check2 ]; then
  W=(v2f_mixed_bf16/128x256x512x1x0x1x0x0/scaled v2f_mixed_bf16/128x256x512x1x0x1x1x0/scaled
     v2f_mixed_f16/128x256x512x1x0x1x0x0/scaled v2f_mixed_f16/128x256x512x1x0x1x1x0/scaled
     v2f_cgemm_c64/128x256x512x1x0x1x0x0/scaled v2f_cgemm_c64/128x256x512x0x1x1x0x0/scaled
     v2f_cgemm_c128/128x256x512x1x1x0x1x0/scaled v2f_cgemm_planar_f16/128x256x512x1x0x1x1x1/scaled
     v2f_b2b_gemm_f16/2048x576x64x128/scaled v2f_b2b_gemm_f16/2048x576x64x256/scaled
     v2f_b2b_gemm_s8/2048x576x64x128x12x9/scaled v2f_b2b_gemm_s8/2048x576x64x256x12x9/scaled
     v2f_b2b2d_s8/2x28x28x64x64x128x12x9/scaled v2f_b2b2d_s8/2x28x28x64x64x256x12x9/scaled
     v2f_gather_conv3d_f32/128x6x4x4x64x128x3x3x3/scaled v2f_mixed_bf16/128x256x512x1x0x1x1x1/scaled)
elif [ "$MODE" = check ]; then
  W=(v2f_mixed_bf16/128x${S}x1x0x1x0x1/scaled v2f_mixed_bf16/128x${S}x1x0x1x1x1/scaled v2f_mixed_bf16/128x${S}x1x0x1x1x0/scaled
     v2f_mixed_bf16/128x${S}x1x0x1x0x0/scaled v2f_mixed_bf16f32/128x${S}x1x0x1x1x1/scaled v2f_mixed_bf16f32/128x${S}x1x0x1x0x1/scaled
     v2f_mixed_f16/128x${S}x1x0x1x1x1/scaled v2f_mixed_f16/128x${S}x1x0x1x1x0/scaled v2f_mixed_f16/128x${S}x1x0x1x0x1/scaled
     v2f_mixed_f16/128x${S}x1x0x1x0x0/scaled
     v2f_sparse_f16/128x${S}x0x0x1/scaled v2f_sparse_f16f32/128x${S}x0x1x1/scaled v2f_sparse_f16f32/128x${S}x1x0x1/scaled
     v2f_sparse_f32/128x${S}x1x0x1/scaled v2f_sparse_s8s32/128x${S}x1x0x1/scaled
     v2f_ell_f16/128x${S}x1x0x0x64x16/scaled
     v2f_cgemm_c64/128x${S}x1x0x1x0x0/scaled v2f_cgemm_c64/128x${S}x0x1x1x0x0/scaled v2f_cgemm_c128/128x${S}x1x1x0x1x0/scaled
     v2f_cgemm_planar_f16/128x${S}x1x0x1x1x1/scaled
     v2f_syrk_f32/256x128x0x1x1/scaled v2f_syrk_f64/128x128x0x0x1/scaled
     v2f_symm_f32/256x128x0x0x0x0x0/scaled v2f_symm_f32/128x256x1x1x0x0x0/scaled
     v2f_trmm_f32/256x128x1x1x0x0x1x1/scaled v2f_trmm_f32/256x128x0x0x0x0x1x1/scaled v2f_trmm_f64/128x128x1x1x0x0x0x0/scaled
     v2f_b2b_gemm_f16/1024x576x64x128/scaled v2f_b2b_gemm_f16/1024x576x64x256/scaled
     v2f_b2b_grouped_f16/4x256x512x64x128/scaled
     v2f_b2b_gemm_s8/1024x576x64x128x12x9/scaled v2f_b2b_gemm_s8/1024x576x64x256x12x9/scaled
     v2f_b2b2d_s8/2x14x14x64x64x128x12x9/scaled v2f_b2b2d_s8/2x14x14x64x64x256x12x9/scaled
     v2f_gather_conv3d_f32/64x6x4x4x64x128x3x3x3/scaled)
else
  W=(v2f_mixed_bf16/1024x1024x1024x1x0x1x1x1/normal v2f_sparse_f16f32/1024x1024x1024x0x1x1/normal
     v2f_b2b_gemm_f16/4096x576x64x128/normal v2f_syrk_f32/1024x1024x0x1x1/normal)
fi
# SHARD=k/n runs every n-th workload of the list from index k (pair.py run writes per-workload records only)
SHARD=${SHARD:-0/1}; K=${SHARD%/*}; N=${SHARD#*/}
echo "mode $MODE, shard $SHARD of ${#W[@]} workloads, ptxas $p"
for i in "${!W[@]}"; do
  [ $((i % N)) -eq $K ] || continue; w=${W[$i]}
  echo "--- $w"; LOG=$OUT/logs/$(echo $w | tr / _).log
  $PY tools/pair.py run $w --xla $ROOT/snapshots/v4 --out $OUT >> $LOG 2>&1 < /dev/null; echo "rc=$?" >> $LOG
  grep -a -v "^rc=" $LOG | tail -1 | cut -c1-3000
done
echo "## done"
