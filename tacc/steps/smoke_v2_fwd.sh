# v2 node step: end-to-end smoke test of the batch-3 convolution forward families on small shapes (NOT round data): case +
# float64 oracle, XLA v3 export/compile/check, every CUTLASS unit and example side of the family (a side that refuses the problem
# is recorded, not timed) and torch's cuDNN, ABBA timing (tools/pair.py run). The shapes give every unit at least one problem it
# takes: aligned, align4 and align2 channels, few/fixed channel stems (C 1, 2, 4, 8), the three epilogues, 3-D, transposed
# (stride 1 and the strided example), grouped with one and several groups per CTA, depthwise 3x3, both fused two-conv kernels
# (K1 128 and 256), the mainloop-fusion examples. Written 2026-11-29 at r03's intake.
export CUDA_VISIBLE_DEVICES=0 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds CUDA_HOME=/opt/apps/cuda/12.8
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
MPY=$ROOT/venvs/main/bin/python
OUT=$ROOT/validation/v2_smoke_fwd/pairing; mkdir -p $OUT/logs
[ -f $ROOT/snapshots/v3/lib/xla_cuda_plugin.so ] || { echo "no v3 snapshot"; exit 2; }
echo "## families and sides registered"
$MPY -I -c "import sys; sys.path.insert(0,'tools'); from harness import workloads as W, references as R, shapes as S; v=[k for k in W.FAMILIES if k.startswith('v2d') or k.startswith('v2c_ssr')]; print(v); print({k: sorted(R.SIDES[k]) for k in v}); print([k for k in S.GEN if k.startswith('v2d') or k.startswith('v2c_ssr')])"
# SHARD=k/n runs every n-th workload of the list from index k (two node steps in parallel: pair.py run writes per-workload
# records only)
SHARD=${SHARD:-0/1}; K=${SHARD%/*}; N=${SHARD#*/}
W=(v2d_fprop2d_f16/4x14x14x64x64x3x3x1x1x0/normal v2d_fprop2d_f16/4x14x14x60x60x3x3x1x1x0/normal
         v2d_fprop2d_f16/4x14x14x62x62x3x3x2x1x0/scaled v2d_fprop2d_f16/2x32x32x1x32x7x7x2x3x0/normal
         v2d_fprop2d_f16/2x32x32x2x32x7x7x2x3x0/normal v2d_fprop2d_f16/2x32x32x4x32x7x7x2x3x0/normal
         v2d_fprop2d_f16/2x32x32x8x32x7x7x2x3x0/normal
         v2d_fprop2d_f16f32/4x14x14x64x64x3x3x1x1x0/normal v2d_fprop2d_f16f32/4x14x14x64x64x3x3x1x1x1/scaled
         v2d_fprop2d_f32/4x14x14x64x64x3x3x1x1x0/normal v2d_fprop2d_f32/4x14x14x62x62x3x3x1x1x0/normal
         v2d_fprop2d_f32/4x14x14x32x32x3x3x1x1x1/normal v2d_fprop2d_f32/4x14x14x32x32x3x3x1x1x2/scaled
         v2d_fprop3d_f16f32/1x4x8x8x32x32x3x3x3x1x1x0/normal v2d_fprop3d_f32/1x4x8x8x32x32x3x3x3x1x1x0/normal
         v2d_fprop3d_f32/1x4x8x8x32x32x3x3x3x1x1x2/normal
         v2d_deconv2d_f32/4x14x14x32x32x3x3x1x1x0/normal v2d_deconv2d_f32/4x14x14x32x32x3x3x1x1x1/normal
         v2d_deconv2d_f32/4x14x14x32x32x3x3x1x1x2/normal v2d_deconv2d_f16/4x28x28x32x64x3x3x2x1x0/scaled
         v2d_group2d_f16/2x14x14x256x256x3x3x1x1x2/normal v2d_group2d_f16/2x14x14x128x128x3x3x1x1x2/normal
         v2d_group2d_f16/2x14x14x128x128x3x3x1x1x4/normal v2d_group2d_f16/2x14x14x256x256x3x3x1x1x8/normal
         v2d_group2d_f16/2x14x14x128x128x3x3x1x1x8/scaled
         v2d_group2d_f16f32/2x14x14x128x128x3x3x1x1x2/normal v2d_group2d_f16f32/2x14x14x128x128x3x3x1x1x4/normal
         v2d_depthwise2d_f16/2x16x16x64x3x3x1x1/normal
         v2d_b2b2d_f16/2x14x14x64x64x128/normal v2d_b2b2d_f16/2x14x14x64x64x256/scaled
         v2d_ssr_fprop2d_f16/2x14x14x32x32x3x3x1x1/normal v2d_ssr_fprop3d_f16/1x4x8x8x32x32x3x3x3x1x1/normal
         v2c_ssr_wgrad2d_f16/2x14x14x32x32x3x3x1x1/scaled)
echo "shard $SHARD of ${#W[@]} workloads"
for i in "${!W[@]}"; do
  [ $((i % N)) -eq $K ] || continue; w=${W[$i]}
  echo "--- $w"; LOG=$OUT/logs/$(echo $w | tr / _).log
  $PY tools/pair.py run $w --xla $ROOT/snapshots/v3 --out $OUT >> $LOG 2>&1 < /dev/null; echo "rc=$?" >> $LOG
  grep -a -v "^rc=" $LOG | tail -1 | cut -c1-3000
done
echo "## done"
