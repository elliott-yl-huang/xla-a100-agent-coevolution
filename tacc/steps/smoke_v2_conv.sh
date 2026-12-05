# v2 node step: end-to-end smoke test of the batch-2 convolution-gradient families on small shapes (NOT round data):
# case + float64 oracle, XLA v2 export/compile/check, every CUTLASS unit side of the family (a unit that refuses the problem
# is recorded, not timed) and torch's cuDNN, ABBA timing (tools/pair.py run). Stride 1 and 2, a 1x1 strided dgrad (whose
# kernels might leave output pixels unwritten: the NaN-filled output catches it), 2-D and 3-D. Written 2026-11-27 at r02's intake.
export CUDA_VISIBLE_DEVICES=0 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds CUDA_HOME=/opt/apps/cuda/12.8
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
MPY=$ROOT/venvs/main/bin/python
OUT=$ROOT/validation/v2_smoke_conv/pairing; mkdir -p $OUT/logs
[ -f $ROOT/snapshots/v2/lib/xla_cuda_plugin.so ] || { echo "no v2 snapshot"; exit 2; }
echo "## families and sides registered"
$MPY -I -c "import sys; sys.path.insert(0,'tools'); from harness import workloads as W, references as R, shapes as S; v=[k for k in W.FAMILIES if k.startswith('v2c')]; print(v); print({k: sorted(R.SIDES[k]) for k in v}); print([k for k in S.GEN if k.startswith('v2c')])"
for w in v2c_dgrad2d_f16/4x14x14x64x64x3x3x1x1/normal v2c_dgrad2d_f16/4x14x14x64x64x3x3x2x1/normal \
         v2c_dgrad2d_f16f32/4x14x14x64x64x3x3x1x1/normal v2c_dgrad2d_f16f32/4x14x14x64x64x3x3x2x1/normal v2c_dgrad2d_f16f32/4x14x14x64x64x1x1x2x0/normal \
         v2c_dgrad2d_f32/4x14x14x64x64x3x3x1x1/normal v2c_dgrad2d_f32/4x14x14x64x64x3x3x2x1/normal \
         v2c_wgrad2d_f16/4x14x14x64x64x3x3x1x1/normal v2c_wgrad2d_f16f32/4x14x14x64x64x3x3x1x1/scaled v2c_wgrad2d_f32/4x14x14x64x64x3x3x1x1/normal \
         v2c_dgrad3d_f16f32/1x4x8x8x32x32x3x3x3x1x1/normal v2c_dgrad3d_f32/1x4x8x8x32x32x3x3x3x1x1/normal v2c_dgrad3d_f32/1x4x8x8x32x32x3x3x3x2x1/normal \
         v2c_wgrad3d_f16f32/1x4x8x8x32x32x3x3x3x1x1/normal v2c_wgrad3d_f32/1x4x8x8x32x32x3x3x3x1x1/normal; do
  echo "--- $w"; LOG=$OUT/logs/$(echo $w | tr / _).log
  $PY tools/pair.py run $w --xla $ROOT/snapshots/v2 --out $OUT >> $LOG 2>&1 < /dev/null; echo "rc=$?" >> $LOG
  grep -a -v "^rc=" $LOG | tail -1 | cut -c1-3000
done
echo "## done"
