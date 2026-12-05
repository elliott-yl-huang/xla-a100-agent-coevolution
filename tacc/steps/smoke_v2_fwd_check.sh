# v2 node step: correctness-only smoke test of the batch-3 convolution forward families on small shapes (NOT round data),
# written 2026-11-29 beside tacc/steps/smoke_v2_fwd.sh, whose pair.py runs time every side that passes (about 10 to 20 minutes a
# shape). Every workload here is of the scaled kind, which tools/pair.py checks against the float64 oracle on every side and does
# not time ("correctness-only kind"), so a wrapper or contract defect shows within minutes. No workload id is shared with
# smoke_v2_fwd.sh's list (it may run at the same time on another node; cases, exports and compiles are shared under locks).
# Order: the alignN units' corrected path first (C a multiple of 4 or 2 but not of 8, K a multiple of 8: the first smoke showed
# K0282-K0284 refusing K 60, their epilogues store 8 elements per access), then one shape per entry kind (broadcast, residual,
# grouped single and multiple, transposed, 3-D, examples), then the plain and stem cases.
export CUDA_VISIBLE_DEVICES=0 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds CUDA_HOME=/opt/apps/cuda/12.8
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
OUT=$ROOT/validation/v2_smoke_fwd/pairing; mkdir -p $OUT/logs
[ -f $ROOT/snapshots/v3/lib/xla_cuda_plugin.so ] || { echo "no v3 snapshot"; exit 2; }
W=(v2d_fprop2d_f16/4x14x14x60x64x3x3x1x1x0/scaled
   v2d_fprop2d_f16/4x14x14x62x64x3x3x2x1x0/scaled
   v2d_fprop2d_f32/4x14x14x62x64x3x3x1x1x0/scaled
   v2d_fprop2d_f32/4x14x14x32x32x3x3x1x1x1/scaled
   v2d_deconv2d_f32/4x14x14x32x32x3x3x1x1x2/scaled
   v2d_group2d_f16/2x14x14x256x256x3x3x1x1x2/scaled
   v2d_group2d_f16/2x14x14x128x128x3x3x1x1x4/scaled
   v2d_fprop3d_f32/1x4x8x8x32x32x3x3x3x1x1x2/scaled
   v2d_b2b2d_f16/2x14x14x64x64x128/scaled
   v2d_ssr_fprop2d_f16/2x14x14x32x32x3x3x1x1/scaled
   v2d_group2d_f16f32/2x14x14x128x128x3x3x1x1x2/scaled
   v2d_depthwise2d_f16/2x16x16x64x3x3x1x1/scaled
   v2d_deconv2d_f32/4x14x14x32x32x3x3x1x1x1/scaled
   v2d_deconv2d_f32/4x14x14x32x32x3x3x1x1x0/scaled
   v2d_fprop2d_f16f32/4x14x14x64x64x3x3x1x1x0/scaled
   v2d_fprop2d_f32/4x14x14x64x64x3x3x1x1x0/scaled
   v2d_fprop3d_f32/1x4x8x8x32x32x3x3x3x1x1x0/scaled
   v2d_fprop3d_f16f32/1x4x8x8x32x32x3x3x3x1x1x0/scaled
   v2d_ssr_fprop3d_f16/1x4x8x8x32x32x3x3x3x1x1/scaled
   v2d_fprop2d_f16/4x14x14x64x64x3x3x1x1x0/scaled
   v2d_fprop2d_f16/4x14x14x128x64x1x1x1x0x0/scaled
   v2d_fprop2d_f16/2x32x32x4x32x7x7x2x3x0/scaled)
echo "${#W[@]} correctness-only workloads"
for w in "${W[@]}"; do
  echo "--- $w"; LOG=$OUT/logs/$(echo $w | tr / _).log
  t0=$(date +%s)
  $PY tools/pair.py run $w --xla $ROOT/snapshots/v3 --out $OUT >> $LOG 2>&1 < /dev/null; echo "rc=$?" >> $LOG
  grep -a -v "^rc=" $LOG | tail -1 | cut -c1-3000; echo "wall_s=$(( $(date +%s) - t0 ))"
done
echo "## done"
