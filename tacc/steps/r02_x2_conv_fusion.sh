# v2 node step, round r02 S2-S4 (written 2026-11-28; training workloads only, no evaluation data). Triage experiment CF
# with the exp side of tools/run_workload.py: xla_gpu_experimental_enable_conv_fusion=true (xla.proto field 455:
# ConvKindAssignment + ConvFusionRewriter, convolutions as cuDNN graph-API fusions). The f16->f32 conv families run a
# separate convert kernel after cuDNN's f16 output (21-43% of XLA's time on v2c_dgrad2d_f16f32); the CUTLASS units
# write f32 from their accumulators. ConvFusionRewriter (conv_fusion_rewriter.cc, IsConvFusionOutputsValid) rejects an
# upcast convert at a fusion output, so the convert is expected to stay; the run measures what the option does change
# (fusion of other ops, the layout constraints of AddBackendConstraintsToConvolution on the 3-D convolutions).
# Checked, then timed against v1 (normal kind) when the program changes and passes.
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
V1=$ROOT/snapshots/v1; V2=$ROOT/snapshots/v2
[ -f $V1/lib/xla_cuda_plugin.so ] && [ -f $V2/lib/xla_cuda_plugin.so ] || { echo "a snapshot is missing"; exit 2; }
X=rounds/r02/inspect/experiments

run_exp() {
  local name=$1 w=$2 dotime=$3; shift 3
  local out=$X/$name safe=$(echo $w | sed 's|/|__|g') kind=${w##*/}
  mkdir -p $out/logs; local LOG=$out/logs/$safe.log t0=$(date +%s)
  $PY tools/run_workload.py $w --side v1=$V1 --side exp=$V2 "$@" --steps check --out $out >> $LOG 2>&1 < /dev/null; echo "rc=$? (check)" >> $LOG
  local st=$($PY -I tacc/steps/exp_summary.py $out $w)
  if [ "$dotime" = 1 ] && [ "$kind" = normal ] && echo "$st" | grep -q "exp: rc=0 passed=True" && echo "$st" | grep -q "exp_changed_vs_v1=True"; then
    $PY tools/run_workload.py $w --side v1=$V1 --side exp=$V2 "$@" --steps check,time --out $out >> $LOG 2>&1 < /dev/null; echo "rc=$? (time)" >> $LOG
    st=$($PY -I tacc/steps/exp_summary.py $out $w)
  fi
  echo "--- [$name] $w (wall_s=$(( $(date +%s) - t0 ))): $st"
}

echo "## CF: xla_gpu_experimental_enable_conv_fusion=true"
for w in v2c_dgrad2d_f16f32/32x28x28x256x256x3x3x2x1/normal v2c_dgrad2d_f16f32/32x56x56x128x256x3x3x2x1/normal \
         v2c_dgrad2d_f16f32/32x56x56x64x128x1x1x2x0/normal v2c_dgrad2d_f16f32/32x56x56x64x64x3x3x1x1/normal \
         v2c_dgrad2d_f16f32/32x56x56x128x256x3x3x2x1/scaled \
         v2c_dgrad3d_f16f32/4x16x28x28x64x64x3x3x3x1x1/normal v2c_wgrad2d_f16f32/32x56x56x128x128x3x3x2x1/normal; do
  run_exp cf_conv_fusion $w 1 "--exp-flags=xla_gpu_experimental_enable_conv_fusion=true"
done
echo "## done"
