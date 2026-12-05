# v2 node step, round r02 S2-S4 (written 2026-11-28; training workloads only). Timing pass of the knob experiments L3D
# (xla_gpu_force_conv_nhwc=true) and CF (xla_gpu_experimental_enable_conv_fusion=true). Steps 120 and 121 checked these
# workloads, but their timing pass reused the check pass's output directory and tools/run_workload.py does nothing there
# ("run.json exists"); harness misuse by the agent, recorded in the ledger. This step times, in a new directory
# <experiment>_t, every normal-kind workload whose check run (in <experiment>/) shows a changed program that passed.
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
V1=$ROOT/snapshots/v1; V2=$ROOT/snapshots/v2
[ -f $V1/lib/xla_cuda_plugin.so ] && [ -f $V2/lib/xla_cuda_plugin.so ] || { echo "a snapshot is missing"; exit 2; }
X=rounds/r02/inspect/experiments
# the check runs of L3D are written by step 120: wait for it (at most 90 min) if another node still runs it
for n in $(seq 180); do [ -f $ROOT/node_queue/done/120_r02_x1_g4_nhwc.rc ] && break; sleep 30; done
[ -f $ROOT/node_queue/done/120_r02_x1_g4_nhwc.rc ] || { echo "step 120 not done after 90 min"; exit 5; }

time_exp() {  # NAME WID FLAGS
  local name=$1 w=$2 flags=$3
  local safe=$(echo $w | sed 's|/|__|g') out=$X/${1}_t
  mkdir -p $out/logs; local LOG=$out/logs/$safe.log t0=$(date +%s)
  local st=$($PY -I tacc/steps/exp_summary.py $X/$name $w)
  if ! echo "$st" | grep -q "exp: rc=0 passed=True" || ! echo "$st" | grep -q "exp_changed_vs_v1=True"; then
    echo "--- [${name}_t] $w: not timed (check run: $st)"; return
  fi
  $PY tools/run_workload.py $w --side v1=$V1 --side exp=$V2 "--exp-flags=$flags" --steps check,time --out $out >> $LOG 2>&1 < /dev/null; echo "rc=$? (time)" >> $LOG
  echo "--- [${name}_t] $w (wall_s=$(( $(date +%s) - t0 ))): $($PY -I tacc/steps/exp_summary.py $out $w)"
}

echo "## L3D timing: xla_gpu_force_conv_nhwc=true"
for w in v2c_dgrad3d_f16f32/4x16x28x28x64x64x3x3x3x1x1/normal v2c_wgrad3d_f16f32/4x16x28x28x64x128x3x3x3x1x1/normal \
         v2c_dgrad3d_f32/2x16x28x28x32x64x3x3x3x2x1/normal v2c_dgrad3d_f32/4x16x28x28x64x64x3x3x3x1x1/normal \
         v2c_wgrad3d_f32/2x8x28x28x64x64x3x3x3x1x1/normal v2c_wgrad3d_f32/4x16x28x28x64x64x3x3x3x1x1/normal \
         v2c_dgrad2d_f32/16x56x56x64x64x3x3x1x1/normal v2c_dgrad2d_f16/16x56x56x128x128x3x3x1x1/normal; do
  time_exp l3d_force_nhwc $w xla_gpu_force_conv_nhwc=true
done
echo "## CF timing: xla_gpu_experimental_enable_conv_fusion=true"
for w in v2c_dgrad2d_f16f32/32x28x28x256x256x3x3x2x1/normal v2c_dgrad2d_f16f32/32x56x56x128x256x3x3x2x1/normal \
         v2c_dgrad2d_f16f32/32x56x56x64x128x1x1x2x0/normal v2c_dgrad2d_f16f32/32x56x56x64x64x3x3x1x1/normal \
         v2c_dgrad3d_f16f32/4x16x28x28x64x64x3x3x3x1x1/normal v2c_wgrad2d_f16f32/32x56x56x128x128x3x3x2x1/normal; do
  time_exp cf_conv_fusion $w xla_gpu_experimental_enable_conv_fusion=true
done
echo "## done"
