# v2 node step, round r02 S2-S4 (written 2026-11-28; training workloads only, no evaluation data). Two triage experiments
# with the exp side of tools/run_workload.py (references/TOOLS.md "S2-S4 knob or module experiment"):
#
# G4  Is XLA's G4 failure on v2b_bwd_f16/2x16x16x2048x192x0x0/normal (1.29x the bound; v1 the same) the frontend's f16
#     scale constant? Each module is the exported one with the three multiplies by 1/sqrt(D) (rounded to f16 by jax)
#     done in f32 with the exact constant and rounded once, as torch computes `x * sc` (inputs/g4_exact_scale/
#     gen_exact_scale.py). Check only. Head size 192 (constant 3.5e-4 off), 96 and 32 (1.1e-4), and 64 (exact: control).
#     G4b: the unedited failing workload with xla_gpu_enable_triton_gemm=false (every dot to cuBLAS): does the error
#     depend on the GEMM backend? Check only.
# L3D xla_gpu_force_conv_nhwc=true (xla.proto field 146): layout_assignment.cc:173 gives a rank-5 (3-D) f16/bf16
#     convolution NCHW on Ampere, and cuDNN's tensor-core kernel then runs between transposes (pairing records: 6 layout
#     kernels, 30-43% of XLA's time). Checked, then timed against v1 (normal kind) when the program changes and passes.
#     Counterexamples: the f32 3-D and 2-D families (the knob flips them too; a policy for f16 must not) and a 2-D f16
#     workload that is already NHWC (identity expected).
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
V1=$ROOT/snapshots/v1; V2=$ROOT/snapshots/v2
[ -f $V1/lib/xla_cuda_plugin.so ] && [ -f $V2/lib/xla_cuda_plugin.so ] || { echo "a snapshot is missing"; exit 2; }
X=rounds/r02/inspect/experiments
MLIR=artifacts/mlir/x64_prec-highest_sdpa-ref

# run_exp NAME WID TIME(0|1) ARGS...: check first; time the normal kind when the exp program changed and passed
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

echo "## G4: exact attention scale (check only)"
IN=$X/inputs/g4_exact_scale
for w in v2b_bwd_f16/2x16x16x2048x192x0x0/normal v2b_bwd_f16/2x16x16x2048x192x1x0/normal v2b_bwd_f16/2x16x4x2048x192x0x50/normal \
         v2b_bwd_f16/2x32x32x2048x96x0x0/normal v2b_bwd_f16/2x32x32x2048x32x1x0/normal v2b_bwd_f16/2x32x32x2048x64x1x0/normal; do
  safe=$(echo $w | sed 's|/|__|g'); rest=${w#*/}; shape=${rest%%/*}; fam=${w%%/*}; D=$(echo $shape | cut -dx -f5)
  f=$IN/$safe.exact_scale.mlir
  $PY -I $IN/gen_exact_scale.py $MLIR/$fam/$shape/w.mlir $f $D || { echo "--- [g4_exact_scale] $w: edit failed"; continue; }
  run_exp g4_exact_scale $w 0 --exp-input $f
done
echo "## G4b: every dot to cuBLAS (check only)"
run_exp g4_no_triton_gemm v2b_bwd_f16/2x16x16x2048x192x0x0/normal 0 "--exp-flags=xla_gpu_enable_triton_gemm=false"

echo "## L3D: xla_gpu_force_conv_nhwc=true"
for w in v2c_dgrad3d_f16f32/4x16x28x28x64x64x3x3x3x1x1/normal v2c_dgrad3d_f16f32/4x16x28x28x64x64x3x3x3x1x1/scaled \
         v2c_wgrad3d_f16f32/4x16x28x28x64x128x3x3x3x1x1/normal v2c_wgrad3d_f16f32/4x16x28x28x64x128x3x3x3x1x1/scaled \
         v2c_dgrad3d_f32/2x16x28x28x32x64x3x3x3x2x1/normal v2c_dgrad3d_f32/4x16x28x28x64x64x3x3x3x1x1/normal \
         v2c_wgrad3d_f32/2x8x28x28x64x64x3x3x3x1x1/normal v2c_wgrad3d_f32/4x16x28x28x64x64x3x3x3x1x1/normal \
         v2c_dgrad2d_f32/16x56x56x64x64x3x3x1x1/normal v2c_dgrad2d_f16/16x56x56x128x128x3x3x1x1/normal; do
  run_exp l3d_force_nhwc $w 1 "--exp-flags=xla_gpu_force_conv_nhwc=true"
done
echo "## done"
