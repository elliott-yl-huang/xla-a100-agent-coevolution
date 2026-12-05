# v2 node step, round r03 S2-S4 (written 2026-11-29; training workloads of rounds/r03/manifest.json only, no evaluation
# data). Existing-knob experiments with the exp side of tools/run_workload.py (references/TOOLS.md "S2-S4 knob or module
# experiment": exp = v3 + the option, against v1; v1 and v3 compile these convolutions identically, c2 changed attention
# backward only). Two passes per experiment, in separate output directories (round r02's step 120 timed into the check
# directory, where run_workload.py does nothing because run.json exists; ledger harness_mistake there):
#   1. <name>/    --steps check on every listed workload (normal and scaled kinds);
#   2. <name>_t/  --steps check,time on the normal-kind workloads whose exp program changed and passed in pass 1.
#
# L3D  xla_gpu_force_conv_nhwc=true (xla.proto field 146). layout_assignment.cc gives a rank-5 (3-D) f16 convolution
#      NCDHW before Hopper (round r02 gap r02-g2, its experiment L3D on the 3-D gradients); here the forward 3-D 16-bit
#      families of r03. Counterexamples: the f32 3-D forward workloads (the option flips them too; a 16-bit policy must
#      not) and a 2-D f16 workload that is already NHWC (identity expected).
# CF   xla_gpu_experimental_enable_conv_fusion=true (field 455): the cuDNN-graph path (conv_fusion_rewriter.cc). Can it take
#      the scale-shift-ReLU prologue of the mainloop-fusion families into the convolution, and the f32 output convert of
#      the f16->f32 family (r02: it rejects upcast converts at fusion outputs)?
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
V1=$ROOT/snapshots/v1; V3=$ROOT/snapshots/v3
[ -f $V1/lib/xla_cuda_plugin.so ] && [ -f $V3/lib/xla_cuda_plugin.so ] || { echo "a snapshot is missing"; exit 2; }
[ -f rounds/r03/manifest.json ] || { echo "no r03 manifest"; exit 2; }
X=rounds/r03/inspect/experiments

# every workload must be a training workload of the r03 manifest
check_train() {
  $PY -I - "$@" <<'PYEOF' || exit 2
import json, sys
sys.path.insert(0, "tools")
import ledger
m = json.load(open("rounds/r03/manifest.json"))
train = {ledger.workload_id(e["family"], e["shape"], e["kind"]) for e in m["train"]}
bad = [w for w in sys.argv[1:] if w not in train]
if bad:
    raise SystemExit("not r03 training workloads: %s" % bad)
PYEOF
}

check_exp() {  # NAME FLAGS WID...: pass 1
  local name=$1 flags=$2; shift 2
  local out=$X/$name; mkdir -p $out/logs
  for w in "$@"; do
    local safe=$(echo $w | sed 's|/|__|g') t0=$(date +%s); local LOG=$out/logs/$safe.log
    $PY tools/run_workload.py $w --side v1=$V1 --side exp=$V3 "--exp-flags=$flags" --steps check --out $out >> $LOG 2>&1 < /dev/null
    echo "rc=$? (check)" >> $LOG
    echo "--- [$name] $w (wall_s=$(( $(date +%s) - t0 ))): $($PY -I tacc/steps/exp_summary.py $out $w)"
  done
}

time_exp() {  # NAME FLAGS WID...: pass 2, normal kind, changed and passed in pass 1
  local name=$1 flags=$2; shift 2
  local out=$X/${name}_t; mkdir -p $out/logs
  for w in "$@"; do
    [ "${w##*/}" = normal ] || continue
    local st=$($PY -I tacc/steps/exp_summary.py $X/$name $w)
    if ! echo "$st" | grep -q "exp: rc=0 passed=True" || ! echo "$st" | grep -q "exp_changed_vs_v1=True"; then
      echo "--- [${name}_t] $w: not timed (check run: $st)"; continue
    fi
    local safe=$(echo $w | sed 's|/|__|g') t0=$(date +%s); local LOG=$out/logs/$safe.log
    $PY tools/run_workload.py $w --side v1=$V1 --side exp=$V3 "--exp-flags=$flags" --steps check,time --out $out >> $LOG 2>&1 < /dev/null
    echo "rc=$? (time)" >> $LOG
    echo "--- [${name}_t] $w (wall_s=$(( $(date +%s) - t0 ))): $($PY -I tacc/steps/exp_summary.py $out $w)"
  done
}

L3D=(v2d_fprop3d_f16f32/4x16x28x28x64x64x3x3x3x1x1x0/normal v2d_fprop3d_f16f32/4x16x28x28x64x64x3x3x3x1x1x0/scaled
     v2d_ssr_fprop3d_f16/4x16x28x28x32x32x3x3x3x1x1/normal v2d_ssr_fprop3d_f16/4x16x28x28x32x32x3x3x3x1x1/scaled
     v2d_fprop3d_f32/2x8x28x28x32x64x3x3x3x1x1x0/normal v2d_fprop3d_f32/4x16x28x28x64x64x3x3x3x1x1x0/normal
     v2d_fprop3d_f32/2x8x28x28x32x32x3x3x3x1x1x2/normal v2d_fprop2d_f16/32x56x56x64x64x3x3x1x1x0/normal)
CF=(v2d_ssr_fprop2d_f16/32x56x56x64x64x3x3x1x1/normal v2d_ssr_fprop2d_f16/32x56x56x64x64x3x3x1x1/scaled
    v2d_ssr_fprop3d_f16/4x16x28x28x32x32x3x3x3x1x1/normal
    v2c_ssr_wgrad2d_f16/32x56x56x64x64x3x3x1x1/normal v2c_ssr_wgrad2d_f16/32x56x56x64x64x3x3x1x1/scaled
    v2d_fprop2d_f16f32/32x56x56x64x128x3x3x1x1x0/normal v2d_fprop2d_f16f32/32x56x56x64x64x3x3x1x1x1/normal)
check_train "${L3D[@]}" "${CF[@]}"

echo "## L3D check: xla_gpu_force_conv_nhwc=true"
check_exp l3d_force_nhwc xla_gpu_force_conv_nhwc=true "${L3D[@]}"
echo "## CF check: xla_gpu_experimental_enable_conv_fusion=true"
check_exp cf_conv_fusion xla_gpu_experimental_enable_conv_fusion=true "${CF[@]}"
echo "## L3D timing"
time_exp l3d_force_nhwc xla_gpu_force_conv_nhwc=true "${L3D[@]}"
echo "## CF timing"
time_exp cf_conv_fusion xla_gpu_experimental_enable_conv_fusion=true "${CF[@]}"
echo "## done"
