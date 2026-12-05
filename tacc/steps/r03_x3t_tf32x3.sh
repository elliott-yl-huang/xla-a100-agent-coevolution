# v2 node step, round r03 S2-S4 (written 2026-11-29; training workloads of rounds/r03/manifest.json only, no evaluation
# data). Discriminating experiment X3T for gap r03-g2: XLA v3 runs f32 convolutions at precision HIGHEST on CUDA cores
# (cuDNN FMA engines: TF32 is not allowed above HIGH, xla/backends/gpu/autotuner/cudnn.cc:335); CUTLASS example 28 runs
# them on tensor cores as 3xTF32 (OpMultiplyAddFastF32) and is 1.42-2.30x faster on three training shapes. Is the
# difference the tensor-core arithmetic, and how much of it can XLA's own cuDNN path recover? The exp side compiles a
# hand-edited module (rounds/r03/inspect/experiments/inputs/x3t_tf32x3/gen_x3t.py): the convolution as three DEFAULT-
# precision (TF32) convolutions of TF32-split operands, summed in f32, the rest of the module unchanged. Checked against
# the float64 oracle and timed against v1 in the same ABBA runs (tools/run_workload.py --exp-input). Two passes, in
# separate output directories: x3t/ (--steps check, every workload), x3t_t/ (--steps check,time, normal kind, where the
# exp program passed). Workloads: the three gap shapes, the family's other shapes (where XLA is fastest or at parity
# against f32 units: what a rule for every HIGHEST f32 convolution would do there), one f32 deconvolution and one f32 3-D
# convolution (other families the same rule would reach), and two scaled (adverse-input) kinds.
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
V1=$ROOT/snapshots/v1; V3=$ROOT/snapshots/v3
[ -f $V1/lib/xla_cuda_plugin.so ] && [ -f $V3/lib/xla_cuda_plugin.so ] || { echo "a snapshot is missing"; exit 2; }
[ -f rounds/r03/manifest.json ] || { echo "no r03 manifest"; exit 2; }
X=rounds/r03/inspect/experiments; IN=$X/inputs/x3t_tf32x3
W=(v2d_fprop2d_f32/16x28x28x64x64x3x3x1x1x0/normal v2d_fprop2d_f32/16x56x56x64x128x3x3x2x1x0/normal
   v2d_fprop2d_f32/16x56x56x64x64x3x3x1x1x0/normal v2d_fprop2d_f32/16x56x56x64x64x3x3x1x1x0/scaled
   v2d_fprop2d_f32/16x56x56x62x120x3x3x1x1x0/normal v2d_fprop2d_f32/16x28x28x64x64x3x3x1x1x1/normal
   v2d_fprop2d_f32/16x28x28x64x64x3x3x1x1x2/normal v2d_fprop2d_f32/16x28x28x64x64x3x3x1x1x2/scaled
   v2d_deconv2d_f32/16x56x56x64x64x3x3x1x1x0/normal v2d_fprop3d_f32/2x8x28x28x32x64x3x3x3x1x1x0/normal)
$PY -I - "${W[@]}" <<'PYEOF' || exit 2
import json, sys
sys.path.insert(0, "tools")
import ledger
m = json.load(open("rounds/r03/manifest.json"))
train = {ledger.workload_id(e["family"], e["shape"], e["kind"]) for e in m["train"]}
bad = [w for w in sys.argv[1:] if w not in train]
if bad:
    raise SystemExit("not r03 training workloads: %s" % bad)
PYEOF
run() {  # OUT STEPS WID
  local out=$1 steps=$2 w=$3; mkdir -p $out/logs
  local safe=$(echo $w | sed 's|/|__|g') t0=$(date +%s); local LOG=$out/logs/$safe.log
  [ -f $IN/$safe.mlir ] || { echo "--- $w: no edited module $IN/$safe.mlir"; return; }
  $PY tools/run_workload.py $w --side v1=$V1 --side exp=$V3 --exp-input $IN/$safe.mlir --steps $steps --out $out >> $LOG 2>&1 < /dev/null
  echo "rc=$? ($steps)" >> $LOG
  echo "--- [$(basename $out)] $w (wall_s=$(( $(date +%s) - t0 ))): $($PY -I tacc/steps/exp_summary.py $out $w)"
}
echo "## X3T check"
for w in "${W[@]}"; do run $X/x3t check $w; done
echo "## X3T timing"
for w in "${W[@]}"; do
  [ "${w##*/}" = normal ] || continue
  st=$($PY -I tacc/steps/exp_summary.py $X/x3t $w)
  if ! echo "$st" | grep -q "exp: rc=0 passed=True"; then echo "--- [x3t_t] $w: not timed (check run: $st)"; continue; fi
  run $X/x3t_t check,time $w
done
echo "## done"
