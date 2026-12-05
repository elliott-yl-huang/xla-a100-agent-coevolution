# v2 node step, round r03 S2-S4 (written 2026-11-29; training workloads of rounds/r03/manifest.json only, no evaluation
# data). Follow-up X3T2 to experiment X3T (tacc/steps/r03_x3t_tf32x3.sh, node step 161) for gap r03-g2. X3T ran the
# 3xTF32 decomposition of a HIGHEST f32 convolution through XLA v3's own cuDNN path (three TF32 convolutions of split
# operands, summed in f32): correct on all 10 workloads; slower than v1 on every 2-D shape (0.53-0.86x); 1.79x faster
# on the one f32 3-D shape. Two questions, training workloads only:
#  (1) 3-D class: does the 3-D result hold on the other f32 3-D training workloads? Same generator, default flags.
#  (2) layout: v3 gives the three f32 convolutions NCHW, and cuDNN's TF32 engines convert input and filter to NHWC
#      inside every call (two cudnn::nchwToNhwcKernel per convolution). Is the 2-D loss that overhead, or the three
#      TF32 passes themselves against one Winograd FMA kernel? The same edited modules with xla_gpu_force_conv_nhwc=true
#      (xla.proto 146) on the exp side.
# PART=a: (1), then (2) on the f32 3-D workloads. PART=b: (2) on the 2-D workloads. The two parts may run on two nodes
# at once, so each writes its own output directories, next to X3T's: x3t3d{,_t}/ for (1), x3tn3d{,_t}/ (part a) and
# x3tn2d{,_t}/ (part b) for (2). In each, checks first (every workload), then timing of the normal kind where the exp
# program passed. The edited modules are in rounds/r03/inspect/experiments/inputs/x3t_tf32x3/ (gen_x3t.py).
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
V1=$ROOT/snapshots/v1; V3=$ROOT/snapshots/v3
[ -f $V1/lib/xla_cuda_plugin.so ] && [ -f $V3/lib/xla_cuda_plugin.so ] || { echo "a snapshot is missing"; exit 2; }
[ -f rounds/r03/manifest.json ] || { echo "no r03 manifest"; exit 2; }
X=rounds/r03/inspect/experiments; IN=$X/inputs/x3t_tf32x3
NHWC="xla_gpu_force_conv_nhwc=true"
D3NEW=(v2d_fprop3d_f32/2x8x28x28x32x32x3x3x3x1x1x2/normal v2d_fprop3d_f32/4x16x28x28x64x64x3x3x3x1x1x0/normal
       v2d_fprop3d_f32/4x16x28x28x64x64x3x3x3x1x1x0/scaled)
D3ALL=(v2d_fprop3d_f32/2x8x28x28x32x64x3x3x3x1x1x0/normal "${D3NEW[@]}")
D2=(v2d_fprop2d_f32/16x28x28x64x64x3x3x1x1x0/normal v2d_fprop2d_f32/16x56x56x64x128x3x3x2x1x0/normal
    v2d_fprop2d_f32/16x56x56x64x64x3x3x1x1x0/normal v2d_fprop2d_f32/16x56x56x64x64x3x3x1x1x0/scaled
    v2d_fprop2d_f32/16x56x56x62x120x3x3x1x1x0/normal v2d_deconv2d_f32/16x56x56x64x64x3x3x1x1x0/normal)
case "$PART" in
  a) ALLW=("${D3ALL[@]}") ;;
  b) ALLW=("${D2[@]}") ;;
  *) echo "PART must be a or b"; exit 2 ;;
esac
$PY -I - "${ALLW[@]}" <<'PYEOF' || exit 2
import json, sys
sys.path.insert(0, "tools")
import ledger
m = json.load(open("rounds/r03/manifest.json"))
train = {ledger.workload_id(e["family"], e["shape"], e["kind"]) for e in m["train"]}
bad = [w for w in sys.argv[1:] if w not in train]
if bad:
    raise SystemExit("not r03 training workloads: %s" % bad)
PYEOF
run() {  # OUT STEPS FLAGS WID   (FLAGS: "-" for none)
  local out=$1 steps=$2 flags=$3 w=$4; mkdir -p $out/logs
  local safe=$(echo $w | sed 's|/|__|g') t0=$(date +%s); local LOG=$out/logs/$safe.log
  [ -f $IN/$safe.mlir ] || { echo "--- $w: no edited module $IN/$safe.mlir"; return; }
  if [ "$flags" = - ]; then
    $PY tools/run_workload.py $w --side v1=$V1 --side exp=$V3 --exp-input $IN/$safe.mlir --steps $steps --out $out >> $LOG 2>&1 < /dev/null
  else
    $PY tools/run_workload.py $w --side v1=$V1 --side exp=$V3 --exp-input $IN/$safe.mlir "--exp-flags=$flags" --steps $steps --out $out >> $LOG 2>&1 < /dev/null
  fi
  echo "rc=$? ($steps, flags $flags)" >> $LOG
  echo "--- [$(basename $out)] $w (wall_s=$(( $(date +%s) - t0 ))): $($PY -I tacc/steps/exp_summary.py $out $w)"
}
part() {  # NAME FLAGS WID...
  local name=$1 flags=$2; shift 2
  echo "## $name check (flags $flags)"
  for w in "$@"; do run $X/$name check $flags $w; done
  echo "## $name timing (flags $flags)"
  for w in "$@"; do
    [ "${w##*/}" = normal ] || continue
    st=$($PY -I tacc/steps/exp_summary.py $X/$name $w)
    if ! echo "$st" | grep -q "exp: rc=0 passed=True"; then echo "--- [${name}_t] $w: not timed (check run: $st)"; continue; fi
    run $X/${name}_t check,time $flags $w
  done
}
if [ "$PART" = a ]; then
  part x3t3d - "${D3NEW[@]}"
  part x3tn3d "$NHWC" "${D3ALL[@]}"
else
  part x3tn2d "$NHWC" "${D2[@]}"
fi
echo "## done"
