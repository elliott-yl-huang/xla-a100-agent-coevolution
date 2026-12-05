# v2 node step, round r05 S2-S4 (written 2026-12-02; training workloads of rounds/r05/manifest.json only, no evaluation data).
# The int8 fused pairs (CUTLASS example 13): XLA v4 is 3.02x / 1.98x slower than the fused conv pair and 1.56x slower than the
# fused GEMM pair (RF-resident units). Per-kernel times of the pairing session (ncu, cold): the convs run as cuDNN int8 convs
# with an f32 output on non-vectorized int8x4 kernels and requantize in separate kernels; the GEMM pair fuses the first
# requantization into its Triton GEMM but not the second (an f32 [M, N1] intermediate, then a loop fusion).
#   X2 (discriminating, conv pair): edited modules without the explicit round_nearest_even of the requantization
#      (rounds/r05/inspect/experiments/inputs/x2_requant_conv/gen_x2.py, run on the login node before): does XLA v4's
#      FuseConvertToS8 then fold clamp + convert into an s8-output conv, does cuDNN vectorize it (int8x32, IMMA), how fast is
#      it, and does it match the oracle (cuDNN's int8 output rounding)? --steps check,time, against v1 (rounds/r05/inspect/
#      experiments/x2)
#   X2D (inspect, GEMM pair): v4 compiled with every pass's dump (xla_dump_hlo_pass_re=.*, xla.proto field 111): which pass
#      leaves the second requantization outside the Triton GEMM fusion? --steps compile (rounds/r05/inspect/experiments/x2d)
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds
module load cuda/12.8 >/dev/null 2>&1
p=$(command -v ptxas)
[ "$p" = /opt/apps/cuda/12.8/bin/ptxas ] || { echo "ptxas on PATH is '$p', not CUDA 12.8's: refusing to compile on $(hostname)"; exit 7; }
PY=$ROOT/venvs/xla/bin/python
V1=$ROOT/snapshots/v1; V4=$ROOT/snapshots/v4
[ -f $V1/lib/xla_cuda_plugin.so ] && [ -f $V4/lib/xla_cuda_plugin.so ] || { echo "a snapshot is missing"; exit 2; }
[ -f rounds/r05/manifest.json ] || { echo "no r05 manifest"; exit 2; }
X=rounds/r05/inspect/experiments; IN=$X/inputs/x2_requant_conv
C=(v2f_b2b2d_s8/32x56x56x64x64x128x12x9/normal v2f_b2b2d_s8/32x56x56x64x64x256x12x9/normal)
G=(v2f_b2b_gemm_s8/81920x576x64x128x12x9/normal)
$PY -I - "${C[@]}" "${G[@]}" <<'PYEOF' || exit 2
import json, sys
sys.path.insert(0, "tools")
import ledger
m = json.load(open("rounds/r05/manifest.json"))
train = {ledger.workload_id(e["family"], e["shape"], e["kind"]) for e in m["train"]}
bad = [w for w in sys.argv[1:] if w not in train]
if bad:
    raise SystemExit("not r05 training workloads: %s" % bad)
PYEOF
for w in "${C[@]}"; do [ -f $IN/$(echo $w | sed 's|/|__|g').mlir ] || { echo "no edited module for $w (run gen_x2.py first)"; exit 2; }; done
one() {  # OUT STEPS WID ARGS...
  local out=$1 steps=$2 w=$3; shift 3; mkdir -p $out/logs
  local safe=$(echo $w | sed 's|/|__|g') t0=$(date +%s); local LOG=$out/logs/$safe.log
  $PY tools/run_workload.py $w --side v1=$V1 --side exp=$V4 "$@" --steps $steps --out $out >> $LOG 2>&1 < /dev/null
  echo "rc=$? ($steps)" >> $LOG
  echo "--- [$(basename $out)] $w (wall_s=$(( $(date +%s) - t0 ))): $($PY -I tacc/steps/exp_summary.py $out $w 2>&1 | tail -1 | cut -c1-700)"
}
echo "## X2: conv pair without the explicit round, check and time"
for w in "${C[@]}"; do one $X/x2 check,time $w --exp-input $IN/$(echo $w | sed 's|/|__|g').mlir; done
echo "## X2D: GEMM pair, v4 with every pass dumped, compile only"
# 2026-12-02 (before the step ran): priority fusion's decisions with their reasons (VLOG of priority_fusion.cc, the
# Forbid(...) strings) go to the compile's log; TF_CPP_* reach the compile subprocess through the environment
for w in "${G[@]}"; do ( export TF_CPP_MIN_LOG_LEVEL=0 TF_CPP_VMODULE=priority_fusion=5; one $X/x2d compile $w "--exp-flags=xla_dump_hlo_pass_re=.*" ); done
echo "## done"
