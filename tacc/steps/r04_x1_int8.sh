# v2 node step, round r04 S2-S4 (written 2026-11-30; training workloads of rounds/r04/manifest.json only, no evaluation
# data). Discriminating experiment X1 for the int8 GEMM gap: XLA v3 computes the frontend's dot(convert(s8 -> s32),
# convert(s8 -> s32)) -> s32 as broadcast, multiply and reduce on CUDA cores (DotStrengthReduction's s32 rule), 15-102x
# slower than the CUTLASS int8 tensor-core units and torch._int_mm. The exp side compiles a hand-edited module in which
# the dot reads the s8 operands and returns s32 (the converts folded, as ConvertOperandFolding would;
# rounds/r04/inspect/experiments/inputs/x1_int8_fold/gen_x1.py), checked against the float64 oracle (exact integer
# rule) and timed against v1 in the same ABBA runs (tools/run_workload.py --exp-input). v1 and v3 compile these
# workloads to the same programs (the pairing records' program hashes). Two passes, in separate output directories:
#   x1/   --steps check, every workload;   x1_t/  --steps check,time, where the exp program passed and changed.
# Then X1P: one compile (no run) of the unedited s8 -> s32 workload with every pass dumped
# (xla_dump_hlo_pass_re=.*, xla.proto field 111), to record the pass at which the dot becomes a multiply and reduce.
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds
module load cuda/12.8 >/dev/null 2>&1
p=$(command -v ptxas)
[ "$p" = /opt/apps/cuda/12.8/bin/ptxas ] || { echo "ptxas on PATH is '$p', not CUDA 12.8's: refusing to compile on $(hostname)"; exit 7; }
PY=$ROOT/venvs/xla/bin/python
V1=$ROOT/snapshots/v1; V3=$ROOT/snapshots/v3
[ -f $V1/lib/xla_cuda_plugin.so ] && [ -f $V3/lib/xla_cuda_plugin.so ] || { echo "a snapshot is missing"; exit 2; }
[ -f rounds/r04/manifest.json ] || { echo "no r04 manifest"; exit 2; }
X=rounds/r04/inspect/experiments; IN=$X/inputs/x1_int8_fold
W=(v2e_gemm_s8s32/4096x4096x4096x1x0x0/normal v2e_gemm_s8f16/2048x4096x4096x1x0x1/normal
   v2e_gemm_s8/32x8192x4096x1x0x1x14/normal v2e_gemm_s8/512x512x8192x1x0x1x14/normal
   v2e_gemm_s8/4096x4096x4096x1x0x1x14/normal)
$PY -I - "${W[@]}" <<'PYEOF' || exit 2
import json, sys
sys.path.insert(0, "tools")
import ledger
m = json.load(open("rounds/r04/manifest.json"))
train = {ledger.workload_id(e["family"], e["shape"], e["kind"]) for e in m["train"]}
bad = [w for w in sys.argv[1:] if w not in train]
if bad:
    raise SystemExit("not r04 training workloads: %s" % bad)
PYEOF
run() {  # OUT STEPS WID
  local out=$1 steps=$2 w=$3; mkdir -p $out/logs
  local safe=$(echo $w | sed 's|/|__|g') t0=$(date +%s); local LOG=$out/logs/$safe.log
  [ -f $IN/$safe.mlir ] || { echo "--- $w: no edited module $IN/$safe.mlir"; return; }
  $PY tools/run_workload.py $w --side v1=$V1 --side exp=$V3 --exp-input $IN/$safe.mlir --steps $steps --out $out >> $LOG 2>&1 < /dev/null
  echo "rc=$? ($steps)" >> $LOG
  echo "--- [$(basename $out)] $w (wall_s=$(( $(date +%s) - t0 ))): $($PY -I tacc/steps/exp_summary.py $out $w)"
}
echo "## X1 check"
for w in "${W[@]}"; do run $X/x1 check $w; done
echo "## X1 timing"
for w in "${W[@]}"; do
  st=$($PY -I tacc/steps/exp_summary.py $X/x1 $w)
  if ! echo "$st" | grep -q "exp: rc=0 passed=True" || ! echo "$st" | grep -q "exp_changed_vs_v1=True"; then
    echo "--- [x1_t] $w: not timed (check run: $st)"; continue
  fi
  run $X/x1_t check,time $w
done
echo "## X1P: every pass dumped, unedited module, compile only"
w=v2e_gemm_s8s32/4096x4096x4096x1x0x0/normal; out=$X/x1p_passes; mkdir -p $out/logs; LOG=$out/logs/$(echo $w | sed 's|/|__|g').log
$PY tools/run_workload.py $w --side v1=$V1 --side exp=$V3 "--exp-flags=xla_dump_hlo_pass_re=.*" --steps compile --out $out >> $LOG 2>&1 < /dev/null
echo "rc=$? (compile)" >> $LOG; tail -2 $LOG | cut -c1-600
echo "## done"
