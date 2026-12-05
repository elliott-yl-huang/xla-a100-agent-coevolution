# v2 node step, round r04 S2-S4 (written 2026-11-30; training workloads of rounds/r04/manifest.json only, no evaluation
# data). Discriminating experiment X3 for the f32 GEMM gap: the f32 families run at precision HIGHEST, which XLA computes
# in full f32 on CUDA cores; the CUTLASS 3xTF32 units (example 27, OpMultiplyAddFastF32) run on tensor cores, pass the
# f32 rule and are up to 3.3x faster. XLA has that arithmetic as the dot algorithm ALG_DOT_TF32_TF32_F32_X3. The exp side
# compiles a hand-edited module in which every f32 dot asks for that algorithm instead of precision HIGHEST
# (rounds/r04/inspect/experiments/inputs/x3_tf32x3/gen_x3.py), checked against the float64 oracle (the f32 rule) and timed
# against v1 in the same ABBA runs. This is the r03-g2 question (strategy B, not taken) for GEMMs: it measures what a
# "HIGHEST f32 dot as TF32x3" policy would give; it changes what HIGHEST computes, so it is not a patch by itself.
# Workloads: every f32 GEMM and grouped f32 training workload (normal and scaled kinds). Two passes: x3/ (--steps check)
# and x3_t/ (--steps check,time, normal kind, where the exp program passed).
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds
module load cuda/12.8 >/dev/null 2>&1
p=$(command -v ptxas)
[ "$p" = /opt/apps/cuda/12.8/bin/ptxas ] || { echo "ptxas on PATH is '$p', not CUDA 12.8's: refusing to compile on $(hostname)"; exit 7; }
PY=$ROOT/venvs/xla/bin/python
V1=$ROOT/snapshots/v1; V3=$ROOT/snapshots/v3
[ -f $V1/lib/xla_cuda_plugin.so ] && [ -f $V3/lib/xla_cuda_plugin.so ] || { echo "a snapshot is missing"; exit 2; }
[ -f rounds/r04/manifest.json ] || { echo "no r04 manifest"; exit 2; }
X=rounds/r04/inspect/experiments; IN=$X/inputs/x3_tf32x3
W=(v2e_gemm_f32/2048x2048x2048x1x0x1/normal v2e_gemm_f32/3456x4096x4096x1x0x1/normal v2e_gemm_f32/3456x4096x4096x1x0x1/scaled
   v2e_gemm_f32/2048x4096x1024x1x0x1/normal v2e_gemm_f32/2048x4096x1024x1x0x1/scaled v2e_gemm_f32/5120x4096x4096x1x0x1/normal
   v2e_gemm_f32/1024x1024x2048x1x0x1/normal v2e_gemm_f32/2048x2048x2048x0x0x1/normal v2e_gemm_f32/4096x4096x2048x0x0x1/normal
   v2e_gemm_f32/256x512x1024x1x0x1/normal v2e_gemm_f32/1024x1024x1024x0x0x0/normal v2e_gemm_f32/1024x1024x1024x0x1x1/normal
   v2e_gemm_f32/1024x1024x4096x0x1x1/normal
   v2e_grouped_f32/16x1024x512x512x1x1x0/normal v2e_grouped_f32/16x1024x512x512x1x1x0/scaled
   v2e_grouped_f32/8x512x1024x1024x1x1x0/normal)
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
echo "## X3 check"
for w in "${W[@]}"; do run $X/x3 check $w; done
echo "## X3 timing"
for w in "${W[@]}"; do
  [ "${w##*/}" = normal ] || continue
  st=$($PY -I tacc/steps/exp_summary.py $X/x3 $w)
  if ! echo "$st" | grep -q "exp: rc=0 passed=True"; then echo "--- [x3_t] $w: not timed (check run: $st)"; continue; fi
  run $X/x3_t check,time $w
done
echo "## done"
