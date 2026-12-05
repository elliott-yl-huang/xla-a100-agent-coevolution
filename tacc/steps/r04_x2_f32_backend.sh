# v2 node step, round r04 S2-S4 (written 2026-11-30; training workloads of rounds/r04/manifest.json only, no evaluation
# data). Existing-knob experiment X2 for the f32 and f64 GEMM backend choice (references/TOOLS.md "S2-S4 knob or module
# experiment"): on several f32 (precision HIGHEST) shapes XLA v3 chose a Triton GEMM fusion and is 1.22-1.43x slower than
# torch's cuBLAS SGEMM in the same pairing session; the grouped f32 and f64 families (one Triton or cuBLAS GEMM per
# group) are 1.38-2.12x slower than the CUTLASS grouped units. X2 compiles with xla_gpu_enable_triton_gemm=false
# (xla.proto field 188): every dot goes to cuBLAS. Counterexamples in the list: an f32 shape where v3 already chose
# cuBLAS (identity expected) and the 27 x 31 x 17 f64 GEMM where v3 chose Triton and is the fastest side (cuBLAS should
# not win there). Two passes, in separate output directories: x2/ (--steps check, every workload), x2_t/
# (--steps check,time, normal kind, where the exp program passed and changed).
# Then X2A: compiles only (exp side, empty autotune cache) with the autotuner's log written
# (xla_dump_autotune_logs_to, field 576), on three shapes where v3 chose Triton: what did the autotuner measure for each
# candidate, cuBLAS included?
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds
module load cuda/12.8 >/dev/null 2>&1
p=$(command -v ptxas)
[ "$p" = /opt/apps/cuda/12.8/bin/ptxas ] || { echo "ptxas on PATH is '$p', not CUDA 12.8's: refusing to compile on $(hostname)"; exit 7; }
PY=$ROOT/venvs/xla/bin/python
V1=$ROOT/snapshots/v1; V3=$ROOT/snapshots/v3
[ -f $V1/lib/xla_cuda_plugin.so ] && [ -f $V3/lib/xla_cuda_plugin.so ] || { echo "a snapshot is missing"; exit 2; }
[ -f rounds/r04/manifest.json ] || { echo "no r04 manifest"; exit 2; }
X=rounds/r04/inspect/experiments
W=(v2e_gemm_f32/2048x2048x2048x0x0x1/normal v2e_gemm_f32/2048x2048x2048x1x0x1/normal
   v2e_gemm_f32/2048x4096x1024x1x0x1/normal v2e_gemm_f32/2048x4096x1024x1x0x1/scaled
   v2e_gemm_f32/3456x4096x4096x1x0x1/normal v2e_gemm_f32/3456x4096x4096x1x0x1/scaled
   v2e_gemm_f32/4096x4096x2048x0x0x1/normal v2e_gemm_f32/1024x1024x1024x0x0x0/normal
   v2e_grouped_f32/16x1024x512x512x1x1x0/normal v2e_grouped_f32/16x1024x512x512x1x1x0/scaled
   v2e_grouped_f32/8x512x1024x1024x1x1x0/normal
   v2e_grouped_f64/8x512x512x512x1x1x0/normal v2e_grouped_f64/8x512x512x512x1x1x0/scaled
   v2e_gemm_f64/27x31x17x1x0x1/normal)
A=(v2e_gemm_f32/2048x2048x2048x0x0x1/normal v2e_gemm_f32/2048x2048x2048x1x0x1/normal v2e_grouped_f64/8x512x512x512x1x1x0/normal)
$PY -I - "${W[@]}" "${A[@]}" <<'PYEOF' || exit 2
import json, sys
sys.path.insert(0, "tools")
import ledger
m = json.load(open("rounds/r04/manifest.json"))
train = {ledger.workload_id(e["family"], e["shape"], e["kind"]) for e in m["train"]}
bad = [w for w in sys.argv[1:] if w not in train]
if bad:
    raise SystemExit("not r04 training workloads: %s" % bad)
PYEOF
F=xla_gpu_enable_triton_gemm=false
run() {  # OUT STEPS FLAGS WID
  local out=$1 steps=$2 flags=$3 w=$4; mkdir -p $out/logs
  local safe=$(echo $w | sed 's|/|__|g') t0=$(date +%s); local LOG=$out/logs/$safe.log
  $PY tools/run_workload.py $w --side v1=$V1 --side exp=$V3 "--exp-flags=$flags" --steps $steps --out $out >> $LOG 2>&1 < /dev/null
  echo "rc=$? ($steps)" >> $LOG
  echo "--- [$(basename $out)] $w (wall_s=$(( $(date +%s) - t0 ))): $($PY -I tacc/steps/exp_summary.py $out $w)"
}
echo "## X2 check: $F"
for w in "${W[@]}"; do run $X/x2 check $F $w; done
echo "## X2 timing"
for w in "${W[@]}"; do
  [ "${w##*/}" = normal ] || continue
  st=$($PY -I tacc/steps/exp_summary.py $X/x2 $w)
  if ! echo "$st" | grep -q "exp: rc=0 passed=True" || ! echo "$st" | grep -q "exp_changed_vs_v1=True"; then
    echo "--- [x2_t] $w: not timed (check run: $st)"; continue
  fi
  run $X/x2_t check,time $F $w
done
echo "## X2A: autotuner logs (compile only)"
mkdir -p $X/x2a_autotune/logs_autotune
for w in "${A[@]}"; do
  safe=$(echo $w | sed 's|/|__|g')
  run $X/x2a_autotune compile "xla_dump_autotune_logs_to=$PWD/$X/x2a_autotune/logs_autotune/$safe.textproto" $w
  ls -la $X/x2a_autotune/logs_autotune/$safe.textproto 2>&1 | cut -c1-200
done
echo "## done"
