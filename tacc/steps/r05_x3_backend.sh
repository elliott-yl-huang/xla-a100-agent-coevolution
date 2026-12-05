# v2 node step, round r05 S2-S4 (written 2026-12-02; training workloads of rounds/r05/manifest.json only, no evaluation data).
# Backend selection (gap r04-g2, open since r04: "the autotuner profiles a Triton kernel 1.6-1.8x faster than the one XLA then
# emits"; rounds/r04/diagnosis.md section 2). Round r05 adds four shapes where torch's cuBLAS call is 1.15-1.54x faster than
# the Triton GEMM XLA v4 chose: f32 SYRK and TRMM (HIGHEST), an int8 x bf16 mixed-input GEMM, a dense fp16 GEMM.
#   X3A (one compile, profiled vs emitted): v4 from an empty autotune cache with the autotuner's log
#      (xla_dump_autotune_logs_to, field 576) and the isolated candidate modules (xla_dump_isolated_hlos_pre_and_post_config_assignment,
#      field 575), then checked and timed against v1 in the same ABBA runs: the profiled time of the chosen configuration against
#      the timed run of the kernel that the same compile emitted (rounds/r05/inspect/experiments/x3a)
#   X3B (existing option): v4 with xla_gpu_enable_triton_gemm=false (field 188), checked and timed against v1, on the same four
#      shapes and on two counterexamples where v4's Triton choice is the fastest side of the pairing (an fp16 fused pair, a skinny
#      int8 x bf16 GEMM): what the option gains and what it loses (rounds/r05/inspect/experiments/x3b)
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds
module load cuda/12.8 >/dev/null 2>&1
p=$(command -v ptxas)
[ "$p" = /opt/apps/cuda/12.8/bin/ptxas ] || { echo "ptxas on PATH is '$p', not CUDA 12.8's: refusing to compile on $(hostname)"; exit 7; }
PY=$ROOT/venvs/xla/bin/python
V1=$ROOT/snapshots/v1; V4=$ROOT/snapshots/v4
[ -f $V1/lib/xla_cuda_plugin.so ] && [ -f $V4/lib/xla_cuda_plugin.so ] || { echo "a snapshot is missing"; exit 2; }
[ -f rounds/r05/manifest.json ] || { echo "no r05 manifest"; exit 2; }
X=rounds/r05/inspect/experiments
W=(v2f_syrk_f32/2048x4096x0x1x1/normal v2f_trmm_f32/2048x2048x0x0x0x0x1x1/normal
   v2f_mixed_bf16/4096x4096x4096x1x0x1x1x1/normal v2f_sparse_f16/2048x2048x8192x0x0x1/normal)
K=(v2f_b2b_gemm_f16/81920x576x64x128/normal v2f_mixed_bf16/4096x16x4096x1x0x1x1x1/normal)
$PY -I - "${W[@]}" "${K[@]}" <<'PYEOF' || exit 2
import json, sys
sys.path.insert(0, "tools")
import ledger
m = json.load(open("rounds/r05/manifest.json"))
train = {ledger.workload_id(e["family"], e["shape"], e["kind"]) for e in m["train"]}
bad = [w for w in sys.argv[1:] if w not in train]
if bad:
    raise SystemExit("not r05 training workloads: %s" % bad)
PYEOF
one() {  # OUT STEPS WID FLAGS
  local out=$1 steps=$2 w=$3 flags=$4; mkdir -p $out/logs
  local safe=$(echo $w | sed 's|/|__|g') t0=$(date +%s); local LOG=$out/logs/$safe.log
  $PY tools/run_workload.py $w --side v1=$V1 --side exp=$V4 "--exp-flags=$flags" --steps $steps --out $out >> $LOG 2>&1 < /dev/null
  echo "rc=$? ($steps)" >> $LOG
  echo "--- [$(basename $out)] $w (wall_s=$(( $(date +%s) - t0 ))): $($PY -I tacc/steps/exp_summary.py $out $w 2>&1 | tail -1 | cut -c1-700)"
}
echo "## X3A: v4, autotuner log and isolated candidates, check and time"
mkdir -p $X/x3a/logs_autotune
for w in "${W[@]}"; do
  safe=$(echo $w | sed 's|/|__|g')
  one $X/x3a check,time $w "xla_dump_autotune_logs_to=$PWD/$X/x3a/logs_autotune/$safe.textproto xla_dump_isolated_hlos_pre_and_post_config_assignment=true"
  ls -la $X/x3a/logs_autotune/$safe.textproto 2>&1 | cut -c1-200
done
echo "## X3B: v4 with xla_gpu_enable_triton_gemm=false, check and time"
for w in "${W[@]}" "${K[@]}"; do one $X/x3b check,time $w xla_gpu_enable_triton_gemm=false; done
echo "## done"
