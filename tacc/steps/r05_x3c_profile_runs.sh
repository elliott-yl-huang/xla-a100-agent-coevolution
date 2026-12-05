# v2 node step, round r05 S2-S4 (written 2026-12-02; training workloads of rounds/r05/manifest.json only, no evaluation data).
# Discriminating experiment X3C for the backend-selection gap (r04-g2). X3A's autotuner logs: the chosen Triton configuration of
# the f32 TRMM 2048^2 profiled at 1416.9 us (12.1 TFLOPS: above the A100-PCIE's f32 peak at its 765 MHz base clock), its emitted
# kernel timed at 2622.7 us under ncu's base clock (1.85x, the boost/base clock ratio 1410/765 = 1.84), while cuBLASLt's profile
# (1784.1 us) matches its base-clock time. MEASUREMENT.md section 11: on these nodes the clock holds 765 MHz under sustained load
# but each new burst of work runs up to about 1.8 s at 1125-1410 MHz. Hypothesis: the autotuner's 3 timed runs per candidate
# (xla_gpu_autotune_num_timed_runs default) fall in such bursts for the Triton candidates (each profiled after its own compile)
# and not for the cuBLASLt ones, so it prefers Triton kernels that are slower at the sustained clock.
#   X3C: v4 from an empty autotune cache with xla_gpu_autotune_num_timed_runs=200 (xla.proto field 571) and the autotuner's log:
#      do the Triton profiles rise toward the base-clock times, and does the choice change? Checked and timed against v1
#      (rounds/r05/inspect/experiments/x3c). Workloads: X3A's four, and two where v4's Triton choice is the fastest side.
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds
module load cuda/12.8 >/dev/null 2>&1
p=$(command -v ptxas)
[ "$p" = /opt/apps/cuda/12.8/bin/ptxas ] || { echo "ptxas on PATH is '$p', not CUDA 12.8's: refusing to compile on $(hostname)"; exit 7; }
PY=$ROOT/venvs/xla/bin/python
V1=$ROOT/snapshots/v1; V4=$ROOT/snapshots/v4
[ -f $V1/lib/xla_cuda_plugin.so ] && [ -f $V4/lib/xla_cuda_plugin.so ] || { echo "a snapshot is missing"; exit 2; }
[ -f rounds/r05/manifest.json ] || { echo "no r05 manifest"; exit 2; }
X=rounds/r05/inspect/experiments
W=(v2f_trmm_f32/2048x2048x0x0x0x0x1x1/normal v2f_syrk_f32/2048x4096x0x1x1/normal
   v2f_mixed_bf16/4096x4096x4096x1x0x1x1x1/normal v2f_sparse_f16/2048x2048x8192x0x0x1/normal
   v2f_b2b_gemm_f16/81920x576x64x128/normal v2f_mixed_bf16/4096x16x4096x1x0x1x1x1/normal)
$PY -I - "${W[@]}" <<'PYEOF' || exit 2
import json, sys
sys.path.insert(0, "tools")
import ledger
m = json.load(open("rounds/r05/manifest.json"))
train = {ledger.workload_id(e["family"], e["shape"], e["kind"]) for e in m["train"]}
bad = [w for w in sys.argv[1:] if w not in train]
if bad:
    raise SystemExit("not r05 training workloads: %s" % bad)
PYEOF
mkdir -p $X/x3c/logs $X/x3c/logs_autotune
for w in "${W[@]}"; do
  safe=$(echo $w | sed 's|/|__|g'); t0=$(date +%s); LOG=$X/x3c/logs/$safe.log
  $PY tools/run_workload.py $w --side v1=$V1 --side exp=$V4 \
    "--exp-flags=xla_gpu_autotune_num_timed_runs=200 xla_dump_autotune_logs_to=$PWD/$X/x3c/logs_autotune/$safe.textproto" \
    --steps check,time --out $X/x3c >> $LOG 2>&1 < /dev/null
  echo "rc=$? (check,time)" >> $LOG
  echo "--- [x3c] $w (wall_s=$(( $(date +%s) - t0 ))): $($PY -I tacc/steps/exp_summary.py $X/x3c $w 2>&1 | tail -1 | cut -c1-700)"
done
echo "## done"
