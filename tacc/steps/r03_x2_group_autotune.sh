# v2 node step, round r03 S2-S4 (written 2026-11-29; training workloads of rounds/r03/manifest.json only, no evaluation
# data). Discriminating check for the grouped-convolution observation of the r03 pairing: on
# v2d_group2d_f16/32x28x28x256x512x3x3x1x1x2 (per group 128 -> 256 channels) XLA v3's autotuner chose cuDNN engine 45
# with a workspace of exactly input + output bytes plus 32 (38535200), 6 kernels per call (torch's cuDNN call also 6),
# 1.32x slower than CUTLASS unit K0879 (one NHWC implicit-GEMM kernel, one group per CTA). On every other grouped
# training shape it chose engine 22 with no workspace (1 kernel). Which engines did the autotuner try, and how fast was
# each? XLA's own autotune log (xla.proto field 576, xla_dump_autotune_logs_to; text when the name ends in .txt), from
# a fresh autotune (the exp side starts from an empty cache), next to v1 in the same check run. Correctness only
# (--steps check): this step times nothing; the times in the logs are the autotuner's own measurements.
#   gap shape           v2d_group2d_f16/32x28x28x256x512x3x3x1x1x2/normal
#   control (engine 22) v2d_group2d_f16/32x28x28x256x256x3x3x1x1x2/normal (per group 128 -> 128)
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
V1=$ROOT/snapshots/v1; V3=$ROOT/snapshots/v3
[ -f $V1/lib/xla_cuda_plugin.so ] && [ -f $V3/lib/xla_cuda_plugin.so ] || { echo "a snapshot is missing"; exit 2; }
[ -f rounds/r03/manifest.json ] || { echo "no r03 manifest"; exit 2; }
X=rounds/r03/inspect/experiments/grp_autotune_log
mkdir -p $X/logs $X/autotune_logs
for w in v2d_group2d_f16/32x28x28x256x512x3x3x1x1x2/normal v2d_group2d_f16/32x28x28x256x256x3x3x1x1x2/normal; do
  $PY -I - "$w" <<'PYEOF' || exit 2
import json, sys
sys.path.insert(0, "tools")
import ledger
m = json.load(open("rounds/r03/manifest.json"))
if sys.argv[1] not in {ledger.workload_id(e["family"], e["shape"], e["kind"]) for e in m["train"]}:
    raise SystemExit("not an r03 training workload: " + sys.argv[1])
PYEOF
  safe=$(echo $w | sed 's|/|__|g'); t0=$(date +%s); LOG=$X/logs/$safe.log
  ATL=$(pwd)/$X/autotune_logs/$safe.txt
  [ -e $ATL ] && { echo "$ATL exists; not overwritten"; exit 3; }
  $PY tools/run_workload.py $w --side v1=$V1 --side exp=$V3 "--exp-flags=xla_dump_autotune_logs_to=$ATL" --steps check --out $X >> $LOG 2>&1 < /dev/null
  echo "rc=$? (check)" >> $LOG
  echo "--- [grp_autotune_log] $w (wall_s=$(( $(date +%s) - t0 ))): $($PY -I tacc/steps/exp_summary.py $X $w) | log $(ls -l $ATL 2>&1 | awk '{print $5}') bytes"
done
echo "## done"
