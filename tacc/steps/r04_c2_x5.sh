# v2 node step, round r04, triage addendum for candidate c2 (written 2026-11-30): experiment x5, small int8 GEMMs.
# Not a gate step. c1 folds the widening converts of s8 operands into s32 dots, so int8 GEMMs run on tensor cores.
# XLA's SplitkRewriter (xla/backends/gpu/transforms/splitk_rewriter.cc, run before GemmFusion when Triton GEMMs are on,
# gpu_compiler.cc:2111) skips dots with an s32 operand, which is why v3's widened dots were never split. It now sees
# c1's s8 dots, and its cost model splits s8s32 32x192x864 over K in two, adding a reduction kernel: 1.21x v3's time
# (c1's M5 failure, candidates/c1/decision.md section 1).
# x5a (part a only; compile only, nothing timed): c1's compile of that workload with the module dumped after every pass
#   (xla_dump_hlo_pass_re=.*, xla.proto field 111), to show which pass splits the dot.
# x5b: per int8 workload of c1's changed set (5 training workloads; 18 shapes of c1's opened evaluation set, validation
#   data since; PROTOCOL section 2), sides v1, vr = v3, and exp = c1's gate snapshot with
#   xla_gpu_experimental_force_split_k=1 (xla.proto field 472; splitk_rewriter.cc HandleDot returns for 1, so every dot
#   stays unsplit) and XLA's autotune log (xla_dump_autotune_logs_to, field 576, text for .txt); check and time in one
#   ABBA session (tools/run_workload.py; the exp side starts from an empty autotune cache).
# Usage: bash tacc/steps/r04_c2_x5.sh <part> <workload id>...
module load cuda/12.8 >/dev/null 2>&1
p=$(command -v ptxas)
[ "$p" = /opt/apps/cuda/12.8/bin/ptxas ] || { echo "guard: ptxas on PATH is '$p', not /opt/apps/cuda/12.8/bin/ptxas, on $(hostname): nothing run"; exit 7; }
echo "guard ok: $p on $(hostname) job $NODE_JOB_ID"
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds
PY=$ROOT/venvs/xla/bin/python
V1=$ROOT/snapshots/v1; VR=$ROOT/snapshots/v3; CS=$ROOT/snapshots/r04-c1-gate
for s in $V1 $VR $CS; do [ -f $s/lib/xla_cuda_plugin.so ] || { echo "missing snapshot $s"; exit 2; }; done
X=rounds/r04/inspect/experiments/x5
mkdir -p $X/logs $X/autotune_logs
part=$1; shift
if [ "$part" = a ]; then
  W=v2e_gemm_s8s32/32x192x864x1x0x0/normal
  echo "## x5a: c1's compile of $W with the module after every pass (compile only)"
  t0=$(date +%s)
  $PY tools/run_workload.py $W --side v1=$V1 --side exp=$CS "--exp-flags=xla_dump_hlo_pass_re=.*" --steps compile --out $X/x5a >> $X/logs/x5a.log 2>&1 < /dev/null
  echo "--- x5a compile rc=$? wall_s=$(( $(date +%s) - t0 ))"
fi
echo "## x5b part $part: $# workloads (v1, v3, c1 unsplit; check and time)"
for W in "$@"; do
  safe=$(echo $W | sed 's|/|__|g')
  ATL=$(pwd)/$X/autotune_logs/exp_unsplit__$safe.txt
  t0=$(date +%s)
  $PY tools/run_workload.py $W --side v1=$V1 --side vr=$VR --side exp=$CS "--exp-flags=xla_gpu_experimental_force_split_k=1 xla_dump_autotune_logs_to=$ATL" --steps check,time --out $X/x5b >> $X/logs/$safe.log 2>&1 < /dev/null
  rc=$?
  echo "--- $W rc=$rc wall_s=$(( $(date +%s) - t0 )) $(tail -1 $X/logs/$safe.log | cut -c1-200)"
done
echo "## done"
