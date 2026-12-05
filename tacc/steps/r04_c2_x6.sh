# v2 node step, round r04, triage addendum for candidate c2 (written 2026-11-30): experiment x6, a reproducer at v_r of
# the int8 Triton GEMM bug that c1's gate found (candidates/c1/decision.md section 2: every 16-wide K tile of a folded s8
# dot returned exactly twice the right value in XLA's autotuner, which rejected them at autotune level 4). Not a gate
# step; correctness checks only (tools/run_workload.py --steps check, exp side, exact integer rule), nothing timed.
# Input: the training workload v2e_gemm_s8s32/4096x4096x4096x1x0x0/normal, and a hand-edited copy of its StableHLO in
# which the dot_general takes the s8 operands directly with an i32 result (what JAX emits for an int8 matmul with an
# int32 result; for K <= 2^17 - 1 it computes the same integers as the widened form):
# experiments/x6/inputs/v2e_gemm_s8s32__4096x4096x4096x1x0x0__direct_s8_dot.mlir.
# Options (xla.proto of the pinned commit): xla_gpu_override_triton_config (577; text proto of
# AutotuneResult::TritonGemmKey), xla_gpu_cublas_fallback (247), xla_gpu_autotune_level (123; the output check runs only
# at >= 4).
#   x6a  v3, direct s8 dot, forced block_k 16, autotune level 1, no cuBLAS fallback   (expected: wrong results)
#   x6b  as x6a with block_k 32                                                        (control: exact)
#   x6c  v3, direct s8 dot, default options                                            (XLA's default: exact)
#   x6d  c1 (r04-c1-gate), the original widened module, forced block_k 16, level 1, no cuBLAS fallback (c1 exposes it)
module load cuda/12.8 >/dev/null 2>&1
p=$(command -v ptxas)
[ "$p" = /opt/apps/cuda/12.8/bin/ptxas ] || { echo "guard: ptxas on PATH is '$p', not /opt/apps/cuda/12.8/bin/ptxas, on $(hostname): nothing run"; exit 7; }
echo "guard ok: $p on $(hostname) job $NODE_JOB_ID"
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds
PY=$ROOT/venvs/xla/bin/python
V1=$ROOT/snapshots/v1; VR=$ROOT/snapshots/v3; CS=$ROOT/snapshots/r04-c1-gate
for s in $V1 $VR $CS; do [ -f $s/lib/xla_cuda_plugin.so ] || { echo "missing snapshot $s"; exit 2; }; done
X=rounds/r04/inspect/experiments/x6
IN=$X/inputs/v2e_gemm_s8s32__4096x4096x4096x1x0x0__direct_s8_dot.mlir
[ -f $IN ] || { echo "missing $IN"; exit 3; }
W=v2e_gemm_s8s32/4096x4096x4096x1x0x0/normal
mkdir -p $X/logs
T16=block_m:128,block_n:128,block_k:16,split_k:1,num_stages:3,num_warps:4,num_ctas:1
T32=block_m:128,block_n:128,block_k:32,split_k:1,num_stages:3,num_warps:4,num_ctas:1
F="xla_gpu_cublas_fallback=false xla_gpu_autotune_level=1"
run() {  # name, snapshot, input ("" = the workload's own), flags
  local name=$1 snap=$2 input=$3 flags=$4 t0=$(date +%s)
  local extra=(); [ -n "$input" ] && extra=(--exp-input "$input")
  $PY tools/run_workload.py $W --side v1=$V1 --side exp=$snap "${extra[@]}" "--exp-flags=$flags" --steps check --out $X/$name >> $X/logs/$name.log 2>&1 < /dev/null
  echo "--- $name rc=$? wall_s=$(( $(date +%s) - t0 )) $(tail -1 $X/logs/$name.log | cut -c1-240)"
}
run x6a $VR $IN "xla_gpu_override_triton_config=$T16 $F"
run x6b $VR $IN "xla_gpu_override_triton_config=$T32 $F"
run x6c $VR $IN ""
run x6d $CS "" "xla_gpu_override_triton_config=$T16 $F"
echo "## done"
