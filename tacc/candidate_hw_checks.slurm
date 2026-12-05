#!/bin/bash
#SBATCH -J xla_hwchk
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 32
#SBATCH -t 01:15:00
#SBATCH -A ASC26098
#SBATCH -o /work/11944/elliott_yl_huang/ls6/xla_a100/logs/hwchk.%j.out
# Hardware checks of a candidate after its development check (a design's test plan, gate G6), one GPU job,
# one program on the GPU at a time. Nothing is compiled and no gate record is written.
#   1. repeatability: tacc/repeat_runs.py, N fresh runs per workload, outputs compared bit for bit
#   2. what runs: tacc/ncu_profile.py (kernel names, grid, block, registers, shared memory, occupancy)
#   3. sanitizers: compute-sanitizer memcheck and racecheck through tacc/wrapped_runs.py
#   4. what the kernel time leaves out: nsys CUDA trace (memsets, memcpys) through tacc/wrapped_runs.py
#   sbatch --export=ALL,RUNS_DIR=/abs/runs,OUT=/abs/out,REPEAT_WIDS="...",PROFILE_WIDS="...",\
#          SANITIZE_WIDS="...",NSYS_WIDS="..." tacc/candidate_hw_checks.slurm
# Each *_WIDS list is optional (spaces between workloads); every step runs the cand side, and the
# sanitizer and nsys steps also run the vr side of the same workloads as the control.
ROOT=$WORK/xla_a100
REPO=$ROOT/repo
: "${RUNS_DIR:?set RUNS_DIR}"; : "${OUT:?set OUT}"
unset OMP_NUM_THREADS
module load cuda/12.8 >/dev/null 2>&1
export CUDA_CACHE_PATH=/tmp/xla_cudacache_$SLURM_JOB_ID; mkdir -p $CUDA_CACHE_PATH   # node-local CUDA JIT cache (r04 harness_change: the lock of the shared ~/.nv/ComputeCache on NFS hung on c301-003)
CUDA_BIN=/opt/apps/cuda/12.8/bin
PY=$ROOT/venvs/xla/bin/python
mkdir -p $OUT && cd $REPO || exit 2
sec() { echo; echo "######## $* [$(date -u +%T)]"; }
sec "node"; hostname; nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader
$CUDA_BIN/compute-sanitizer --version | tail -1; $CUDA_BIN/nsys --version
if [ -n "${REPEAT_WIDS:-}" ]; then
  sec "1. repeatability"
  $PY tacc/repeat_runs.py $RUNS_DIR cand $OUT/repeat_runs.json --n ${N:-3} $REPEAT_WIDS; echo "rc=$?"
fi
if [ -n "${PROFILE_WIDS:-}" ]; then
  sec "2. ncu profile"
  progs=""; for w in $PROFILE_WIDS; do progs="$progs cand_$(echo $w | cut -d/ -f2)=$RUNS_DIR:$w:cand"; done
  $PY tacc/ncu_profile.py $OUT/ncu $progs; echo "rc=$?"
fi
if [ -n "${SANITIZE_WIDS:-}" ]; then
  for tool in memcheck racecheck; do
    for side in cand vr; do
      sec "3. compute-sanitizer $tool, side $side"
      $PY tacc/wrapped_runs.py $RUNS_DIR $side $OUT --tag sanitizer_${tool}_$side --timeout 1200 \
        --wrap "$CUDA_BIN/compute-sanitizer --tool $tool --print-limit 50 --error-exitcode 99" $SANITIZE_WIDS
      for w in $SANITIZE_WIDS; do f=$OUT/sanitizer_${tool}_$side/$(echo $w | sed "s:/:__:g").log; grep -a "ERROR SUMMARY\|RACECHECK SUMMARY\|Invalid\|Race reported\|hazard" $f | head -5; done
    done
  done
fi
if [ -n "${NSYS_WIDS:-}" ]; then
  for side in cand vr; do
    sec "4. nsys CUDA trace, side $side"
    $PY tacc/wrapped_runs.py $RUNS_DIR $side $OUT --tag nsys_$side \
      --wrap "$CUDA_BIN/nsys profile --trace=cuda --sample=none --cpuctxsw=none --force-overwrite=true -o {stem}" \
      --post "$CUDA_BIN/nsys stats --report cuda_gpu_mem_time_sum,cuda_gpu_kern_sum --format csv --force-export=true {stem}.nsys-rep" \
      $NSYS_WIDS
    for w in $NSYS_WIDS; do echo "--- $w"; grep -a -i "memset\|memcpy" $OUT/nsys_$side/$(echo $w | sed "s:/:__:g").post.txt | head -6; done
  done
fi
sec "done"
