#!/bin/bash
#SBATCH -J xla_cmp
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 32
#SBATCH -t 00:15:00
#SBATCH -A ASC26098
#SBATCH -o /work/11944/elliott_yl_huang/ls6/xla_a100/logs/cmp.%j.out
# How close are the outputs of two sides to each other (tacc/compare_sides.py): both sides' compiled
# programs of each workload are run once on the same inputs and the outputs are compared element by
# element. Extra evidence next to the oracle check (semantic preservation, gate G2 of a design review):
# the oracle's largest error of an fp16 output is the same to every digit for most correct programs.
# The workloads must have been run before with tools/run_workload.py. Nothing is compiled or timed.
#   sbatch --export=ALL,RUNS_DIR=$PWD/rounds/r01/candidates/c1/s6_dev/runs,SIDE_A=vr,SIDE_B=cand,\
#          WIDS="fam20/4x6x2048x2048x128/normal fam20/1x8x139x139x128/normal",CMP_OUT=$PWD/rounds/r01/candidates/c1/s6_dev/compare_vr_cand.json tacc/compare_sides.slurm
ROOT=$WORK/xla_a100
REPO=$ROOT/repo
: "${RUNS_DIR:?set RUNS_DIR}"; : "${WIDS:?set WIDS}"; : "${CMP_OUT:?set CMP_OUT}"
unset OMP_NUM_THREADS
module load cuda/12.8 >/dev/null 2>&1
export CUDA_CACHE_PATH=/tmp/xla_cudacache_$SLURM_JOB_ID; mkdir -p $CUDA_CACHE_PATH   # node-local CUDA JIT cache (r04 harness_change: the lock of the shared ~/.nv/ComputeCache on NFS hung on c301-003)
cd $REPO || exit 2
echo "######## node [$(date -u +%T)]"; hostname; nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader
$ROOT/venvs/xla/bin/python tacc/compare_sides.py $RUNS_DIR ${SIDE_A:-vr} ${SIDE_B:-cand} $CMP_OUT $WIDS
echo "rc=$?"
echo "######## done [$(date -u +%T)]"
