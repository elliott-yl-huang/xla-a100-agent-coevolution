#!/bin/bash
#SBATCH -J xla_rep
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 32
#SBATCH -t 00:15:00
#SBATCH -A ASC26098
#SBATCH -o /work/11944/elliott_yl_huang/ls6/xla_a100/logs/rep.%j.out
# Hardware-safety check of a candidate (gate G6 of its design review): the candidate's compiled program
# of each workload is run N times in fresh processes and the outputs are compared bit for bit
# (tacc/repeat_runs.py). The workloads must have been run before with tools/run_workload.py.
#   sbatch --export=ALL,RUNS_DIR=$PWD/rounds/r01/candidates/c1/s6_dev/runs,SIDE=cand,\
#          WIDS="fam20/4x6x2048x2048x128/normal fam20/1x8x139x139x128/normal",REP_OUT=$PWD/rounds/r01/candidates/c1/s6_dev/repeat_runs.json tacc/repeat_runs.slurm
ROOT=$WORK/xla_a100
REPO=$ROOT/repo
: "${RUNS_DIR:?set RUNS_DIR}"; : "${WIDS:?set WIDS}"; : "${REP_OUT:?set REP_OUT}"
unset OMP_NUM_THREADS
module load cuda/12.8 >/dev/null 2>&1
export CUDA_CACHE_PATH=/tmp/xla_cudacache_$SLURM_JOB_ID; mkdir -p $CUDA_CACHE_PATH   # node-local CUDA JIT cache (r04 harness_change: the lock of the shared ~/.nv/ComputeCache on NFS hung on c301-003)
cd $REPO || exit 2
echo "######## node [$(date -u +%T)]"; hostname; nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader
$ROOT/venvs/xla/bin/python tacc/repeat_runs.py $RUNS_DIR ${SIDE:-cand} $REP_OUT --n ${N:-3} $WIDS
echo "rc=$?"
echo "######## done [$(date -u +%T)]"
