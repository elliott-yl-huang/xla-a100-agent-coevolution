#!/bin/bash
#SBATCH -J xla_prof
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 32
#SBATCH -t 01:15:00
#SBATCH -A ASC26098
#SBATCH -o /work/11944/elliott_yl_huang/ls6/xla_a100/logs/prof.%j.out
# Hardware view of compiled programs (tacc/ncu_profile.py): one call of each under ncu's hardware sections
# (occupancy, memory and compute throughput, DRAM bytes, tensor-core use, warp states). For a diagnosis that
# has to name a hardware mechanism. Informative; never a gate run; nothing is compiled.
#   sbatch --export=ALL tacc/ncu_profile.slurm     with PROF_OUT and PROGRAMS in the environment
# PROF_OUT   output directory
# PROGRAMS   <label>=<runs dir>:<wid>:<side>, separated by spaces; a side that is not in the run record is run
#            as a reference or expert side of the family (for example E1_fa2_fwdbwd)
# SECTIONS   optional: ncu sections, separated by commas (set it in the environment, not in --export)
ROOT=$WORK/xla_a100
REPO=$ROOT/repo
: "${PROF_OUT:?set PROF_OUT}"; : "${PROGRAMS:?set PROGRAMS}"
unset OMP_NUM_THREADS
module load cuda/12.8 >/dev/null 2>&1
export CUDA_CACHE_PATH=/tmp/xla_cudacache_$SLURM_JOB_ID; mkdir -p $CUDA_CACHE_PATH   # node-local CUDA JIT cache (r04 harness_change: the lock of the shared ~/.nv/ComputeCache on NFS hung on c301-003)
cd $REPO || exit 2
echo "######## node [$(date -u +%T)]"; hostname; nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader
if [ -n "${SECTIONS:-}" ]; then
  $ROOT/venvs/xla/bin/python tacc/ncu_profile.py $PROF_OUT $PROGRAMS --sections "$SECTIONS"
else
  $ROOT/venvs/xla/bin/python tacc/ncu_profile.py $PROF_OUT $PROGRAMS
fi
echo "rc=$?"
echo "######## done [$(date -u +%T)]"
