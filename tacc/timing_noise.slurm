#!/bin/bash
#SBATCH -J v2_noise
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 32
#SBATCH -t 01:00:00
#SBATCH -A ASC26098
#SBATCH -o /work/11944/elliott_yl_huang/ls6/xla_a100_v2/logs/noise.%j.out
# Timing-noise probe on one A100 (references/MEASUREMENT.md section 11): are the times of identical
# programs stable enough for the gate's limits, and does ncu's clock control change that?
#   sbatch tacc/timing_noise.slurm
#   sbatch --export=ALL,WIDS="fam17/1x32x32x32x32x3/normal",XLA_SNAP=v1,REPS=6,SKIP=trace tacc/timing_noise.slurm
#   sbatch --export=ALL,XLA_SNAP=v1,NOISE_OUT=$WORK/xla_a100_v2/repo/versions/v1/timing_noise tacc/timing_noise.slurm   # S0
# About 10 minutes per workload with the defaults (three workloads: 30 minutes on 2026-11-25). Writes
# NOISE_OUT/timing_noise.json (default: $ROOT/validation/<jobid>/noise); config/experiment.json is not changed.
ROOT=$WORK/xla_a100_v2
REPO=$ROOT/repo
SNAP=$ROOT/snapshots/${XLA_SNAP:-v1-stock}
OUT=${NOISE_OUT:-$ROOT/validation/$SLURM_JOB_ID/noise}
WIDS=${WIDS:-fam04/949x25x227/normal fam01/2048x2048x2048/normal fam04/1775x4322x952/normal}
unset OMP_NUM_THREADS
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
mkdir -p $OUT && cd $REPO
sec() { echo; echo "######## $* [$(date -u +%T)]"; }
sec "node"; hostname; nvidia-smi --query-gpu=name,compute_cap,driver_version,pstate,power.limit --format=csv,noheader; ls $SNAP/lib
ncu --version | head -2; ncu --help 2>/dev/null | grep -A4 -e "--clock-control" | head -8
sec "probe: $WIDS"
# awk filters XLA's log lines and flushes every line, so that the log can be followed while the job runs
PYTHONUNBUFFERED=1 $PY tacc/timing_noise.py $SNAP $OUT $WIDS --reps ${REPS:-4} ${SKIP:+--skip $SKIP} 2>&1 \
  | awk '!/^[WI]0/ { print substr($0, 1, 1800); fflush() }'
sec "SU usage of this job so far"; sacct -j $SLURM_JOB_ID --format=JobID,Elapsed,AllocTRES%40 -n | head -2
sec "done"
