#!/bin/bash
#SBATCH -J v2_wall
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 32
#SBATCH -t 00:20:00
#SBATCH -A ASC26098
#SBATCH -o /work/11944/elliott_yl_huang/ls6/xla_a100_v2/logs/wall.%j.out
# Which of several compiled programs is faster in a plain process, and what does ncu say about them with
# each clock setting (tacc/wall_probe.py). For the case where XLA's autotuner and the gate's timing protocol
# rank a configuration differently. Informative; never a gate run; nothing is compiled.
#   sbatch --export=ALL,PROBE_OUT=$PWD/rounds/r01/inspect/experiments/wall_probe.json,\
#          PROGRAMS="v1=rounds/r01/inspect/experiments/exhaustive_tiling:fam20/4x6x2048x2048x128/normal:v1 ...",NCU_CLOCKS=none,base tacc/wall_probe.slurm
# PROGRAMS    <label>=<runs dir>:<wid>:<side>, separated by spaces; ITERS (default 300), ROUNDS (default 3)
# NCU_CLOCKS  clock settings for the ncu part, separated by commas (default: none, the part is skipped)
ROOT=$WORK/xla_a100_v2
REPO=$ROOT/repo
: "${PROBE_OUT:?set PROBE_OUT}"; : "${PROGRAMS:?set PROGRAMS}"
unset OMP_NUM_THREADS
module load cuda/12.8 >/dev/null 2>&1
cd $REPO || exit 2
echo "######## node [$(date -u +%T)]"; hostname; nvidia-smi --query-gpu=name,compute_cap,driver_version,clocks.current.graphics,clocks.max.graphics --format=csv,noheader
$ROOT/venvs/xla/bin/python tacc/wall_probe.py $PROBE_OUT $PROGRAMS --iters ${ITERS:-300} --rounds ${ROUNDS:-3} --ncu-clocks "${NCU_CLOCKS:-}"
echo "rc=$?"
echo "######## done [$(date -u +%T)]"
