#!/bin/bash
#SBATCH -J v2_mgate
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 32
#SBATCH -t 01:45:00
#SBATCH -A ASC26098
#SBATCH -o /work/11944/elliott_yl_huang/ls6/xla_a100_v2/logs/mgate.%j.out
# Two steps that both wait for the model suite, in one job so that they wait in the queue once:
#   1. S0 step 4 continued: the model-suite selection (tacc/s0_setup.slurm with S0STEPS=models; resumable,
#      skipped when inputs/model_suite.json exists);
#   2. the merge gate's check of the model suite for a frozen candidate (M2 and the identity check):
#      tacc/run_workloads.slurm with three sides and STEPS=check on every model of tools/suite.py required.
#      Skipped when the selection has not finished. A model whose program changed is timed in a later job.
#   sbatch --dependency=afterany:<running selection job> --export=ALL,ROUND=r01,CAND=c1,CAND_SNAP=r01-c1-gate tacc/models_then_gate.slurm
# ROUND, CAND   the frozen candidate (rounds/<ROUND>/candidates/<CAND>/freeze.json must exist)
# CAND_SNAP     its gate snapshot; V1_SNAP and VR_SNAP default to v1
# Never start it while another job runs the selection: both would walk the same problems.
ROOT=$WORK/xla_a100_v2
REPO=$ROOT/repo
: "${ROUND:?set ROUND}"; : "${CAND:?set CAND}"; : "${CAND_SNAP:?set CAND_SNAP}"
cd $REPO || exit 2
[ -f rounds/$ROUND/candidates/$CAND/freeze.json ] || { echo "candidate $ROUND/$CAND is not frozen"; exit 3; }
echo "######## step 1: model-suite selection [$(date -u +%T)]"
if [ -f inputs/model_suite.json ]; then
  echo "inputs/model_suite.json exists: the selection has finished, nothing to do"
else
  S0STEPS=models XLA_SNAP=${V1_SNAP:-v1} bash tacc/s0_setup.slurm
fi
if [ ! -f inputs/model_suite.json ]; then
  echo "######## the selection has not finished (no inputs/model_suite.json): the gate's model check is not run [$(date -u +%T)]"
  exit 0
fi
echo "######## step 2: gate check of the model suite for $ROUND/$CAND [$(date -u +%T)]"
WIDS=$($ROOT/venvs/xla/bin/python tools/suite.py required $ROUND | grep "^model/" | tr "\n" " ")
[ -n "$WIDS" ] || { echo "no model in the required list"; exit 4; }
echo "models: $WIDS"
WIDS="$WIDS" SIDES="v1=${V1_SNAP:-v1} vr=${VR_SNAP:-v1} cand=$CAND_SNAP" STEPS=check EXTRA="" \
  RUN_OUT=$REPO/rounds/$ROUND/candidates/$CAND/runs bash tacc/run_workloads.slurm
echo "######## done [$(date -u +%T)]"
