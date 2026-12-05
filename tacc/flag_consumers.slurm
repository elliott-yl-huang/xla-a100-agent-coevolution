#!/bin/bash
#SBATCH -J v2_flagc
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 32
#SBATCH -t 00:40:00
#SBATCH -A ASC26098
#SBATCH -o /work/11944/elliott_yl_huang/ls6/xla_a100_v2/logs/flagc.%j.out
# Consumers of a construct that exist only behind a debug option (a design audit's "not read" list):
# compile and oracle-check workloads with such options, once with v_r's compiler (the control) and once
# with a candidate's snapshot, and keep the passes' own log lines. Informative; never a gate run; nothing
# is timed (give every experiment the fourth column "notime").
#   sbatch --export=ALL,EXP_FILE=$PWD/rounds/r01/candidates/c1/flag_consumers.tsv,OUT_BASE=$PWD/rounds/r01/candidates/c1/flag_consumers,\
#          CAND_SNAP=r01-c1-gate,WIDS="fam20/1x8x139x139x128/normal",VMODULE="triton_fusion_numerics_verifier=3" tacc/flag_consumers.slurm
# EXP_FILE   experiments in the format of tacc/knob_experiments.slurm
# OUT_BASE   output directory: <OUT_BASE>/vr/<name>/ (control) and <OUT_BASE>/cand/<name>/
# CAND_SNAP  the candidate's snapshot; VR_SNAP defaults to v1
# WIDS       workloads, separated by spaces
# VMODULE    optional: XLA source files whose VLOG lines go to each compile's log, as file=level,file=level
#            (TF_CPP_VMODULE, read by xla/tsl/platform/logging_initializer.cc). A read of the result must
#            find the pass's lines for the construct: a pass that skipped it has shown nothing.
: "${EXP_FILE:?set EXP_FILE}"; : "${OUT_BASE:?set OUT_BASE}"; : "${CAND_SNAP:?set CAND_SNAP}"; : "${WIDS:?set WIDS}"
REPO=$WORK/xla_a100_v2/repo
cd $REPO || exit 2
if [ -n "${VMODULE:-}" ]; then export TF_CPP_VMODULE="$VMODULE" TF_CPP_MIN_LOG_LEVEL=0; fi
echo "######## control: the options on v_r's compiler (${VR_SNAP:-v1}) [$(date -u +%T)]"
XLA_SNAP=${VR_SNAP:-v1} EXP_SNAP=${VR_SNAP:-v1} EXP_OUT=$OUT_BASE/vr bash tacc/knob_experiments.slurm
echo "######## the options on the candidate's compiler ($CAND_SNAP) [$(date -u +%T)]"
XLA_SNAP=${VR_SNAP:-v1} EXP_SNAP=$CAND_SNAP EXP_OUT=$OUT_BASE/cand bash tacc/knob_experiments.slurm
echo "######## done [$(date -u +%T)]"
