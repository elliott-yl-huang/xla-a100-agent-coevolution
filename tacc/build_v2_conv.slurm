#!/bin/bash
#SBATCH -J v2_conv
#SBATCH -p development
#SBATCH -N 1
#SBATCH -n 128
#SBATCH -t 01:00:00
#SBATCH -A ASC26098
#SBATCH -o /work/11944/elliott_yl_huang/ls6/xla_a100_v2/logs/conv.%j.out
# Gate G1 for the batch-2 convolution families (round r02): builds the generated CUTLASS conv wrappers
# (inputs/expert_wrappers/v2/cutlass_conv_<family>.cu, from gen_conv_wrappers.py) for sm_80, out of tree, one at a time
# through capped.sh, on a CPU node (compiling needs no GPU).
#   sbatch tacc/build_v2_conv.slurm                         # every family
#   sbatch --export=ALL,FAMS="v2c_dgrad2d_f16" tacc/build_v2_conv.slurm
ROOT=$WORK/xla_a100_v2
REPO=$ROOT/repo
cd $REPO || exit 2
[ -x /opt/apps/cuda/12.8/bin/nvcc ] || { echo "no nvcc on this node type"; exit 3; }
export EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds CUDA_HOME=/opt/apps/cuda/12.8
CAP=$($ROOT/venvs/xla/bin/python -c "import json; print(json.load(open('config/environment.json'))['memory_caps']['build'])")
mkdir -p $ROOT/expert_builds/logs
echo "node $(hostname), cap $CAP, cutlass $(git -C $ROOT/src/cutlass log -1 --format=%h)"
FAMS=${FAMS:-$(ls inputs/expert_wrappers/v2/cutlass_conv_v2c_*.cu | sed 's|.*/cutlass_conv_||; s|\.cu$||')}
for f in $FAMS; do
  w=cutlass_conv_$f
  echo "--- $w [$(date -u +%T)]"
  bash tools/capped.sh $CAP $ROOT/expert_builds/logs/$w.log -- bash inputs/expert_wrappers/v2/build_v2_sm80.sh $w | tail -1
  grep -a -E "^exit=|HMMA|error" $ROOT/expert_builds/logs/$w.log | head -8 | cut -c1-300
done
sacct -j $SLURM_JOB_ID --format=JobID,Elapsed,AllocTRES%40 -n | head -2
echo "## done"
