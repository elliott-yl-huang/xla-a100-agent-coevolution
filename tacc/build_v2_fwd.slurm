#!/bin/bash
#SBATCH -J v2_build_fwd
#SBATCH -p development
#SBATCH -N 1
#SBATCH -n 128
#SBATCH -t 01:00:00
#SBATCH -A ASC26098
#SBATCH -o /work/11944/elliott_yl_huang/ls6/xla_a100_v2/logs/build_fwd.%j.out
# Gate G1 for the batch-3 convolution forward families (round r03, written 2026-11-29): builds the generated CUTLASS unit-test
# wrappers (inputs/expert_wrappers/v2/cutlass_conv_v2d_<family>.cu, gen_conv_wrappers.py) and the example-program wrappers
# (cutlass<NN>_*.cu, gen_fwd_examples.py) for sm_80, out of tree, on a CPU node (compiling needs no GPU). The builds run in
# parallel inside one capped step (tools/capped.sh, cap class build), one log per wrapper.
#   sbatch tacc/build_v2_fwd.slurm                       # every B3 wrapper
#   sbatch --export=ALL,WRAPPERS="cutlass16_fprop" tacc/build_v2_fwd.slurm
ROOT=$WORK/xla_a100_v2
REPO=$ROOT/repo
cd $REPO || exit 2
[ -x /opt/apps/cuda/12.8/bin/nvcc ] || { echo "no nvcc on this node type"; exit 3; }
export EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds CUDA_HOME=/opt/apps/cuda/12.8
CAP=$($ROOT/venvs/xla/bin/python -c "import json; print(json.load(open('config/environment.json'))['memory_caps']['build'])")
L=$ROOT/expert_builds/logs; mkdir -p $L
echo "node $(hostname), cap $CAP, cutlass $(git -C $ROOT/src/cutlass log -1 --format=%h)"
W=${WRAPPERS:-$(cd inputs/expert_wrappers/v2 && ls cutlass_conv_v2d_*.cu cutlass13_b2b.cu cutlass16_fprop.cu cutlass17_fprop_bias.cu \
   cutlass25_ssr.cu cutlass26_ssr_wgrad.cu cutlass28_3xtf32.cu cutlass34_deconv.cu cutlass42_group.cu cutlass46_depthwise.cu | sed 's/\.cu$//')}
echo "wrappers: $(echo $W | wc -w) [$(date -u +%T)]"
export W L
bash tools/capped.sh $CAP $L/b3_all_$SLURM_JOB_ID.log -- bash -c \
  'for w in $W; do (bash inputs/expert_wrappers/v2/build_v2_sm80.sh $w > $L/$w.log 2>&1) & done; wait' | tail -1
for w in $W; do
  echo "--- $w: $(grep -a -E "^exit=" $L/$w.log | tail -1) $(grep -a -c "error" $L/$w.log) error lines"
  grep -a -E "HMMA|IMMA|FFMA|error" $L/$w.log | head -4 | cut -c1-240
done
sacct -j $SLURM_JOB_ID --format=JobID,Elapsed,AllocTRES%40 -n | head -2
echo "## done [$(date -u +%T)]"
