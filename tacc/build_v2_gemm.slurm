#!/bin/bash
#SBATCH -J v2_build_gemm
#SBATCH -p development
#SBATCH -N 1
#SBATCH -n 128
#SBATCH -t 01:00:00
#SBATCH -A ASC26098
#SBATCH -o /work/11944/elliott_yl_huang/ls6/xla_a100_v2/logs/build_gemm.%j.out
# Gate G1 for the batch-4 dense GEMM families (round r04, written 2026-11-30): builds the generated CUTLASS unit-test wrappers
# (inputs/expert_wrappers/v2/cutlass_gemm_<family>.cu, gen_gemm_wrappers.py) and the example-program wrappers
# (gen_gemm_examples.py) for sm_80, out of tree, on a CPU node (compiling needs no GPU). The builds run in parallel inside one
# capped step (tools/capped.sh, cap class build), one log per wrapper.
#   sbatch tacc/build_v2_gemm.slurm                        # every B4 wrapper
#   sbatch --export=ALL,WRAPPERS="cutlass14_tf32" tacc/build_v2_gemm.slurm
ROOT=$WORK/xla_a100_v2
REPO=$ROOT/repo
cd $REPO || exit 2
[ -x /opt/apps/cuda/12.8/bin/nvcc ] || { echo "no nvcc on this node type"; exit 3; }
export EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds CUDA_HOME=/opt/apps/cuda/12.8
CAP=$($ROOT/venvs/xla/bin/python -c "import json; print(json.load(open('config/environment.json'))['memory_caps']['build'])")
L=$ROOT/expert_builds/logs; mkdir -p $L
echo "node $(hostname), cap $CAP, cutlass $(git -C $ROOT/src/cutlass log -1 --format=%h)"
W=${WRAPPERS:-$(cd inputs/expert_wrappers/v2 && ls cutlass_gemm_v2e_*.cu cutlass14_tf32.cu cutlass18_affine2.cu cutlass19_canonical.cu \
   cutlass23_kreduce.cu cutlass24_grouped.cu cutlass27_3xtf32.cu cutlass47_streamk.cu cutlass47_res2.cu cute_sgemm_sm80.cu | sed 's/\.cu$//')}
echo "wrappers: $(echo $W | wc -w) [$(date -u +%T)]"
export W L
# a refused capped precheck builds nothing and leaves the previous per-wrapper logs in place, whose exit=0 lines the summary
# below would report (job 3625411, 2026-11-30): stop instead
r=$(bash tools/capped.sh $CAP $L/b4_all_$SLURM_JOB_ID.log -- bash -c \
  'for w in $W; do (bash inputs/expert_wrappers/v2/build_v2_sm80.sh $w > $L/$w.log 2>&1) & done; wait' | tail -1)
echo "$r"
echo "$r" | grep -q "precheck_failed" && { echo "capped precheck refused the build: nothing was built"; exit 5; }
for w in $W; do
  echo "--- $w: $(grep -a -E "^exit=" $L/$w.log | tail -1) $(grep -a -c "error" $L/$w.log) error lines"
  grep -a -E "HMMA|IMMA|DMMA|FFMA|error" $L/$w.log | head -4 | cut -c1-240
done
sacct -j $SLURM_JOB_ID --format=JobID,Elapsed,AllocTRES%40 -n | head -2
echo "## done [$(date -u +%T)]"
