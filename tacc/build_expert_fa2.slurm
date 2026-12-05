#!/bin/bash
#SBATCH -J v2_fa2
#SBATCH -p development
#SBATCH -N 1
#SBATCH -n 128
#SBATCH -t 01:30:00
#SBATCH -A ASC26098
#SBATCH -o /work/11944/elliott_yl_huang/ls6/xla_a100_v2/logs/fa2.%j.out
# Gate G1 for the attention families (fam20, fam11, fam09): builds FlashAttention-2's own extension
# module for sm_80, out of tree (inputs/expert_wrappers/build_fa2_sm80.sh). A CPU node: compiling needs
# no GPU. Resumable: finished objects are kept, so a job that ran out of time is simply submitted again.
#   sbatch tacc/build_expert_fa2.slurm                          # 24 compiles at a time
#   sbatch --export=ALL,JOBS=12 tacc/build_expert_fa2.slurm     # after a step went over its memory cap
ROOT=$WORK/xla_a100_v2
REPO=$ROOT/repo
unset OMP_NUM_THREADS
module load gcc/11.2.0 > /dev/null 2>&1      # torch 2.14 headers need C++20; the default g++ 9.4 has only -std=c++2a
cd $REPO || exit 2
sec() { echo; echo "######## $* [$(date -u +%T)]"; }
sec "node"; hostname; echo "cores $(nproc --all)"; free -g | sed -n 2p; g++ --version | head -1
[ -x /opt/apps/cuda/12.8/bin/nvcc ] || { echo "no nvcc (/opt/apps/cuda/12.8) on this node type: build on a GPU node instead"; exit 3; }
OUT=$ROOT/expert_builds/flash_attn_sm80; mkdir -p $OUT
CAP=$($ROOT/venvs/xla/bin/python -c "import json; print(json.load(open('config/environment.json'))['memory_caps']['build'])")
sec "build (cap $CAP, ${JOBS:-24} compiles at a time)"
EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds TORCH_PY=$ROOT/venvs/main/bin/python JOBS=${JOBS:-24} CUDA_HOME=/opt/apps/cuda/12.8 \
  bash tools/capped.sh $CAP $OUT/build.capped.$SLURM_JOB_ID.log -- bash inputs/expert_wrappers/build_fa2_sm80.sh
echo "rc=$?"
sec "build output"; grep -a -v "^CAPPED start" $OUT/build.capped.$SLURM_JOB_ID.log | tail -40 | cut -c1-600
sec "libstdc++ symbol versions of this node's default runtime"; strings /lib64/libstdc++.so.6 2>/dev/null | grep "^GLIBCXX_3.4.2\|^GLIBCXX_3.4.3" | sort -V | tail -3 | tr '\n' ' '; echo
ls -la $OUT | head; ls $OUT/obj 2>/dev/null | grep -c "\.o\.done$"
sec "SU usage of this job so far"; sacct -j $SLURM_JOB_ID --format=JobID,Elapsed,AllocTRES%40 -n | head -2
sec "done"
