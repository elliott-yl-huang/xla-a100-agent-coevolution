#!/bin/bash
#SBATCH -J xla_cutlass
#SBATCH -p vm-small
#SBATCH -N 1
#SBATCH -n 16
#SBATCH -t 00:30:00
#SBATCH -A ASC26098
#SBATCH -o /work/11944/elliott_yl_huang/ls6/xla_a100/logs/cutlass.%j.out
# Gate G1 on a CPU node: build CUTLASS expert wrappers for sm_80 (inputs/expert_wrappers/build_sm80.sh) before a
# pairing job, so that a compile error costs no GPU time. Out of tree, one compile at a time, through
# tools/capped.sh. A wrapper whose library already exists is not rebuilt (move the old one away first, never
# overwrite a library a pairing record names).
#   sbatch --export=ALL,FAMILIES="fam04 fam14" tacc/build_expert_cutlass.slurm
ROOT=$WORK/xla_a100
REPO=$ROOT/repo
: "${FAMILIES:?set FAMILIES}"
CAP=${CAP:-24G}
unset OMP_NUM_THREADS
module load cuda/12.8 > /dev/null 2>&1
cd $REPO || exit 2
sec() { echo; echo "######## $* [$(date -u +%T)]"; }
sec "node"; hostname; echo "cores $(nproc --all)"; free -g | sed -n 2p
[ -x /opt/apps/cuda/12.8/bin/nvcc ] || { echo "no nvcc (/opt/apps/cuda/12.8) on this node"; exit 3; }
/opt/apps/cuda/12.8/bin/nvcc --version | tail -2
export EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds CUDA_HOME=/opt/apps/cuda/12.8
LOGD=$ROOT/expert_builds/cutlass_pairing/build_logs; mkdir -p $LOGD
for f in $FAMILIES; do
  sec "build $f"
  if [ -f $EXPERT_BUILDS/cutlass_pairing/libcutlass_$f.so ]; then echo "exists, not rebuilt"; ls -la $EXPERT_BUILDS/cutlass_pairing/libcutlass_$f.so; continue; fi
  sha256sum inputs/expert_wrappers/$f/cutlass_$f.cu inputs/expert_wrappers/build_sm80.sh
  bash tools/capped.sh $CAP $LOGD/build_$f.$SLURM_JOB_ID.log -- bash inputs/expert_wrappers/build_sm80.sh $f
  echo "rc=$?"
  grep -a -v "^CAPPED start" $LOGD/build_$f.$SLURM_JOB_ID.log | grep -a -E "error|exit=|sha256|libcutlass|HMMA|warning: .*fam" | head -40 | cut -c1-400
done
sec "SASS of the new libraries: FFMA and tensor-core instruction counts"
for f in $FAMILIES; do
  L=$EXPERT_BUILDS/cutlass_pairing/libcutlass_$f.so; [ -f $L ] || continue
  echo "$f: $(/opt/apps/cuda/12.8/bin/cuobjdump -sass $L 2>/dev/null | grep -c -E '\bFFMA\b') FFMA, $(/opt/apps/cuda/12.8/bin/cuobjdump -sass $L 2>/dev/null | grep -c -E 'HMMA') HMMA, kernels: $(/opt/apps/cuda/12.8/bin/cuobjdump -sass $L 2>/dev/null | grep -c 'Function :')"
done
sec "done"
