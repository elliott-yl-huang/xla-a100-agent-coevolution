#!/bin/bash
# Build one v2 CUTLASS expert wrapper (inputs/expert_wrappers/v2/<name>.cu) for the A100 (sm_80) as a shared
# library: gate G1 of the v2 pairing. The expert's own sources are not changed; the wrapper instantiates the
# corpus unit's kernel through its public template parameters (each wrapper's header says which lines).
# Flags as v1's build_sm80.sh. Run inside a job, through tools/capped.sh.
#   EXPERT_SOURCES=<clones> EXPERT_BUILDS=<out dir> bash inputs/expert_wrappers/v2/build_v2_sm80.sh cutlass45_swiglu
# Writes $EXPERT_BUILDS/cutlass_v2/lib<name>.so and prints its sha256 and the tensor-core instructions it holds.
set -u
name=${1:?usage: build_v2_sm80.sh <wrapper name>}
: "${EXPERT_SOURCES:?}"; : "${EXPERT_BUILDS:?}"
CUDA=${CUDA_HOME:-/opt/apps/cuda/12.8}
CU=$EXPERT_SOURCES/cutlass
H=$(cd "$(dirname "$0")" && pwd)
SRC=$H/$name.cu
[ -f "$SRC" ] || { echo "no wrapper source $SRC"; exit 2; }
case $name in   # the example directory whose headers the wrapper includes
  cutlass45_*) EX=45_dual_gemm ;;
  cutlass37_*) EX=37_gemm_layernorm_gemm_fusion ;;
  cutlass39_*) EX=39_gemm_permute ;;
  cutlass36_*) EX=36_gather_scatter_fusion ;;
  cutlass41_*) EX=41_fused_multi_head_attention ;;
  cutlass35_*) EX=35_gemm_softmax ;;
  cutlass13_*) EX=13_two_tensor_op_fusion ;;   # batches B3 and B5: the fused two-conv and two-GEMM kernels' headers
  cutlass59_*) EX=59_ampere_gather_scatter_conv ;;   # batch B5: the CuTe gather/scatter convolution kernel's header
  cutlass_gemm_*) EX=""; TINC="-I$CU/test/unit/gemm/device" ;;   # batch B4: the 3.x tests' default_gemm_configuration.hpp
  *) EX="" ;;
esac
O=$EXPERT_BUILDS/cutlass_v2; mkdir -p "$O"
EXTRA=""; [ -n "$EX" ] && EXTRA="-I$CU/examples/$EX"
EXTRA="$EXTRA ${TINC:-}"
CMD="$CUDA/bin/nvcc -I$CU/include -I$CU/examples/common -I$CU/tools/util/include $EXTRA -isystem $CUDA/include -O3 -DNDEBUG -std=c++17 -arch=sm_80 -Xcompiler=-fPIC -DCUTLASS_ENABLE_TENSOR_CORE_MMA=1 --expt-relaxed-constexpr -shared $SRC -o $O/lib$name.so"
echo "cmd: $CMD"; start=$(date +%s); $CMD; rc=$?; echo "exit=$rc seconds=$(($(date +%s)-start))"
if [ $rc -eq 0 ]; then
  sha256sum "$O/lib$name.so"
  "$CUDA/bin/cuobjdump" -sass "$O/lib$name.so" 2>/dev/null | grep -oE "HMMA\.[0-9A-Z.]+" | sort | uniq -c
fi
exit $rc
