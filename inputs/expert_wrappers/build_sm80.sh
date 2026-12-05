#!/bin/bash
# Build one CUTLASS expert wrapper for the A100 (sm_80) as a shared library. Gate G1 of a pairing:
# the expert's own source is not changed; the wrapper instantiates one of its kernels through
# public template parameters. Run inside a job, through tools/capped.sh (cap class "build").
#
#   EXPERT_SOURCES=<clones> EXPERT_BUILDS=<out dir> bash inputs/expert_wrappers/build_sm80.sh fam01
#
# Writes $EXPERT_BUILDS/cutlass_pairing/libcutlass_<family>.so and prints its sha256 and the
# tensor-core instructions found in its device code.
set -u
fam=${1:?usage: build_sm80.sh <family>}
: "${EXPERT_SOURCES:?set EXPERT_SOURCES to the directory that holds the cutlass clone}"
: "${EXPERT_BUILDS:?set EXPERT_BUILDS}"
CUDA=${CUDA_HOME:-/opt/apps/cuda/12.8}
CU=$EXPERT_SOURCES/cutlass
H=$(cd "$(dirname "$0")" && pwd)
SRC=$H/$fam/cutlass_$fam.cu
[ -f "$SRC" ] || { echo "no wrapper source $SRC"; exit 2; }
O=$EXPERT_BUILDS/cutlass_pairing; mkdir -p "$O"
EXTRA=""
[ "$fam" = fam16 ] && EXTRA="-I$CU/examples/35_gemm_softmax"   # gemm_with_softmax.h lives with the example
[ "$fam" = fam04 ] && EXTRA="-I$CU/test/unit/gemm/device"      # default_gemm_configuration.hpp: unit K0447's own configuration
CMD="$CUDA/bin/nvcc -I$CU/include -I$CU/examples/common -I$CU/tools/util/include $EXTRA -isystem $CUDA/include -O3 -DNDEBUG -std=c++17 -arch=sm_80 -Xcompiler=-fPIC -DCUTLASS_ENABLE_TENSOR_CORE_MMA=1 --expt-relaxed-constexpr -shared $SRC -o $O/libcutlass_$fam.so"
echo "cmd: $CMD"; start=$(date +%s); $CMD; rc=$?; echo "exit=$rc seconds=$(($(date +%s)-start))"
if [ $rc -eq 0 ]; then
  sha256sum "$O/libcutlass_$fam.so"
  "$CUDA/bin/cuobjdump" -sass "$O/libcutlass_$fam.so" 2>/dev/null | grep -oE "HMMA\.[0-9A-Z.]+" | sort | uniq -c
fi
exit $rc
