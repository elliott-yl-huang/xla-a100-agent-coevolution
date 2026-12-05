#!/bin/bash
# Build FlashAttention-2's own extension module for the A100 (sm_80), out of tree. Gate G1 of a pairing
# for the attention families (fam20, fam11, fam09). No file of the expert is changed, and none of its
# scripts is run: its setup.py is read as text, for the list of sources and the compiler flags.
#
#   EXPERT_SOURCES=<clones> EXPERT_BUILDS=<out dir> TORCH_PY=<python of the main venv> [JOBS=24] \
#       bash inputs/expert_wrappers/build_fa2_sm80.sh
#
# What is built: csrc/flash_attn/flash_api.cpp and the 96 kernel instantiations that setup.py lists for
# the module flash_attn_2_cuda, with the flags setup.py gives the host compiler and nvcc, and one code
# target: -gencode arch=compute_80,code=sm_80. The module is the library's own entry point (fwd, bwd,
# fwd_kvcache); tools/harness/references.py calls it the way flash_attn_interface.py does.
#
# Needs
#   $EXPERT_SOURCES/flash-attention   the pinned clone (third_party/SOURCES.lock.json)
#   $EXPERT_SOURCES/cutlass-fa2       CUTLASS at the commit FlashAttention pins as its submodule
#                                     csrc/cutlass (the clone's submodule is not checked out, so that
#                                     nothing is written into the expert tree)
#   nvcc, and a host g++ with C++20: torch 2.13 and later require it of extensions (setup.py says so)
# Writes $EXPERT_BUILDS/flash_attn_sm80/flash_attn_2_cuda.so and build.json. Objects stay under obj/,
# so an interrupted build continues where it stopped. Run inside a job, through tools/capped.sh.
set -u
: "${EXPERT_SOURCES:?set EXPERT_SOURCES to the directory that holds the clones}"
: "${EXPERT_BUILDS:?set EXPERT_BUILDS}"
: "${TORCH_PY:?set TORCH_PY to the python of the environment whose torch the module is built for}"
CUDA=${CUDA_HOME:-/opt/apps/cuda/12.8}
JOBS=${JOBS:-24}
FA=$EXPERT_SOURCES/flash-attention
CU=$EXPERT_SOURCES/cutlass-fa2
OUT=$EXPERT_BUILDS/flash_attn_sm80
OBJ=$OUT/obj
for f in "$FA/setup.py" "$FA/csrc/flash_attn/flash_api.cpp" "$CU/include/cute/tensor.hpp" "$CUDA/bin/nvcc"; do
  [ -e "$f" ] || { echo "missing: $f"; exit 2; }
done
mkdir -p "$OBJ" || exit 2

# The commit of the CUTLASS clone must be the one the FlashAttention commit pins.
want_cu=$(git -C "$FA" ls-tree HEAD csrc/cutlass | awk '{print $3}')
have_cu=$(git -C "$CU" rev-parse HEAD)
[ -n "$want_cu" ] && [ "$want_cu" = "$have_cu" ] || { echo "cutlass-fa2 is at $have_cu, FlashAttention pins $want_cu"; exit 2; }

# Sources and flags, read from setup.py as text.
SRCS=$(sed -n '/name="flash_attn_2_cuda"/,/extra_compile_args/p' "$FA/setup.py" | grep -o '"csrc/flash_attn/[^"]*"' | tr -d '"')
n_src=$(echo "$SRCS" | wc -l)
[ "$n_src" -eq 97 ] || { echo "expected flash_api.cpp and 96 instantiations in setup.py, found $n_src entries"; exit 2; }
for f in -O3 -U__CUDA_NO_HALF_OPERATORS__ -U__CUDA_NO_HALF_CONVERSIONS__ -U__CUDA_NO_HALF2_OPERATORS__ \
         -U__CUDA_NO_BFLOAT16_CONVERSIONS__ --expt-relaxed-constexpr --expt-extended-lambda --use_fast_math; do
  grep -q -- "\"$f\"" "$FA/setup.py" || { echo "setup.py no longer lists the nvcc flag $f: reread it before building"; exit 2; }
done
grep -q 'cxx_standard = "c++20" if (TORCH_MAJOR, TORCH_MINOR) >= (2, 13) else "c++17"' "$FA/setup.py" \
  || { echo "setup.py's rule for the C++ standard changed: reread it before building"; exit 2; }

# torch's side of the build: headers, libraries and ABI of the environment the module is loaded into.
H=$(cd "$(dirname "$0")" && pwd)
eval "$("$TORCH_PY" -I "$H/torch_build_info.py")" || exit 2
[ -f "$TORCH_INC/ATen/cuda/CUDAContext.h" ] && [ -f "$PY_INC/Python.h" ] || { echo "torch or Python headers not found"; exit 2; }

DEFS="-DTORCH_API_INCLUDE_EXTENSION_H -DTORCH_EXTENSION_NAME=flash_attn_2_cuda -D_GLIBCXX_USE_CXX11_ABI=$CXX11_ABI $PYBIND_ABI"
INCS="-I$FA/csrc/flash_attn -I$FA/csrc/flash_attn/src -I$CU/include -I$TORCH_INC -I$TORCH_INC/torch/csrc/api/include -I$CUDA/include -I$PY_INC"
NVCC_FLAGS="-O3 -std=$CXX_STD -U__CUDA_NO_HALF_OPERATORS__ -U__CUDA_NO_HALF_CONVERSIONS__ -U__CUDA_NO_HALF2_OPERATORS__ -U__CUDA_NO_BFLOAT16_CONVERSIONS__ --expt-relaxed-constexpr --expt-extended-lambda --use_fast_math -gencode arch=compute_80,code=sm_80 --compiler-options -fPIC"
CXX_FLAGS="-O3 -std=$CXX_STD -fPIC"
echo "FlashAttention $(git -C "$FA" rev-parse HEAD) | cutlass $have_cu | torch $TORCH_VERSION (cxx11 abi $CXX11_ABI) | -std=$CXX_STD"
echo "nvcc: $("$CUDA/bin/nvcc" --version | grep release) | host: $(g++ --version | head -1) | jobs: $JOBS"
echo "nvcc flags: $NVCC_FLAGS"

compile_one() {   # one translation unit; its object is final only once the .done marker exists
  local src=$1 name o
  name=$(basename "${src%.*}"); o=$OBJ/$name.o
  [ -f "$o.done" ] && return 0
  if [ "${src##*.}" = cu ]; then
    "$CUDA/bin/nvcc" -c "$FA/$src" -o "$o" $NVCC_FLAGS $DEFS $INCS > "$OBJ/$name.log" 2>&1
  else
    g++ -c "$FA/$src" -o "$o" $CXX_FLAGS $DEFS $INCS > "$OBJ/$name.log" 2>&1
  fi
  local rc=$?
  [ $rc -eq 0 ] && touch "$o.done" || echo "FAILED $src (rc=$rc): $(grep -m1 -i "error" "$OBJ/$name.log" | cut -c1-300)"
  return $rc
}
export -f compile_one
export FA CU OBJ CUDA NVCC_FLAGS CXX_FLAGS DEFS INCS

start=$(date +%s)
echo "$SRCS" | xargs -P "$JOBS" -I{} bash -c 'compile_one "$1"' _ {}
n_done=$(ls "$OBJ"/*.o.done 2>/dev/null | wc -l)
echo "objects: $n_done of $n_src after $(( $(date +%s) - start )) s"
[ "$n_done" -eq "$n_src" ] || { echo "the build is incomplete; run again to continue (logs in $OBJ)"; exit 1; }

g++ -shared -o "$OUT/flash_attn_2_cuda.so.tmp" "$OBJ"/*.o -L"$TORCH_LIB" -lc10 -ltorch -ltorch_cpu -ltorch_python -lc10_cuda -ltorch_cuda \
    -L"$CUDA/lib64" -lcudart -Wl,-rpath,"$TORCH_LIB" > "$OUT/link.log" 2>&1 || { echo "link failed: $(tail -3 "$OUT/link.log" | cut -c1-400)"; exit 1; }
mv "$OUT/flash_attn_2_cuda.so.tmp" "$OUT/flash_attn_2_cuda.so"
sha=$(sha256sum "$OUT/flash_attn_2_cuda.so" | cut -d" " -f1)
glibcxx=$(objdump -T "$OUT/flash_attn_2_cuda.so" | grep -o "GLIBCXX_[0-9.]*" | sort -V | tail -1)
hmma=$("$CUDA/bin/cuobjdump" -sass "$OBJ/flash_bwd_hdim128_fp16_sm80.o" 2>/dev/null | grep -c "HMMA")
cat > "$OUT/build.json" <<JSON
{
 "built_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
 "module": "flash_attn_2_cuda.so",
 "sha256": "$sha",
 "flash_attention_commit": "$(git -C "$FA" rev-parse HEAD)",
 "cutlass_commit": "$have_cu",
 "sources": $n_src,
 "torch": "$TORCH_VERSION",
 "nvcc": "$("$CUDA/bin/nvcc" --version | grep -o "release [0-9.]*")",
 "host_compiler": "$(g++ --version | head -1)",
 "nvcc_flags": "$NVCC_FLAGS",
 "cxx_flags": "$CXX_FLAGS",
 "code_targets": ["sm_80"],
 "newest_libstdcxx_symbol_version_needed": "$glibcxx",
 "hmma_instructions_in_flash_bwd_hdim128_fp16_sm80": $hmma,
 "build_seconds": $(( $(date +%s) - start ))
}
JSON
cat "$OUT/build.json"
