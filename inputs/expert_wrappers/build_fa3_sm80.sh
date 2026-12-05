#!/bin/bash
# Build FlashAttention-3's own extension module (hopper/) for the A100: its sm_80 kernels only, out of tree.
# Gate G1 of the v2 pairing for the FA3 units of the corpus (instantiations/*_sm80.cu). No file of the expert
# is changed and none of its scripts is run: hopper/setup.py is read as text, for its source lists and flags.
#
#   EXPERT_SOURCES=<clones> EXPERT_BUILDS=<out dir> TORCH_PY=<python of the main venv> [JOBS=32] \
#       bash inputs/expert_wrappers/build_fa3_sm80.sh
#
# What is built, as setup.py builds it with its default feature set (no FLASH_ATTENTION_DISABLE_* variable):
#   - flash_api_stable.cpp: setup.py takes it for torch >= 2.9.0.dev20250830 (the main venv has 2.14.1), with
#     the C++ flags it gives that file: -O3 -std=c++17 -DPy_LIMITED_API=0x03090000 -DTORCH_TARGET_VERSION=...;
#   - setup.py's lists sources_fwd_sm80 (hdim 64/96/128/192/256 x bf16/fp16 x paged x split, "softcapall"
#     files: 40) and sources_bwd_sm80 (hdim x dtype x softcap: 20), plus flash_fwd_combine.cu and
#     flash_prepare_scheduler.cu, each with setup.py's nvcc flags;
#   - code target: setup.py compiles *_sm80.cu for sm_80 (it swaps its sm_90a flag for
#     arch=compute_80,code=sm_80) and the two shared .cu files for sm_80 and sm_90a; here every .cu gets
#     sm_80 only.
# Not built: the sm_90 instantiations. The dispatcher (static_switch.h ARCH_SWITCH) still names them, so the
# module is linked with those symbols undefined (allowed for a shared object) and must be loaded with lazy
# binding (RTLD_LAZY; tools/harness/references_v2.py does). On an sm_80 device ARCH_SWITCH takes the Arch=80
# branch (ARCH < 90 -> 80), whose symbols are all defined here, so no sm_90 symbol is ever called; were one
# called, the process would stop with "symbol lookup error", never compute a wrong result. build.json lists
# the undefined kernel symbols, which must all be Arch=90 ones.
#
# Needs $EXPERT_SOURCES/flash-attention (the pinned clone) and $EXPERT_SOURCES/cutlass-fa2 (CUTLASS at the
# commit FlashAttention pins as csrc/cutlass; hopper/setup.py includes ../csrc/cutlass/include).
# Writes $EXPERT_BUILDS/flash_attn3_sm80/flash_attn_3_C.so and build.json. Objects stay under obj/, so an
# interrupted build continues. Run inside a job, through tools/capped.sh.
set -u
: "${EXPERT_SOURCES:?set EXPERT_SOURCES to the directory that holds the clones}"
: "${EXPERT_BUILDS:?set EXPERT_BUILDS}"
: "${TORCH_PY:?set TORCH_PY to the python of the environment whose torch the module is built for}"
CUDA=${CUDA_HOME:-/opt/apps/cuda/12.8}
JOBS=${JOBS:-32}
FA=$EXPERT_SOURCES/flash-attention
HP=$FA/hopper
CU=$EXPERT_SOURCES/cutlass-fa2
OUT=$EXPERT_BUILDS/flash_attn3_sm80
OBJ=$OUT/obj
for f in "$HP/setup.py" "$HP/flash_api_stable.cpp" "$HP/flash_fwd_combine.cu" "$HP/flash_prepare_scheduler.cu" "$CU/include/cute/tensor.hpp" "$CUDA/bin/nvcc"; do
  [ -e "$f" ] || { echo "missing: $f"; exit 2; }
done
mkdir -p "$OBJ" || exit 2
want_cu=$(git -C "$FA" ls-tree HEAD csrc/cutlass | awk '{print $3}')
have_cu=$(git -C "$CU" rev-parse HEAD)
[ -n "$want_cu" ] && [ "$want_cu" = "$have_cu" ] || { echo "cutlass-fa2 is at $have_cu, FlashAttention pins $want_cu"; exit 2; }

# setup.py, read as text: the lists and flags this script reproduces must still be the ones it has.
S=$HP/setup.py
need() { grep -qF -- "$1" "$S" || { echo "setup.py no longer has: $1 -- reread it before building"; exit 2; }; }
need 'sources_fwd_sm80 = [f"instantiations/flash_fwd_hdim{hdim}_{dtype}{paged}{split}{softcap}_sm80.cu"'
need 'for hdim, dtype, split, paged, softcap in itertools.product(HEAD_DIMENSIONS_FWD_SM80, DTYPE_FWD_SM80, SPLIT, PAGEDKV, SOFTCAP_ALL)]'
need 'sources_bwd_sm80 = [f"instantiations/flash_bwd_hdim{hdim}_{dtype}{softcap}_sm80.cu"'
need 'SOFTCAP_ALL = [""] if DISABLE_SOFTCAP else ["_softcapall"]'
need 'target_version = parse("2.9.0.dev20250830")'
need 'stable_args = ["-DTORCH_TARGET_VERSION=0x0209000000000000"]'
need '"cxx": ["-O3", "-std=c++17", "-DPy_LIMITED_API=0x03090000"] + stable_args + feature_args,'
for f in '"-O3",' '"-std=c++17",' '"--ftemplate-backtrace-limit=0",' '"--use_fast_math",' '"--resource-usage",' '"-lineinfo",' \
         '"-DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED",' '"-DCUTLASS_ENABLE_GDC_FOR_SM90",' '"-DCUTLASS_DEBUG_TRACE_LEVEL=0",' '"-DNDEBUG",'; do
  need "$f"
done
need 'nvcc_threads = os.getenv("NVCC_THREADS") or "2"'
SRCS="flash_api_stable.cpp"
for hdim in 64 96 128 192 256; do for dtype in bf16 fp16; do for split in "" _split; do for paged in "" _paged; do
  SRCS="$SRCS instantiations/flash_fwd_hdim${hdim}_${dtype}${paged}${split}_softcapall_sm80.cu"
done; done; done; done
for hdim in 64 96 128 192 256; do for dtype in bf16 fp16; do for softcap in "" _softcap; do
  SRCS="$SRCS instantiations/flash_bwd_hdim${hdim}_${dtype}${softcap}_sm80.cu"
done; done; done
SRCS="$SRCS flash_fwd_combine.cu flash_prepare_scheduler.cu"
n_src=$(echo $SRCS | wc -w)
for s in $SRCS; do [ -f "$HP/$s" ] || { echo "missing source $s"; exit 2; }; done
[ "$n_src" -eq 63 ] || { echo "expected 63 sources, have $n_src"; exit 2; }

H=$(cd "$(dirname "$0")" && pwd)
eval "$("$TORCH_PY" -I "$H/torch_build_info.py")" || exit 2
[ -f "$TORCH_INC/torch/csrc/stable/library.h" ] && [ -f "$PY_INC/Python.h" ] || { echo "torch stable headers or Python headers not found"; exit 2; }
# torch.utils.cpp_extension's CUDAExtension adds these for every extension; setup.py does not undo them
TORCH_NVCC="-D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr"
DEFS="-DTORCH_API_INCLUDE_EXTENSION_H -DTORCH_EXTENSION_NAME=_C -D_GLIBCXX_USE_CXX11_ABI=$CXX11_ABI"
INCS="-I$HP -I$CU/include -I$TORCH_INC -I$TORCH_INC/torch/csrc/api/include -I$CUDA/include -I$PY_INC"
NVCC_FLAGS="--threads 2 -O3 -std=c++17 --ftemplate-backtrace-limit=0 --use_fast_math --resource-usage -lineinfo -DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED -DCUTLASS_ENABLE_GDC_FOR_SM90 -DCUTLASS_DEBUG_TRACE_LEVEL=0 -DNDEBUG -gencode arch=compute_80,code=sm_80 $TORCH_NVCC --compiler-options -fPIC"
CXX_FLAGS="-O3 -std=c++17 -DPy_LIMITED_API=0x03090000 -DTORCH_TARGET_VERSION=0x0209000000000000 -fPIC"
echo "FlashAttention $(git -C "$FA" rev-parse HEAD) | cutlass $have_cu | torch $TORCH_VERSION (cxx11 abi $CXX11_ABI)"
echo "nvcc: $("$CUDA/bin/nvcc" --version | grep release) | host: $(g++ --version | head -1) | jobs: $JOBS | sources: $n_src"
echo "nvcc flags: $NVCC_FLAGS"

compile_one() {
  local src=$1 name o
  name=$(basename "${src%.*}"); o=$OBJ/$name.o
  [ -f "$o.done" ] && return 0
  if [ "${src##*.}" = cu ]; then
    "$CUDA/bin/nvcc" -c "$HP/$src" -o "$o" $NVCC_FLAGS $DEFS $INCS > "$OBJ/$name.log" 2>&1
  else
    g++ -c "$HP/$src" -o "$o" $CXX_FLAGS $DEFS $INCS > "$OBJ/$name.log" 2>&1
  fi
  local rc=$?
  [ $rc -eq 0 ] && touch "$o.done" || echo "FAILED $src (rc=$rc): $(grep -m1 -i "error" "$OBJ/$name.log" | cut -c1-300)"
  return $rc
}
export -f compile_one
export HP CU OBJ CUDA NVCC_FLAGS CXX_FLAGS DEFS INCS

start=$(date +%s)
echo $SRCS | tr ' ' '\n' | xargs -P "$JOBS" -I{} bash -c 'compile_one "$1"' _ {}
n_done=$(ls "$OBJ"/*.o.done 2>/dev/null | wc -l)
echo "objects: $n_done of $n_src after $(( $(date +%s) - start )) s"
[ "$n_done" -eq "$n_src" ] || { echo "the build is incomplete; run again to continue (logs in $OBJ)"; exit 1; }

g++ -shared -o "$OUT/flash_attn_3_C.so.tmp" "$OBJ"/*.o -L"$TORCH_LIB" -lc10 -ltorch -ltorch_cpu -lc10_cuda -ltorch_cuda \
    -L"$CUDA/lib64" -lcudart -Wl,-rpath,"$TORCH_LIB" > "$OUT/link.log" 2>&1 || { echo "link failed: $(tail -3 "$OUT/link.log" | cut -c1-400)"; exit 1; }
mv "$OUT/flash_attn_3_C.so.tmp" "$OUT/flash_attn_3_C.so"
sha=$(sha256sum "$OUT/flash_attn_3_C.so" | cut -d" " -f1)
nm -D --undefined-only "$OUT/flash_attn_3_C.so" | c++filt | grep -E "run_mha_(fwd|bwd)_<" > "$OUT/undefined_kernels.txt"
n_undef=$(wc -l < "$OUT/undefined_kernels.txt")
n_undef_not90=$(grep -vc "run_mha_[a-z]*_<90," "$OUT/undefined_kernels.txt")
hmma=$("$CUDA/bin/cuobjdump" -sass "$OBJ/flash_fwd_hdim128_fp16_softcapall_sm80.o" 2>/dev/null | grep -c "HMMA")
cat > "$OUT/build.json" <<JSON
{
 "built_utc": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
 "module": "flash_attn_3_C.so",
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
 "undefined_kernel_symbols": $n_undef,
 "undefined_kernel_symbols_not_arch90": $n_undef_not90,
 "hmma_instructions_in_flash_fwd_hdim128_fp16_softcapall_sm80": $hmma,
 "build_seconds": $(( $(date +%s) - start ))
}
JSON
cat "$OUT/build.json"
[ "$n_undef_not90" -eq 0 ] || { echo "an undefined kernel symbol is not an Arch=90 one: see $OUT/undefined_kernels.txt"; exit 1; }
