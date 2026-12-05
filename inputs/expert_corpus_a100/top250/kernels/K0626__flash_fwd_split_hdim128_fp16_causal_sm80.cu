// K0626  flash_fwd_split_hdim128_fp16_causal_sm80
// Source: FlashAttention Dao-AILab/flash-attention @ cc7b69d4b671, csrc/flash_attn/src/flash_fwd_split_hdim128_fp16_causal_sm80.cu line 1
// Selected for the XLA v2 corpus by tools/corpus/select_top250.py. Read-only copy of upstream text; licence as upstream.
// A100 tile from the launch template: {"kBlockM": 64, "kBlockN": 128, "warps": 4}

// Copyright (c) 2024, Tri Dao.
// Splitting the different head dimensions to different files to speed up compilation.
// This file is auto-generated. See "generate_kernels.py"
#include "namespace_config.h"
#include "flash_fwd_launch_template.h"

namespace FLASH_NAMESPACE {

// The num_splits==1 blocksize-aligned tree is instantiated in its own translation unit
// (flash_fwd_split_align_*.cu) so it compiles in parallel; declare it extern so
// the dispatch below references it instead of re-instantiating.
extern template void run_mha_fwd_splitkv_align<cutlass::half_t, 128, true>(Flash_fwd_params &params, cudaStream_t stream);

template void run_mha_fwd_splitkv_dispatch<cutlass::half_t, 128, true>(Flash_fwd_params &params, cudaStream_t stream);

} // namespace FLASH_NAMESPACE