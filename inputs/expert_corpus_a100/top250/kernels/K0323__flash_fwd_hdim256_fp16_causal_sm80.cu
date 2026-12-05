// K0323  flash_fwd_hdim256_fp16_causal_sm80
// Source: FlashAttention Dao-AILab/flash-attention @ cc7b69d4b671, csrc/flash_attn/src/flash_fwd_hdim256_fp16_causal_sm80.cu line 1
// Selected for the XLA v2 corpus by tools/corpus/select_top250.py. Read-only copy of upstream text; licence as upstream.
// A100 tile from the launch template: {"kBlockM": 128, "kBlockN": 64, "warps": 8}

// Copyright (c) 2024, Tri Dao.
// Splitting the different head dimensions to different files to speed up compilation.
// This file is auto-generated. See "generate_kernels.py"
#include "namespace_config.h"
#include "flash_fwd_launch_template.h"

namespace FLASH_NAMESPACE {

template<>
void run_mha_fwd_<cutlass::half_t, 256, true>(Flash_fwd_params &params, cudaStream_t stream) {
    run_mha_fwd_hdim256<cutlass::half_t, true>(params, stream);
}

} // namespace FLASH_NAMESPACE