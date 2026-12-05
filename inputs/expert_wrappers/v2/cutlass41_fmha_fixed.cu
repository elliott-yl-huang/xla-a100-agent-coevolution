// v2 wrapper of corpus unit K0287 (A51): CUTLASS example 41, fused_multihead_attention_fixed_seqlen.cu, its kernel
// unchanged: AttentionKernel<half_t, Sm80, aligned = true, kQueriesPerBlock, kKeysPerBlock, kMaxK, no dropout, no bias>
// (run_attention, :999-1015), launched through attention_kernel_batched_impl<Attention> as profile() does (:829-889), with
// the example's choice of tile by head size (main, :1081-1098): head size <= 64: 64 x 64 and kMaxK 64; <= 128: 32 x 128 and
// kMaxK 128; larger: 32 x 128 and kMaxK 65536 (output accumulator buffer, allocated once per size).
// Tensors are BMHK ([B, S, H, D], the example's layout and FlashAttention's); scale 1/sqrt(D) (:483); causal uses the
// kernel's CausalFromTopLeft (:860), which is the contract's bottom-right rule when Sq = Sk (prefill).
#include "kernel_forward.h"
#include <cuda_runtime.h>
#include <cmath>

static int g_err = 0;
static void* g_acc = nullptr;
static size_t g_acc_bytes = 0;

template <int kQ, int kK, int kMaxK>
static int launch(int B, int H, int S, int D, int causal, void const* q, void const* k, void const* v, void* o)
{
    using Attention = AttentionKernel<cutlass::half_t, cutlass::arch::Sm80, true, kQ, kK, kMaxK, false, false>;
    typename Attention::Params p;
    p.query_ptr = (cutlass::half_t*)q;
    p.key_ptr = (cutlass::half_t*)k;
    p.value_ptr = (cutlass::half_t*)v;
    p.logsumexp_ptr = nullptr;
    p.output_accum_ptr = nullptr;
    if (Attention::kNeedsOutputAccumulatorBuffer) {
        size_t need = size_t(B) * S * H * D * sizeof(typename Attention::output_accum_t);
        if (need > g_acc_bytes) {
            if (g_acc) cudaFree(g_acc);
            if (cudaMalloc(&g_acc, need) != cudaSuccess) { g_err = 2; return 2; }
            g_acc_bytes = need;
        }
        p.output_accum_ptr = (typename Attention::output_accum_t*)g_acc;
    }
    p.output_ptr = (cutlass::half_t*)o;
    p.scale = 1.0f / std::sqrt(float(D));
    p.num_heads = H;
    p.num_batches = B;
    p.head_dim = D;
    p.head_dim_value = D;
    p.num_queries = S;
    p.num_keys = S;
    if (causal) p.custom_mask_type = Attention::CausalFromTopLeft;
    p.q_strideH = D; p.k_strideH = D; p.v_strideH = D;
    p.q_strideM = H * D; p.k_strideM = H * D; p.v_strideM = H * D;
    p.q_strideB = int64_t(p.q_strideM) * S; p.k_strideB = int64_t(p.k_strideM) * S; p.v_strideB = int64_t(p.v_strideM) * S;
    p.o_strideM = D * H;
    constexpr auto kernel_fn = attention_kernel_batched_impl<Attention>;
    int smem_bytes = sizeof(typename Attention::SharedStorage);
    if (smem_bytes > 0xc000) cudaFuncSetAttribute(kernel_fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    if (!Attention::check_supported(p)) { g_err = 1; return 1; }
    kernel_fn<<<p.getBlocksGrid(), p.getThreadsGrid(), smem_bytes>>>(p);
    return cudaGetLastError() == cudaSuccess ? 0 : 4;
}

// q, k, v, o [B, S, H, D] fp16 contiguous
extern "C" int v2fmhafixed_run(int B, int H, int S, int D, int causal, void const* q, void const* k, void const* v, void* o)
{
    if (D <= 64) return launch<64, 64, 64>(B, H, S, D, causal, q, k, v, o);
    if (D <= 128) return launch<32, 128, 128>(B, H, S, D, causal, q, k, v, o);
    return launch<32, 128, 65536>(B, H, S, D, causal, q, k, v, o);
}

extern "C" int v2fmhafixed_last_error()
{
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) return int(e);
    e = cudaGetLastError();
    return e != cudaSuccess ? int(e) : g_err;
}
