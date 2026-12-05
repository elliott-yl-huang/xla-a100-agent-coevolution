// fam17 wrapper (expert_pairing_sm120, Phase 2): CUTLASS example 16's conv2d fprop, unchanged
// configuration (examples/16_ampere_tensorop_conv2dfprop/ampere_tensorop_conv2dfprop.cu:234-301:
// f16 NHWC activation, f16 KRSC filter, f32 NHWC output, f32 accumulate, Sm80 tensor-op,
// 128x128x64 / 64x64x64 / 16x8x16, 3 stages, kOptimized iterators, StrideSupport kUnity).
// Problem as the example builds it: cross-correlation, padding R/2, stride 1, dilation 1, split-K 1.
#include "cutlass/cutlass.h"
#include "cutlass/conv/kernel/default_conv2d_fprop.h"
#include "cutlass/conv/device/implicit_gemm_convolution.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include <cuda_runtime.h>
using EA = cutlass::half_t; using EB = cutlass::half_t; using EO = float; using Acc = float;
using L = cutlass::layout::TensorNHWC;
using Epi = cutlass::epilogue::thread::LinearCombination<EO, 128 / cutlass::sizeof_bits<EO>::value, Acc, float>;
using Kernel = typename cutlass::conv::kernel::DefaultConv2dFprop<EA, L, EB, L, EO, L, Acc, cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80, cutlass::gemm::GemmShape<128, 128, 64>, cutlass::gemm::GemmShape<64, 64, 64>,
    cutlass::gemm::GemmShape<16, 8, 16>, Epi, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 3,
    cutlass::arch::OpMultiplyAdd, cutlass::conv::IteratorAlgorithm::kOptimized, cutlass::conv::StrideSupport::kUnity>::Kernel;
using Conv = cutlass::conv::device::ImplicitGemmConvolution<Kernel>;
static void* g_ws = nullptr;
static size_t g_ws_bytes = 0;

extern "C" int fam17_conv(int N, int H, int W, int C, int K, int R, void const* x, void const* w, void* y)
{
    cutlass::Tensor4DCoord in(N, H, W, C), flt(K, R, R, C), pad(R / 2, R / 2, R / 2, R / 2);
    cutlass::MatrixCoord stride(1, 1), dil(1, 1);
    cutlass::Tensor4DCoord out(N, (H + 2 * (R / 2) - R) + 1, (W + 2 * (R / 2) - R) + 1, K);
    cutlass::conv::Conv2dProblemSize ps(in, flt, pad, stride, dil, out, cutlass::conv::Mode::kCrossCorrelation, 1);
    typename Conv::Arguments args{ps,
        {static_cast<EA*>(const_cast<void*>(x)), L::packed(in)}, {static_cast<EB*>(const_cast<void*>(w)), L::packed(flt)},
        {static_cast<EO*>(y), L::packed(out)}, {static_cast<EO*>(y), L::packed(out)}, {1.f, 0.f}};
    Conv op;
    if (op.can_implement(args) != cutlass::Status::kSuccess) return 1;
    size_t ws = op.get_workspace_size(args);
    if (ws > g_ws_bytes) {
        if (g_ws) cudaFree(g_ws);
        if (cudaMalloc(&g_ws, ws) != cudaSuccess) return 2;
        g_ws_bytes = ws;
    }
    if (op.initialize(args, g_ws) != cutlass::Status::kSuccess) return 3;
    return op() == cutlass::Status::kSuccess ? 0 : 4;
}

extern "C" int fam17_last_error()
{
    cudaError_t e = cudaDeviceSynchronize();
    return e != cudaSuccess ? int(e) : int(cudaGetLastError());
}
