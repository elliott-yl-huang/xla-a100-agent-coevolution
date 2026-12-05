// fam19 wrapper (expert_pairing_sm120, Phase 2): CUTLASS example 34's transposed conv2d computed as a
// strided conv2d Dgrad (examples/34_transposed_conv2d/34_transposed_conv2d.cu:63-128). Tile
// configuration unchanged: Sm80 tensor-op, 128x128x32 / 64x64x32 / 16x8x16, 3 stages,
// StridedDgradIdentityThreadblockSwizzle<1>, kOptimized iterators, StrideSupport kStrided.
// Amendment 4 (A4.1): ElementAccumulator and the epilogue compute type are float (the example uses
// half_t, and passes the accumulator type as the output type); the output element stays half_t, the
// example's tensor_d type.
// Problem as the example builds it (:261-266, :468-476): stride 2, dilation 1, padding R/2 (R in {1, 3}),
// output_padding 1, so P = 2H and Q = 2W; filter [C, R, R, K] (CRSK); problem size
// Conv2dProblemSize(output_size, filter_size, padding, stride, dilation, input_size, kCrossCorrelation).
#include "cutlass/cutlass.h"
#include "cutlass/conv/kernel/default_conv2d_dgrad.h"
#include "cutlass/conv/device/implicit_gemm_convolution.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include <cuda_runtime.h>
using EH = cutlass::half_t; using Acc = float;
using L = cutlass::layout::TensorNHWC;
using Epi = cutlass::epilogue::thread::LinearCombination<EH, 128 / cutlass::sizeof_bits<EH>::value, Acc, float>;
using Kernel = typename cutlass::conv::kernel::DefaultConv2dDgrad<EH, L, EH, L, EH, L, Acc, cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80, cutlass::gemm::GemmShape<128, 128, 32>, cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<16, 8, 16>, Epi, cutlass::conv::threadblock::StridedDgradIdentityThreadblockSwizzle<1>, 3,
    cutlass::arch::OpMultiplyAdd, cutlass::conv::IteratorAlgorithm::kOptimized, cutlass::conv::StrideSupport::kStrided>::Kernel;
using Conv = cutlass::conv::device::ImplicitGemmConvolution<Kernel>;
static void* g_ws = nullptr;
static size_t g_ws_bytes = 0;

extern "C" int fam19_convT(int N, int H, int W, int C, int K, int R, void const* x, void const* w, void* y)
{
    int const pad = R / 2, sh = 2, out_pad = 1;
    cutlass::Tensor4DCoord in(N, H, W, C), flt(C, R, R, K), padding(pad, pad, pad, pad);
    cutlass::MatrixCoord stride(sh, sh), dil(1, 1);
    int P = (H - 1) * sh - 2 * pad + (R - 1) + 1 + out_pad, Q = (W - 1) * sh - 2 * pad + (R - 1) + 1 + out_pad;
    cutlass::Tensor4DCoord out(N, P, Q, K);
    cutlass::conv::Conv2dProblemSize ps(out, flt, padding, stride, dil, in, cutlass::conv::Mode::kCrossCorrelation);
    typename Conv::Arguments args{ps,
        {static_cast<EH*>(const_cast<void*>(x)), L::packed(in)}, {static_cast<EH*>(const_cast<void*>(w)), L::packed(flt)},
        {static_cast<EH*>(y), L::packed(out)}, {static_cast<EH*>(y), L::packed(out)}, {1.f, 0.f}};
    Conv op;
    if (op.can_implement(args) != cutlass::Status::kSuccess) return 1;
    size_t ws = op.get_workspace_size(args);
    if (ws > g_ws_bytes) {
        if (g_ws) cudaFree(g_ws);
        g_ws = nullptr; g_ws_bytes = 0;
        if (cudaMalloc(&g_ws, ws) != cudaSuccess) return 2;
        g_ws_bytes = ws;
    }
    if (op.initialize(args, g_ws) != cutlass::Status::kSuccess) return 3;
    return op() == cutlass::Status::kSuccess ? 0 : 4;
}

// ---- Added for the A100 port's round r05 (2026-12-03): corpus unit K0884, the second sm80-native unit of fam19 that
// supports stride 2. Configuration unchanged from its source
// (test/unit/conv/device/conv2d_strided_dgrad_implicit_gemm_swizzling4_sm80.cu:44-80, CUTLASS e13f5cd4):
// Sm80 tensor-op 128x64x32 / 64x32x32 / 16x8x8, 3 stages, StridedDgradIdentityThreadblockSwizzle<4>,
// kOptimized, kStrided, epilogue LinearCombination<half_t, 2, float, float>, alignment A 8 and B 2.
// f16 in, f32 accumulate, f16 out: the contract's types, so no amendment is needed. Same problem as above.
// Not wired: K0883, K0885, K0886, K0887, K0888 (conv2d_dgrad_implicit_gemm_f16nhwc_..._tensor_op_f16_sm80.cu)
// are StrideSupport::kUnity kernels; CUTLASS refuses any stride other than {1, 1} for them
// (conv2d_dgrad_output_gradient_tile_access_iterator_optimized.h:797-798), and fam19 is stride 2.
using KernelS4 = typename cutlass::conv::kernel::DefaultConv2dDgrad<EH, L, EH, L, EH, L, float, cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80, cutlass::gemm::GemmShape<128, 64, 32>, cutlass::gemm::GemmShape<64, 32, 32>,
    cutlass::gemm::GemmShape<16, 8, 8>, cutlass::epilogue::thread::LinearCombination<EH, 2, float, float>,
    cutlass::conv::threadblock::StridedDgradIdentityThreadblockSwizzle<4>, 3,
    cutlass::arch::OpMultiplyAdd, cutlass::conv::IteratorAlgorithm::kOptimized, cutlass::conv::StrideSupport::kStrided,
    8, 2>::Kernel;
using ConvS4 = cutlass::conv::device::ImplicitGemmConvolution<KernelS4>;
static void* g_ws_s4 = nullptr;
static size_t g_ws_s4_bytes = 0;

extern "C" int fam19_convTk0884(int N, int H, int W, int C, int K, int R, void const* x, void const* w, void* y)
{
    int const pad = R / 2, sh = 2, out_pad = 1;
    cutlass::Tensor4DCoord in(N, H, W, C), flt(C, R, R, K), padding(pad, pad, pad, pad);
    cutlass::MatrixCoord stride(sh, sh), dil(1, 1);
    int P = (H - 1) * sh - 2 * pad + (R - 1) + 1 + out_pad, Q = (W - 1) * sh - 2 * pad + (R - 1) + 1 + out_pad;
    cutlass::Tensor4DCoord out(N, P, Q, K);
    cutlass::conv::Conv2dProblemSize ps(out, flt, padding, stride, dil, in, cutlass::conv::Mode::kCrossCorrelation);
    typename ConvS4::Arguments args{ps,
        {static_cast<EH*>(const_cast<void*>(x)), L::packed(in)}, {static_cast<EH*>(const_cast<void*>(w)), L::packed(flt)},
        {static_cast<EH*>(y), L::packed(out)}, {static_cast<EH*>(y), L::packed(out)}, {1.f, 0.f}};
    ConvS4 op;
    if (op.can_implement(args) != cutlass::Status::kSuccess) return 1;
    size_t ws = op.get_workspace_size(args);
    if (ws > g_ws_s4_bytes) {
        if (g_ws_s4) cudaFree(g_ws_s4);
        g_ws_s4 = nullptr; g_ws_s4_bytes = 0;
        if (cudaMalloc(&g_ws_s4, ws) != cudaSuccess) return 2;
        g_ws_s4_bytes = ws;
    }
    if (op.initialize(args, g_ws_s4) != cutlass::Status::kSuccess) return 3;
    return op() == cutlass::Status::kSuccess ? 0 : 4;
}

extern "C" int fam19_last_error()
{
    cudaError_t e = cudaDeviceSynchronize();
    return e != cudaSuccess ? int(e) : int(cudaGetLastError());
}
