// v2 wrapper of corpus unit K0578 (A48): CUTLASS example 36 (gather and scatter fused into a GEMM), its Gemm
// unchanged (examples/36_gather_scatter_fusion/gather_scatter_fusion.cu:186-262): GemmUniversal<half_t ColumnMajor A,
// half_t ColumnMajor B, float ColumnMajor C/D, float accumulator, OpClassTensorOp, Sm80, 128x128x32 / 64x64x32 / 16x8x16,
// LinearCombination<float, 4, float, float>, GemmIdentityThreadblockSwizzle<>, 5 stages, alignment 8/8, OpMultiplyAdd,
// GatherA false, GatherB true, ScatterD true>; alpha = beta = 1 (:331-332); arguments as the example builds them (:336-360),
// with the same index vector to gather B's columns and to scatter D's columns.
// The contract's row-major tensors are the example's column-major ones: x [N, K] is B (K x N), w [K, M] is A (M x K),
// c and d [N, M] are C and D (M x N); so d[idx] = x[idx] @ w + c[idx]. The rest of d is 0, as the example's D starts
// zeroed: the call clears d (cudaMemsetAsync) and then runs the kernel, both inside the timed call, because both are
// needed to produce the contract's output.
#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm_universal.h"
#include <cuda_runtime.h>

using Gemm = cutlass::gemm::device::GemmUniversal<
    cutlass::half_t, cutlass::layout::ColumnMajor, cutlass::half_t, cutlass::layout::ColumnMajor,
    float, cutlass::layout::ColumnMajor, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 128, 32>, cutlass::gemm::GemmShape<64, 64, 32>, cutlass::gemm::GemmShape<16, 8, 16>,
    cutlass::epilogue::thread::LinearCombination<float, 128 / cutlass::sizeof_bits<float>::value, float, float>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 5, 8, 8, cutlass::arch::OpMultiplyAdd,
    cutlass::ComplexTransform::kNone, cutlass::ComplexTransform::kNone, false, true, true>;

static int g_err = 0;
static void* g_ws = nullptr;
static size_t g_ws_bytes = 0;

extern "C" int v2gathergemm_run(int N, int K, int M, int I, void const* x, void const* w, void const* c, void const* idx, void* d)
{
    if (cudaMemsetAsync(d, 0, size_t(N) * M * sizeof(float)) != cudaSuccess) { g_err = 5; return 5; }
    cutlass::gemm::GemmCoord problem(M, I, K);
    typename Gemm::Arguments args{
        cutlass::gemm::GemmUniversalMode::kGemm, problem, 1, {1.0f, 1.0f},
        w, x, c, d,
        int64_t(M) * K, int64_t(K) * N, int64_t(M) * N, int64_t(M) * N,
        cutlass::layout::ColumnMajor(M).stride(), cutlass::layout::ColumnMajor(K).stride(),
        cutlass::layout::ColumnMajor(M).stride(), cutlass::layout::ColumnMajor(M).stride(),
        nullptr, reinterpret_cast<int const*>(idx), reinterpret_cast<int const*>(idx)};
    Gemm op;
    size_t need = Gemm::get_workspace_size(args);
    if (need > g_ws_bytes) {
        if (g_ws) cudaFree(g_ws);
        if (cudaMalloc(&g_ws, need) != cudaSuccess) { g_err = 2; return 2; }
        g_ws_bytes = need;
    }
    if (op.can_implement(args) != cutlass::Status::kSuccess) { g_err = 1; return 1; }
    if (op.initialize(args, g_ws) != cutlass::Status::kSuccess) { g_err = 3; return 3; }
    if (op() != cutlass::Status::kSuccess) { g_err = 4; return 4; }
    return 0;
}

extern "C" int v2gathergemm_last_error()
{
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) return int(e);
    e = cudaGetLastError();
    return e != cudaSuccess ? int(e) : g_err;
}
