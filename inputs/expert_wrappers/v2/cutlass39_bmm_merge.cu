// v2 wrapper of corpus unit K0889 (A50): CUTLASS example 39 (GEMM permute), its batched GEMM with the output
// permuted by Tensor4DPermuteBMM0213RowMajor<D1> (TTTGemmBatchedPermuteD, examples/39_gemm_permute/gemm_permute.cu:1091-1095,
// run at :1203), through the example's alias GemmPermute (:774-805), unchanged: GemmUniversal<half_t RowMajor A,
// half_t RowMajor B, half_t RowMajor C/D, float accumulator, OpClassTensorOp, Sm80, 128x128x32 / 64x64x32 / 16x8x16,
// LinearCombination<half_t, AlignmentC = 8, float, float>, GemmIdentityThreadblockSwizzle<8>, 4 stages, alignment 8/8,
// OpMultiplyAdd, no gather/scatter, PermuteDLayout = Tensor4DPermuteBMM0213RowMajor<D1>, A and B not permuted>.
// D1 = 12 (:106), a compile-time constant: the workload's head count must be 12. Arguments as profile_GEMM_permute
// builds them (:680-707): kBatched, batch_count = Bt * 12, batch stride 0 for the permuted D, packed strides;
// alpha = 1, beta = 0 (the example's defaults), so C is not read.
//   a [Bt*12, M, K], b [Bt*12, K, N] fp16 -> d [Bt, M, 12, N] fp16: (a @ b) as [Bt, 12, M, N] permuted [0, 2, 1, 3]
#include "cutlass/cutlass.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/gemm/device/gemm_universal.h"
#include "cutlass/layout/permute.h"
#include <cuda_runtime.h>

constexpr int D1 = 12;
using EI = cutlass::half_t;
using EO = cutlass::half_t;
using GemmPermuteD = cutlass::gemm::device::GemmUniversal<
    EI, cutlass::layout::RowMajor, EI, cutlass::layout::RowMajor, EO, cutlass::layout::RowMajor, float,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 128, 32>, cutlass::gemm::GemmShape<64, 64, 32>, cutlass::gemm::GemmShape<16, 8, 16>,
    cutlass::epilogue::thread::LinearCombination<EO, 8, float, float>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>, 4, 8, 8,
    cutlass::arch::OpMultiplyAdd, cutlass::ComplexTransform::kNone, cutlass::ComplexTransform::kNone,
    false, false, false,
    cutlass::layout::Tensor4DPermuteBMM0213RowMajor<D1>,
    typename cutlass::layout::InversePermute<cutlass::layout::NoPermute>::type,
    typename cutlass::layout::InversePermute<cutlass::layout::NoPermute>::type>;

static int g_err = 0;

extern "C" int v2bmmmerge_run(int Bt, int H, int M, int N, int K, void const* a, void const* b, void* d)
{
    if (H != D1) { g_err = 1; return 1; }
    cutlass::gemm::GemmCoord problem(M, N, K);
    int batch_count = Bt * H;
    typename GemmPermuteD::EpilogueOutputOp::Params epi(1.0f, 0.0f);
    typename GemmPermuteD::Arguments args{
        cutlass::gemm::GemmUniversalMode::kBatched, problem, batch_count, epi,
        const_cast<void*>(a), const_cast<void*>(b), d, d,
        int64_t(M) * K, int64_t(K) * N, int64_t(M) * N, 0,
        int64_t(K), int64_t(N), int64_t(N), int64_t(N)};
    GemmPermuteD op;
    if (op.can_implement(args) != cutlass::Status::kSuccess) { g_err = 1; return 1; }
    if (op.initialize(args, nullptr) != cutlass::Status::kSuccess) { g_err = 3; return 3; }
    if (op.run() != cutlass::Status::kSuccess) { g_err = 4; return 4; }
    return 0;
}

extern "C" int v2bmmmerge_last_error()
{
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) return int(e);
    e = cudaGetLastError();
    return e != cudaSuccess ? int(e) : g_err;
}
