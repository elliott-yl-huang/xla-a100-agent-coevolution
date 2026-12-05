// fam14 wrapper (expert_pairing_sm120, Phase 2): CUTLASS example 24's grouped GEMM, unchanged
// configuration (examples/24_gemm_grouped/gemm_grouped.cu:1479-1537: f16 A/B/C column-major,
// f32 accumulate, Sm80 tensor-op, 128x128x32 / 64x64x32 / 16x8x16, 4 stages, alignment 8,
// GemmBatchedIdentityThreadblockSwizzle, default scheduler kDeviceOnly). threadblock_count =
// Gemm::sufficient(...) as gemm_grouped.cu:1239. Row-major C_i = A_i @ B_i is computed as the
// column-major C_i^T = B_i^T A_i^T; the caller passes the swapped problems and pointers.
#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm_grouped.h"
#include "cutlass/gemm/kernel/default_gemm_grouped.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include <cuda_runtime.h>
#include <vector>
using EA = cutlass::half_t; using EO = cutlass::half_t; using Acc = float;
using CM = cutlass::layout::ColumnMajor;
using GemmKernel = typename cutlass::gemm::kernel::DefaultGemmGrouped<
    EA, CM, cutlass::ComplexTransform::kNone, 8, EA, CM, cutlass::ComplexTransform::kNone, 8, EO, CM, Acc,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, cutlass::gemm::GemmShape<128, 128, 32>,
    cutlass::gemm::GemmShape<64, 64, 32>, cutlass::gemm::GemmShape<16, 8, 16>,
    cutlass::epilogue::thread::LinearCombination<EO, 128 / cutlass::sizeof_bits<EO>::value, Acc, Acc>,
    cutlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle, 4>::GemmKernel;
using Gemm = cutlass::gemm::device::GemmGrouped<GemmKernel>;

static void* g_ws = nullptr;
static size_t g_ws_bytes = 0;

// host_mnk: 3*G ints (column-major problem sizes m, n, k); dev_problems: the same as GemmCoord on the
// device; dA/dB/dD: device arrays of G pointers; dlda/dldb/dldd: device arrays of G int64 strides.
extern "C" int fam14_grouped(int G, int const* host_mnk, void* dev_problems, void* dA, void* dB, void* dD,
                          void* dlda, void* dldb, void* dldd)
{
    std::vector<cutlass::gemm::GemmCoord> hp(G);
    for (int i = 0; i < G; ++i) hp[i] = cutlass::gemm::GemmCoord(host_mnk[3 * i], host_mnk[3 * i + 1], host_mnk[3 * i + 2]);
    int tb = Gemm::sufficient(hp.data(), G);
    typename Gemm::EpilogueOutputOp::Params epi(1.f, 0.f);
    typename Gemm::Arguments args(static_cast<cutlass::gemm::GemmCoord*>(dev_problems), G, tb, epi,
        static_cast<EA**>(dA), static_cast<EA**>(dB), static_cast<EO**>(dD), static_cast<EO**>(dD),
        static_cast<int64_t*>(dlda), static_cast<int64_t*>(dldb), static_cast<int64_t*>(dldd), static_cast<int64_t*>(dldd),
        hp.data());
    Gemm gemm;
    if (gemm.can_implement(args) != cutlass::Status::kSuccess) return 1;
    size_t ws = gemm.get_workspace_size(args);
    if (ws > g_ws_bytes) {
        if (g_ws) cudaFree(g_ws);
        if (cudaMalloc(&g_ws, ws) != cudaSuccess) return 2;
        g_ws_bytes = ws;
    }
    if (gemm.initialize(args, g_ws) != cutlass::Status::kSuccess) return 3;
    return gemm.run() == cutlass::Status::kSuccess ? 0 : 4;
}

extern "C" int fam14_last_error()
{
    cudaError_t e = cudaDeviceSynchronize();
    return e != cudaSuccess ? int(e) : int(cudaGetLastError());
}
