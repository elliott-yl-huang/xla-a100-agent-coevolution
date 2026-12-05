// fam04 wrapper (written 2026-11-30 for round r04): f32 GEMM at f32 accuracy, C [M, N] = A [M, K] @ B [K, N],
// all row-major, f32 accumulate, alpha 1, beta 0. Each configuration instantiates one sm80-native corpus unit
// through CUTLASS's public templates (CUTLASS e13f5cd4); the unit's own source is not changed.
//
// cfg  unit    source (CUTLASS e13f5cd4)                                         configuration
//  0   K0434   test/unit/gemm/device/simt_sgemm_tn_sm80.cu:111-138                SIMT, 128x128x8 / 32x64x8 / 1x1x1, 3 stages
//  1   K0449   test/unit/gemm/device/simt_sgemm_tn_sm80.cu:263-290                SIMT, 128x256x8 / 64x64x8 / 1x1x1, 3 stages
//  2   K0445   test/unit/gemm/device/simt_sgemm_tn_sm80.cu:82-109                 SIMT, 64x64x8 / 32x64x8 / 1x1x1, 3 stages
//  3   K0440   test/unit/gemm/device/simt_sgemm_tn_sm80.cu:53-80                  SIMT, 32x64x8 / 32x64x8 / 1x1x1, 4 stages
//  4   K0810   examples/27_ampere_3xtf32_fast_accurate_tensorop_gemm/...cu:242-302 3xTF32 (OpMultiplyAddFastF32), tensor op
//              128x64x16 / 64x32x16 / 16x8x8, 3 stages, alignment 4 (the example's)
//  5   K0810   the same as cfg 4 with alignment 1 (see deviations)
//  6   K0447   test/unit/gemm/device/sm80_gemm_f32_f32_f32_simt.cu:54-72          CUTLASS 3 (CuTe) SIMT, the test's
//              DefaultGemmConfigurationToCutlass3Types<OpClassSimt, Sm80, f32 ColumnMajor x3>
//
// Deviations, stated as the README asks:
// - Layouts (cfg 0-5). The units are tn (A row-major, B column-major, C row-major); the contract's B is row-major
//   and no SIMT or 3xTF32 unit of the corpus has the contract's layouts. The tile, warp, instruction and stage
//   configuration of the unit is kept and the operand layouts are the contract's (RowMajor x3). The units'
//   epilogue (LinearCombination<float, 1, ...> for SIMT; 128-bit for 3xTF32) and swizzle are kept.
// - Alignment (cfg 5). Example 27 uses 4-element (16-byte) accesses, so it refuses any shape whose N or K is not a
//   multiple of 4 (all four of fam04's timed training shapes: N = 2549, 25, 4322, 181). cfg 5 keeps everything else
//   and uses 1-element accesses (cp.async of 4 bytes, epilogue width 1), so that the 3xTF32 mechanism is measured on
//   those shapes too.
// - cfg 6 has the contract's layouts exactly, through the column-major identity C^T = B^T A^T (problem (N, M, K),
//   A' = B as a column-major [N, K], B' = A as a column-major [K, M], D' = C as a column-major [N, M]). Its A'
//   operand is M'-major with 2-element (8-byte) cp.async in the test's configuration (kAlignmentA = 2; SASS
//   LDGSTS.E.LTC128B.64), and the CUTLASS 3 can_implement does not check that alignment, so the wrapper refuses an
//   odd N itself (return 1) instead of launching misaligned copies. Corrected 2026-11-30 after the expert inspection
//   (rounds/r04/inspect/fam04/expert.md); the first build (job 3624433) had no such check.
// Not instantiated: K0436 (tensor op with OpMultiplyAdd, i.e. plain TF32: the contract's main risk, not this
// contract); the complex (cf32) units; the grouped units (K0435, K0442, K0448, K0452, K0459: a grouped kernel run
// with one group is not the unit's use, and the plain SIMT units carry the same mainloop).
#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cute/tensor.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"
#include "default_gemm_configuration.hpp"   // test/unit/gemm/device (the K0447 unit's own configuration)
#include <cuda_runtime.h>

using RM = cutlass::layout::RowMajor;
using CM = cutlass::layout::ColumnMajor;
using Swz = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;

template <int TM, int TN, int TK, int WM, int WN, int WK, int Stages>
using Simt = cutlass::gemm::device::Gemm<float, RM, float, RM, float, RM, float, cutlass::arch::OpClassSimt,
    cutlass::arch::Sm80, cutlass::gemm::GemmShape<TM, TN, TK>, cutlass::gemm::GemmShape<WM, WN, WK>,
    cutlass::gemm::GemmShape<1, 1, 1>, cutlass::epilogue::thread::LinearCombination<float, 1, float, float>, Swz, Stages>;
using G0 = Simt<128, 128, 8, 32, 64, 8, 3>;
using G1 = Simt<128, 256, 8, 64, 64, 8, 3>;
using G2 = Simt<64, 64, 8, 32, 64, 8, 3>;
using G3 = Simt<32, 64, 8, 32, 64, 8, 4>;

template <int Align>
using Tf32x3 = cutlass::gemm::device::Gemm<float, RM, float, RM, float, RM, float, cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80, cutlass::gemm::GemmShape<128, 64, 16>, cutlass::gemm::GemmShape<64, 32, 16>,
    cutlass::gemm::GemmShape<16, 8, 8>,
    cutlass::epilogue::thread::LinearCombination<float, (Align == 4 ? 128 / cutlass::sizeof_bits<float>::value : 1), float, float>,
    Swz, 3, Align, Align, false, cutlass::arch::OpMultiplyAddFastF32>;
using G4 = Tf32x3<4>;
using G5 = Tf32x3<1>;

using Cfg6 = cutlass::gemm::device::DefaultGemmConfigurationToCutlass3Types<cutlass::arch::OpClassSimt, cutlass::arch::Sm80,
    float, CM, float, CM, float, CM, float>;
using K6 = cutlass::gemm::kernel::GemmUniversal<cute::Shape<int, int, int, int>, Cfg6::CollectiveMainloop, Cfg6::CollectiveEpilogue>;
using G6 = cutlass::gemm::device::GemmUniversalAdapter<K6>;

static void* g_ws = nullptr;
static size_t g_ws_bytes = 0;

static int workspace(size_t ws)
{
    if (ws > g_ws_bytes) {
        if (g_ws) cudaFree(g_ws);
        g_ws = nullptr; g_ws_bytes = 0;
        if (cudaMalloc(&g_ws, ws) != cudaSuccess) return 2;
        g_ws_bytes = ws;
    }
    return 0;
}

template <class Op>
static int run2x(int M, int N, int K, float const* a, float const* b, float* d)
{
    typename Op::Arguments args({M, N, K}, {a, K}, {b, N}, {d, N}, {d, N}, {1.f, 0.f}, 1);
    Op op;
    if (op.can_implement(args) != cutlass::Status::kSuccess) return 1;
    if (workspace(Op::get_workspace_size(args))) return 2;
    if (op.initialize(args, g_ws) != cutlass::Status::kSuccess) return 3;
    return op.run() == cutlass::Status::kSuccess ? 0 : 4;
}

static int run_cute(int M, int N, int K, float const* a, float const* b, float* d)
{
    // column-major problem (N, M, K): A' = B ([N, K], ld N), B' = A ([K, M], ld K), C' = D' = C ([N, M], ld N)
    if (N % 2 != 0) return 1;  // A' is copied 2 elements at a time (the unit's kAlignmentA = 2); not checked by can_implement
    using SA = typename K6::StrideA; using SB = typename K6::StrideB;
    using SC = typename K6::StrideC; using SD = typename K6::StrideD;
    SA sa = cutlass::make_cute_packed_stride(SA{}, cute::make_shape(N, K, 1));
    SB sb = cutlass::make_cute_packed_stride(SB{}, cute::make_shape(M, K, 1));
    SC sc = cutlass::make_cute_packed_stride(SC{}, cute::make_shape(N, M, 1));
    SD sd = cutlass::make_cute_packed_stride(SD{}, cute::make_shape(N, M, 1));
    typename G6::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm, {N, M, K, 1}, {b, sa, a, sb},
                                {{1.f, 0.f}, d, sc, d, sd}};
    G6 op;
    if (op.can_implement(args) != cutlass::Status::kSuccess) return 1;
    if (workspace(G6::get_workspace_size(args))) return 2;
    if (op.initialize(args, g_ws) != cutlass::Status::kSuccess) return 3;
    return op.run() == cutlass::Status::kSuccess ? 0 : 4;
}

// returns 0 on success, 1 when the kernel refuses the shape, 2-4 on a setup or launch failure, -1 for an unknown cfg
extern "C" int fam04_gemm(int cfg, int M, int N, int K, void const* A, void const* B, void* D)
{
    auto a = static_cast<float const*>(A); auto b = static_cast<float const*>(B); auto d = static_cast<float*>(D);
    switch (cfg) {
        case 0: return run2x<G0>(M, N, K, a, b, d);
        case 1: return run2x<G1>(M, N, K, a, b, d);
        case 2: return run2x<G2>(M, N, K, a, b, d);
        case 3: return run2x<G3>(M, N, K, a, b, d);
        case 4: return run2x<G4>(M, N, K, a, b, d);
        case 5: return run2x<G5>(M, N, K, a, b, d);
        case 6: return run_cute(M, N, K, a, b, d);
        default: return -1;
    }
}

extern "C" int fam04_last_error()
{
    cudaError_t e = cudaDeviceSynchronize();
    return e != cudaSuccess ? int(e) : int(cudaGetLastError());
}
