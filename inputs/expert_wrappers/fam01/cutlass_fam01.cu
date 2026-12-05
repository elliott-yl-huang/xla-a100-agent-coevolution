// fam01 wrapper (expert_pairing_sm120): CUTLASS example 47's GEMM configurations
// (examples/47_ampere_gemm_universal_streamk/ampere_gemm_universal_streamk.cu:116-190:
// f16 A row-major, f16 B row-major, f16 C/D row-major, Sm80 tensor-op, threadblock 128x128x32,
// warp 64x64x32, instruction 16x8x16, 4 stages, 16-byte alignment) instantiated through
// cutlass::gemm::device::GemmUniversal, with ElementAccumulator = float to match the fam01
// contract (the example uses half_t accumulation; see Amendment 4).
// cfg 0: stream-K (ThreadblockSwizzleStreamK, avail_sms = -1: the example's subject, default)
// cfg 1: data-parallel (GemmIdentityThreadblockSwizzle, split 1)
// cfg 2/3: serial split-K with 2/4 slices (GemmIdentityThreadblockSwizzle)
#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm_universal.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include <cuda_runtime.h>

using EA = cutlass::half_t; using EB = cutlass::half_t; using EC = cutlass::half_t; using Acc = float;
using LA = cutlass::layout::RowMajor; using LB = cutlass::layout::RowMajor; using LC = cutlass::layout::RowMajor;
constexpr int Al = 128 / cutlass::sizeof_bits<EA>::value;
using TB = cutlass::gemm::GemmShape<128, 128, 32>;
using WS = cutlass::gemm::GemmShape<64, 64, 32>;
using IS = cutlass::gemm::GemmShape<16, 8, 16>;
using Epi = cutlass::epilogue::thread::LinearCombination<EC, Al, Acc, Acc>;
template <class Swz>
using G = cutlass::gemm::device::GemmUniversal<EA, LA, EB, LB, EC, LC, Acc, cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80, TB, WS, IS, Epi, Swz, 4, Al, Al>;
using GBasic = G<cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>>;
using GStreamK = G<cutlass::gemm::threadblock::ThreadblockSwizzleStreamK>;

static void* g_ws = nullptr;
static size_t g_ws_bytes = 0;

template <class Op, class Args>
static int launch(Args const& args)
{
    Op op;
    if (Op::can_implement(args) != cutlass::Status::kSuccess) return 1;
    size_t ws = Op::get_workspace_size(args);
    if (ws > g_ws_bytes) {
        if (g_ws) cudaFree(g_ws);
        if (cudaMalloc(&g_ws, ws) != cudaSuccess) return 2;
        g_ws_bytes = ws;
    }
    if (op.initialize(args, g_ws) != cutlass::Status::kSuccess) return 3;
    return op.run() == cutlass::Status::kSuccess ? 0 : 4;
}

extern "C" int fam01_gemm(int cfg, int M, int N, int K, void const* A, void const* B, void* D)
{
    cutlass::gemm::GemmCoord ps(M, N, K);
    auto a = static_cast<EA const*>(A); auto b = static_cast<EB const*>(B); auto d = static_cast<EC*>(D);
    int split = cfg == 2 ? 2 : cfg == 3 ? 4 : 1;
    if (cfg == 0) {
        typename GStreamK::Arguments args(cutlass::gemm::GemmUniversalMode::kGemm, ps, 1, {Acc(1), Acc(0)}, a, b, d, d,
            int64_t(M) * K, int64_t(N) * K, int64_t(M) * N, int64_t(M) * N, K, N, N, N, -1);
        return launch<GStreamK>(args);
    }
    if (cfg < 0 || cfg > 3) return -1;
    typename GBasic::Arguments args(cutlass::gemm::GemmUniversalMode::kGemm, ps, split, {Acc(1), Acc(0)}, a, b, d, d,
        int64_t(M) * K, int64_t(N) * K, int64_t(M) * N, int64_t(M) * N, K, N, N, N);
    return launch<GBasic>(args);
}

extern "C" int fam01_last_error()
{
    cudaError_t e = cudaDeviceSynchronize();
    return e != cudaSuccess ? int(e) : int(cudaGetLastError());
}
