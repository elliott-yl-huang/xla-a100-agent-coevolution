// v2 wrapper of corpus unit K0288 (A53): CUTLASS example 45, the fused dual GEMM of
// run_fused_gemm_f16_sm80_shmem (examples/45_dual_gemm/dual_gemm.cu:213-258): DualGemm, A row-major,
// B0 and B1 column-major, C/D row-major, OpClassTensorOp, Sm80, threadblock 128x64x32, warp 64x32x32,
// mma 16x8x16, GemmIdentityThreadblockSwizzle<1>, 3 stages (kStages, :67), no serial split-K (:68),
// bias on (kUseBias, :69: ScaleType::NoBetaScaling, D = alpha * acc + bias with the bias broadcast through
// a zero row stride, dual_gemm_run.h:747-752), EpilogueOutputOp2 = LeftSiLUAndMul (:103-108):
//   D2 = silu(A @ B0 + bias0) * (A @ B1 + bias1)        (alpha0 = alpha1 = beta0 = beta1 = 1, :110-113)
// Element types: the example's bf16 branch (:72-77: bfloat16 operands and output, float accumulator and
// compute). Its default branch accumulates in fp16, which on the A100 is not faster (fp16 and f32
// accumulation have the same tensor-core rate there) and loses accuracy at K = 8192.
// kStoreD0 = kStoreD1 = false: the template's documented option (dual_gemm.cu:217 "Optionally, we might not
// need intermediate GEMM outputs"); the workload's output is D2 only, so the expert does not write D0, D1.
#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"
#include "device/dual_gemm.h"
#include "thread/left_silu_and_mul.h"
#include <cuda_runtime.h>

using EA = cutlass::bfloat16_t;
using EO = cutlass::bfloat16_t;
using Acc = float;
using Comp = float;
constexpr int kVec = 128 / cutlass::sizeof_bits<EO>::value;
using Op0 = cutlass::epilogue::thread::LinearCombination<EO, kVec, Acc, Comp, cutlass::epilogue::thread::ScaleType::NoBetaScaling>;
using Op1 = cutlass::epilogue::thread::LinearCombination<EO, kVec, Acc, Comp, cutlass::epilogue::thread::ScaleType::NoBetaScaling>;
using Op2 = cutlass::epilogue::thread::LeftSiLUAndMul<EO, kVec, EO, Comp>;
using DualGemm = cutlass::gemm::device::DualGemm<
    EA, cutlass::layout::RowMajor, EA, cutlass::layout::ColumnMajor, cutlass::layout::ColumnMajor,
    EO, cutlass::layout::RowMajor, Acc, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 64, 32>, cutlass::gemm::GemmShape<64, 32, 32>, cutlass::gemm::GemmShape<16, 8, 16>,
    Op0, Op1, Op2, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<1>, 3, false, false, false>;

static int g_err = 0;
static void* g_ws = nullptr;
static size_t g_ws_bytes = 0;

// x [M, K] row-major; w0, w1 [N, K] row-major (= column-major K x N); b0, b1 [N]; y [M, N] row-major; all bf16
extern "C" int v2swiglu_run(int M, int N, int K, void const* x, void const* w0, void const* b0, void const* w1, void const* b1, void* y)
{
    cutlass::gemm::GemmCoord problem(M, N, K);
    using RefC = cutlass::TensorRef<EO, cutlass::layout::RowMajor>;
    RefC none{};
    DualGemm::Arguments args(
        cutlass::gemm::DualGemmMode::kGemm, problem,
        {reinterpret_cast<EA const*>(x), K},
        {reinterpret_cast<EA const*>(w0), K},
        {reinterpret_cast<EO const*>(b0), 0},
        none,
        {reinterpret_cast<EA const*>(w1), K},
        {reinterpret_cast<EO const*>(b1), 0},
        none,
        {reinterpret_cast<EO*>(y), N},
        {Comp(1), Comp(1)}, {Comp(1), Comp(1)}, {}, 1);
    DualGemm op;
    size_t need = op.get_workspace_size(args);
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

extern "C" int v2swiglu_last_error()
{
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) return int(e);
    e = cudaGetLastError();
    return e != cudaSuccess ? int(e) : g_err;
}
