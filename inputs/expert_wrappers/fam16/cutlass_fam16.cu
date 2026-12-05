// fam16 wrapper (expert_pairing_sm120, Phase 2): CUTLASS example 35 GemmSoftmax, unchanged configuration
// (examples/35_gemm_softmax/gemm_softmax.cu:206-252): half_t A row-major, B column-major, C/D/Softmax half_t,
// ElementCompute float (the accumulator type), Sm80 tensor-op 128x128x32 / 64x64x32 / 16x8x16, 3 stages,
// ApplyShape 1x1024, LinearCombination<half_t, 8, float, float> epilogue. alpha = 1, beta = 0 (the example's
// defaults); arguments as execute_device_kernel() builds them (:415-436), with packed batch strides.
// Norm and sum scratch buffers (ceil(N/128) x M floats per batch) are allocated when the shape changes, so
// timed calls of one shape do not allocate.
// Includes: the device-side headers that gemm_softmax.cu includes before gemm_with_softmax.h (:47-53; the
// host-only util headers are not needed). Harness mistake 1 omitted cutlass/device_kernel.h (cutlass::Kernel).
#include "cutlass/cutlass.h"
#include "cutlass/arch/memory.h"
#include "cutlass/arch/memory_sm75.h"
#include "cutlass/device_kernel.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/gemm/device/gemm_complex.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "gemm_with_softmax.h"
#include <cuda_runtime.h>

using EA = cutlass::half_t;
using Epi = cutlass::epilogue::thread::LinearCombination<EA, 128 / cutlass::sizeof_bits<EA>::value, float, float>;
using GemmSoftmax = cutlass::GemmSoftmax<EA, cutlass::layout::RowMajor, EA, cutlass::layout::ColumnMajor, EA, float,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, cutlass::gemm::GemmShape<128, 128, 32>, cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<16, 8, 16>, Epi, 3, cutlass::MatrixShape<1, 1024>>;
using ElementNorm = typename GemmSoftmax::ElementNorm;
using ElementSum = typename GemmSoftmax::ElementSum;

static void* g_norm = nullptr;
static void* g_sum = nullptr;
static size_t g_bytes = 0;
static int g_err = 0;

// a [Bt, M, K], b [Bt, N, K] (column-major K x N), d [Bt, M, N] fp16 logits (scratch), y [Bt, M, N] softmax
extern "C" int fam16_gemm_softmax(int Bt, int M, int N, int K, void const* a, void const* b, void* d, void* y)
{
    int block_num = (N + GemmSoftmax::ThreadblockShape::kN - 1) / GemmSoftmax::ThreadblockShape::kN;
    int64_t pn = int64_t(block_num) * M;
    size_t need = size_t(pn) * Bt * sizeof(float);
    if (need > g_bytes)
    {
        if (g_norm) { cudaFree(g_norm); cudaFree(g_sum); }
        if (cudaMalloc(&g_norm, need) != cudaSuccess || cudaMalloc(&g_sum, need) != cudaSuccess) { g_err = 2; return 2; }
        g_bytes = need;
    }
    cutlass::gemm::GemmCoord problem(M, N, K);
    int64_t lda = K, ldb = K, ldc = N, ldn = M, lds = M;
    GemmSoftmax::Arguments args(problem, Bt,
        {reinterpret_cast<EA*>(const_cast<void*>(a)), lda},
        {reinterpret_cast<EA*>(const_cast<void*>(b)), ldb},
        {reinterpret_cast<EA*>(d), ldc},
        {reinterpret_cast<EA*>(d), ldc},
        {float(1), float(0)},
        {reinterpret_cast<ElementNorm*>(g_norm), ldn},
        {reinterpret_cast<ElementSum*>(g_sum), lds},
        {reinterpret_cast<EA*>(y), ldc},
        int64_t(M) * K, int64_t(N) * K, int64_t(M) * N, int64_t(M) * N, pn, pn, int64_t(M) * N);
    GemmSoftmax op;
    cutlass::Status st = op.initialize(args);
    if (st != cutlass::Status::kSuccess) { g_err = 3; return 3; }
    st = op();
    if (st != cutlass::Status::kSuccess) { g_err = 4; return 4; }
    return 0;
}

extern "C" int fam16_last_error()
{
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) return int(e);
    e = cudaGetLastError();
    return e != cudaSuccess ? int(e) : g_err;
}
