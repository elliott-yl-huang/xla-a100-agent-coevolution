// v2 wrapper of corpus unit K0476 (A49): CUTLASS example 37 (GEMM + LayerNorm + GEMM), GemmLayernorm as the example's
// Testbed instantiates it (examples/37_gemm_layernorm_gemm_fusion/gemm_layernorm.cu:262-312) for the example's output
// layout (main, :898: ColumnMajor, so the class transposes internally): half_t A0 row-major, half_t B0 column-major,
// half_t output, threadblock 128x128x32, warp 64x64x32, mma 16x8x16, 3 stages for the first GEMM and 4 for the second,
// LinearCombination epilogue, no shifted variance (kIsShiftedVariance = false, :281). Arguments as execute_device_kernel
// builds them (:511-534): alpha 1, beta 0; mean and inverse deviation buffers [ceil(H/128), T], gamma and beta [1, H] (:372-381).
// One deviation, stated: ElementCompute = float. The example uses half_t, which makes both GEMMs accumulate in fp16; that
// misses the contract's accuracy rule (2 x the error of the f32-accumulating torch composition) and is not faster on the A100,
// whose tensor cores run fp16 and f32 accumulation at the same rate. The LayerNorm itself computes in float in both cases
// (GemmLayernorm::ElementLayernormCompute), with eps 1e-6 (gemm_with_layernorm.h:226-228).
// Mapping (column-major output, the example's Options :151-161): problem0 = (H, T, H), problem1 = (4H, T, H);
// A0 = w0 [H, H] row-major; B0 = x seen column-major (H x T); C0 = y0 seen column-major (H x T), i.e. [T, H] row-major;
// A1 = w1 seen column-major (4H x H), i.e. the [H, 4H] row-major transpose of the contract's w1 [4H, H] (made in setup,
// outside the timed call: the expert's native weight layout); C1 = y seen column-major (4H x T), i.e. [T, 4H] row-major.
#include "cutlass/cutlass.h"
#include "cutlass/arch/memory.h"
#include "cutlass/arch/memory_sm75.h"
#include "cutlass/gemm/device/gemm_complex.h"
#include "cutlass/epilogue/thread/scale_type.h"
#include "cutlass/fast_math.h"
#include "gemm_with_layernorm.h"
#include <cuda_runtime.h>

using EH = cutlass::half_t;
using Compute = float;
using Epi = cutlass::epilogue::thread::LinearCombination<EH, 128 / cutlass::sizeof_bits<EH>::value, Compute, Compute>;
using GemmLayernorm = cutlass::GemmLayernorm<EH, cutlass::layout::RowMajor, EH, cutlass::layout::ColumnMajor, EH, cutlass::layout::ColumnMajor,
    Compute, Epi, cutlass::gemm::GemmShape<128, 128, 32>, cutlass::gemm::GemmShape<64, 64, 32>, cutlass::gemm::GemmShape<16, 8, 16>, 3, 4, false>;
using EVar = typename GemmLayernorm::ElementVariance;
using EMean = typename GemmLayernorm::ElementMean;
using ESB = typename GemmLayernorm::ElementInputScaleBias;
using LSB = typename GemmLayernorm::LayoutInputScaleBias;

static int g_err = 0;
static GemmLayernorm* g_op = nullptr;
static void* g_buf[4] = {nullptr, nullptr, nullptr, nullptr};

static void free_all() {
    delete g_op; g_op = nullptr;
    for (auto& p : g_buf) { if (p) cudaFree(p); p = nullptr; }
}

// x [T, H], w0 [H, H], gamma [H], beta [H], w1t [H, 4H] (= w1 [4H, H] transposed), y [T, 4H]; all fp16
extern "C" int v2lngemm_setup(int T, int H, int F, void* x, void* w0, void* gamma, void* beta, void* w1t, void* y)
{
    free_all();
    if (F != 4 * H) { g_err = 1; return 1; }
    int block_num = (H + GemmLayernorm::ThreadblockShape::kM - 1) / GemmLayernorm::ThreadblockShape::kM;
    size_t sz[4] = {size_t(T) * H * sizeof(EH), size_t(block_num) * T * sizeof(EVar), size_t(block_num) * T * sizeof(EMean), size_t(T) * sizeof(EH)};
    for (int i = 0; i < 4; ++i) if (cudaMalloc(&g_buf[i], sz[i]) != cudaSuccess) { g_err = 2; return 2; }
    cutlass::gemm::GemmCoord p0(H, T, H), p1(F, T, H);
    typename GemmLayernorm::Arguments args(
        p0, p1, (EH*)w0, (EH*)x, (EH*)g_buf[0], (EH*)g_buf[0], (EH*)w1t, (EH*)y,
        H, H, H, H, F, F,
        {Compute(1), Compute(0)},
        cutlass::TensorRef<EVar, LSB>((EVar*)g_buf[1], LSB(T)), cutlass::TensorRef<EMean, LSB>((EMean*)g_buf[2], LSB(T)),
        cutlass::TensorRef<EVar, LSB>((EVar*)gamma, LSB(H)), cutlass::TensorRef<EMean, LSB>((EMean*)beta, LSB(H)),
        (EH*)g_buf[3]);
    g_op = new GemmLayernorm();
    if (g_op->initialize(args) != cutlass::Status::kSuccess) { g_err = 3; return 3; }
    return 0;
}

extern "C" int v2lngemm_run()
{
    if (!g_op) { g_err = 6; return 6; }
    if ((*g_op)() != cutlass::Status::kSuccess) { g_err = 4; return 4; }
    return 0;
}

extern "C" int v2lngemm_last_error()
{
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) return int(e);
    e = cudaGetLastError();
    return e != cudaSuccess ? int(e) : g_err;
}
