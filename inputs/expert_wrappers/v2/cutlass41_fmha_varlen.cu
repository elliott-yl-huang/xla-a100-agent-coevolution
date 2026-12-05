// v2 wrapper of corpus unit K0644 (A52): CUTLASS example 41, fused_multihead_attention_variable_seqlen.cu, its grouped
// kernel unchanged: DefaultFMHAGrouped<half_t, Sm80, aligned = true, kQueriesPerBlock, kKeysPerBlock, kMaxK,
// GroupScheduleMode::kDeviceOnly (the example's default scheduler, :199)>::FMHAKernel run through GemmGrouped (run_grouped,
// :1067-1080), with the example's tile choice by head size (as the fixed-length example: <= 64: 64 x 64, kMaxK 64;
// <= 128: 32 x 128, kMaxK 128; else 32 x 128, kMaxK 65536). One problem per (sequence, head), as the example builds them
// (:270-296): problem0 = (len, len, D), problem1 = (len, D, len); per-problem pointers and leading dimensions (:560-700);
// Arguments as profile() passes them (:907-926), scale 1/sqrt(D).
// The contract's padded [B, H, Smax, D] tensors hold each (sequence, head) as a contiguous [Smax, D] block whose first len
// rows are the sequence, so the per-problem pointers point into them directly, with leading dimension D (no repacking).
// v2fmhavarlen_setup builds the problem list, the device arrays and the kernel's workspace (untimed, once per case);
// v2fmhavarlen_run clears the output (rows beyond each length must be 0) and runs the kernel (the timed call).
#include "cutlass/cutlass.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/gemm/device/gemm_grouped.h"
#include "default_fmha_grouped.h"
#include <cuda_runtime.h>
#include <cmath>
#include <vector>

static int g_err = 0;

struct RunnerBase { virtual ~RunnerBase() {} virtual int run() = 0; };

template <int kQ, int kK, int kMaxK>
struct Runner : RunnerBase {
    using AttentionKernel = typename cutlass::gemm::kernel::DefaultFMHAGrouped<cutlass::half_t, cutlass::arch::Sm80, true, kQ, kK, kMaxK,
        cutlass::gemm::kernel::GroupScheduleMode::kDeviceOnly>::FMHAKernel;
    using FMHA = cutlass::gemm::device::GemmGrouped<AttentionKernel>;
    using EQ = typename AttentionKernel::ElementQ; using EK = typename AttentionKernel::ElementK; using EP = typename AttentionKernel::ElementP;
    using EV = typename AttentionKernel::ElementV; using EO = typename AttentionKernel::ElementO; using EOA = typename AttentionKernel::ElementOAccum;
    std::vector<void*> dev;
    void* ws = nullptr;
    FMHA op;
    void* out = nullptr;
    size_t out_bytes = 0;
    template <typename T> T* upload(std::vector<T> const& h) {
        void* d = nullptr;
        if (cudaMalloc(&d, h.size() * sizeof(T)) != cudaSuccess) return nullptr;
        cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
        dev.push_back(d);
        return (T*)d;
    }
    std::vector<cutlass::gemm::GemmCoord> p1_host;
    int init(int B, int H, int S, int D, int causal, int const* lens, void* q, void* k, void* v, void* o) {
        int n = B * H;
        std::vector<cutlass::gemm::GemmCoord> p0(n);
        p1_host.resize(n);
        std::vector<EQ*> pq(n); std::vector<EK*> pk(n); std::vector<EP*> pp(n, nullptr); std::vector<EV*> pv(n); std::vector<EO*> po(n);
        std::vector<EOA*> poa(n, nullptr);
        std::vector<int64_t> ldq(n, D), ldk(n, D), ldp(n, S), ldv(n, D), ldo(n, D);
        EOA* acc = nullptr;
        if (AttentionKernel::kNeedsOutputAccumulatorBuffer) {
            void* d = nullptr;
            if (cudaMalloc(&d, size_t(B) * H * S * D * sizeof(EOA)) != cudaSuccess) return 2;
            dev.push_back(d); acc = (EOA*)d;
        }
        for (int b = 0; b < B; ++b) for (int h = 0; h < H; ++h) {
            int i = b * H + h, len = lens[b];
            size_t off = (size_t(b) * H + h) * S * D;
            p0[i] = cutlass::gemm::GemmCoord(len, len, D);
            p1_host[i] = cutlass::gemm::GemmCoord(len, D, len);
            pq[i] = (EQ*)q + off; pk[i] = (EK*)k + off; pv[i] = (EV*)v + off; po[i] = (EO*)o + off;
            if (acc) poa[i] = acc + off;
        }
        auto* d_p0 = upload(p0); auto* d_p1 = upload(p1_host);
        auto* d_q = upload(pq); auto* d_k = upload(pk); auto* d_p = upload(pp); auto* d_v = upload(pv); auto* d_o = upload(po);
        auto* d_oa = upload(poa);
        auto* d_ldq = upload(ldq); auto* d_ldk = upload(ldk); auto* d_ldp = upload(ldp); auto* d_ldv = upload(ldv); auto* d_ldo = upload(ldo);
        int tb = FMHA::sufficient(p1_host.data(), n);
        if (!tb) return 1;
        typename FMHA::Arguments args(d_p0, d_p1, n, tb, d_q, d_k, d_p, d_v, d_o, d_oa, d_ldq, d_ldk, d_ldp, d_ldv, d_ldo,
                                      bool(causal), 1.0f / std::sqrt(float(D)), p1_host.data());
        size_t wsb = op.get_workspace_size(args);
        if (wsb && cudaMalloc(&ws, wsb) != cudaSuccess) return 2;
        if (op.initialize(args, ws) != cutlass::Status::kSuccess) return 3;
        out = o; out_bytes = size_t(B) * H * S * D * sizeof(EO);
        return 0;
    }
    int run() override {
        if (cudaMemsetAsync(out, 0, out_bytes) != cudaSuccess) return 5;
        return op.run() == cutlass::Status::kSuccess ? 0 : 4;
    }
    ~Runner() { for (void* d : dev) cudaFree(d); if (ws) cudaFree(ws); }
};

static RunnerBase* g_runner = nullptr;

extern "C" int v2fmhavarlen_setup(int B, int H, int S, int D, int causal, void const* lens_host, void* q, void* k, void* v, void* o)
{
    delete g_runner; g_runner = nullptr;
    int rc;
    if (D <= 64) { auto* r = new Runner<64, 64, 64>(); rc = r->init(B, H, S, D, causal, (int const*)lens_host, q, k, v, o); g_runner = r; }
    else if (D <= 128) { auto* r = new Runner<32, 128, 128>(); rc = r->init(B, H, S, D, causal, (int const*)lens_host, q, k, v, o); g_runner = r; }
    else { auto* r = new Runner<32, 128, 65536>(); rc = r->init(B, H, S, D, causal, (int const*)lens_host, q, k, v, o); g_runner = r; }
    g_err = rc;
    return rc;
}

extern "C" int v2fmhavarlen_run()
{
    if (!g_runner) { g_err = 6; return 6; }
    int rc = g_runner->run();
    if (rc) g_err = rc;
    return rc;
}

extern "C" int v2fmhavarlen_last_error()
{
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) return int(e);
    e = cudaGetLastError();
    return e != cudaSuccess ? int(e) : g_err;
}
