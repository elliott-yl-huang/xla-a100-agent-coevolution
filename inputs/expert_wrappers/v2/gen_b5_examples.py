#!/usr/bin/env python3
"""Generate the wrappers of the batch-B5 CUTLASS example programs (gate G1 of the r05 pairing; written 2026-12-01).

    python3 -I inputs/expert_wrappers/v2/gen_b5_examples.py <cutlass tree> <out dir>

Each example's own code is copied verbatim from the example: its type definitions (inside a namespace of their own) or, where
the example keeps its kernel in a launcher function (examples 31, 32) or a kernel template (example 59), that code at file
scope. A block is given by its first line and the line that ends it (the script stops if the first line no longer starts as
recorded); the generated file names file:lines. The includes are the example's own cutlass/cute includes and the example's
own kernel headers. The C entry under them builds the problem and the arguments as the example's main() or runner does
(file:lines in each entry's comment) and runs the device operator or launches the example's kernel; the expert's sources are
only read. Where the example takes options, its defaults are used, except alpha 1 and beta 0 (beta 1 where the contract adds a
bias or C, as the example itself does) and the requantizing scales 2^-s of the int8 pairs.
Entries (tools/harness/references_v2.py _B5_EXAMPLES): int <prefix>_run(the shape's ints..., pointers...); the grouped pair and
the sparse example: <prefix>_setup(int const* d, pointers...) (untimed) and <prefix>_run(void). 0 on success, 1 when the kernel
or the example's constraints refuse the problem (flags other than the example's, its tile-tied sizes, alignment), 2..4 on
workspace, initialize or run errors, 5 when run precedes setup, 6 when the sparse input does not have the 2:4 pattern.
The int8 pairs take their operands in the interleaved layouts and column orders the example's runner gives them
(b2b_interleaved_gemm_run.h:181-184, b2b_interleaved_conv2d_run.h:530-533), prepared by the harness in setup, untimed.
"""
import importlib.util
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("gen_b5_wrappers", os.path.join(HERE, "gen_b5_wrappers.py"))
GBW = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(GBW)   # PRE: workspace, run, layout-flag and 2:4 compression helpers shared with the unit-test wrappers

E13 = "examples/13_two_tensor_op_fusion/"
E15V = "examples/15_ampere_sparse_tensorop_gemm/ampere_sparse_tensorop_gemm_with_visitor.cu"
E29 = "examples/29_ampere_3xtf32_fast_accurate_tensorop_complex_gemm/29_3xtf32_complex_gemm.cu"
E31 = "examples/31_basic_syrk/basic_syrk.cu"
E32 = "examples/32_basic_trmm/basic_trmm.cu"
E33 = "examples/33_ampere_3xtf32_tensorop_symm/ampere_3xtf32_tensorop_symm.cu"
E43 = "examples/43_ell_block_sparse_gemm/ell_block_sparse_gemm.cu"
E59 = "examples/59_ampere_gather_scatter_conv/ampere_gather_scatter_conv.cu"

# block: (namespace or None, file, first line, how the first line starts, regex of the line that defines the operator,
#         regex of the first line at or after it that ends the block)
B2B_GEMM_ENTRY = r'''
// examples/13_two_tensor_op_fusion/b2b_gemm_run.h:195-217 (B2bFusedGemmRun::run; the interleaved runner :213-235 is the same):
// mode kGemm, problem 0 (M, N0, K0), problem 1 (M, N1, N0), A0 = x, B0 = w0, C0 unused (epilogue 0 scales the accumulator
// only, beta0 0), no Scale0 (alpha0 is not 0: no per-channel scale), the built-in Bias0 [1, N0], B1 = w1, C1 = bias1 at stride
// 0, D1 = y; batch strides 0, batch count 1. The fused kernel ties N0 and N1 to its tiles; can_implement refuses others.
// kC1Full: C1 is a full [M, N1] matrix in the output's layout (the int8 pairs: in an interleaved layout, stride 0 is no
// per-column broadcast; the harness builds the contract's per-channel bias as that matrix), else bias1 at stride 0 (row-major)
template <typename Op, bool kC1Full>
static int v2ex13gemm(int M, int K0, int N0, int N1, void const* x, void const* w0, void const* b0, void const* w1,
                      void const* b1, void* y, typename Op::EpilogueOutputOp0::ElementCompute alpha0,
                      typename Op::EpilogueOutputOp0::ElementCompute beta0, typename Op::EpilogueOutputOp1::ElementCompute alpha1,
                      typename Op::EpilogueOutputOp1::ElementCompute beta1) {
  using EA = typename Op::ElementA; using EB = typename Op::ElementB; using EC = typename Op::ElementC;
  using LA = typename Op::LayoutA; using LB = typename Op::LayoutB; using LC = typename Op::LayoutC;
  using ESB = typename Op::ElementScaleBias; using LSB = typename Op::LayoutScaleBias;
  cutlass::gemm::GemmCoord ps0(M, N0, K0), ps1(M, N1, N0);
  typename Op::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm, ps0, ps1,
      {(EA*)x, LA::packed(cutlass::MatrixCoord(M, K0))}, {(EB*)w0, LB::packed(cutlass::MatrixCoord(K0, N0))},
      {(EC*)y, LC::packed(cutlass::MatrixCoord(M, N0))}, {(ESB*)nullptr, LSB::packed(cutlass::MatrixCoord(1, N0))},
      {(ESB*)b0, LSB::packed(cutlass::MatrixCoord(1, N0))}, {(EB*)w1, LB::packed(cutlass::MatrixCoord(N0, N1))},
      kC1Full ? cutlass::TensorRef<EC, LC>((EC*)b1, LC::packed(cutlass::MatrixCoord(M, N1)))
              : cutlass::TensorRef<EC, LC>((EC*)b1, LC(typename LC::Stride(0))),
      {(EC*)y, LC::packed(cutlass::MatrixCoord(M, N1))},
      0, 0, 0, 0, 0, 0, 0, {alpha0, beta0}, {alpha1, beta1}, 1};
  return v2_run_op<Op>(args);
}
'''

WRAPPERS = {
    "cutlass13_b2b_gemm": dict(units="K0608, K0611", local=["device/b2b_gemm.h"], blocks=[
        ("ex13g_rf", E13 + "fused_two_gemms_f16_sm80_rf.cu", 130, "using ElementOutput", r"using B2bGemm = ", r"^\s*>;\s*$"),
        ("ex13g_shmem", E13 + "fused_two_gemms_f16_sm80_shmem.cu", 130, "using ElementOutput", r"using B2bGemm = ", r"^\s*>;\s*$")],
        entry=B2B_GEMM_ENTRY + r'''
// the examples' own alpha0 1, beta0 0, alpha1 1, beta1 1 (fused_two_gemms_f16_sm80_*.cu:133-137)
extern "C" int v2ex13g_rf_run(int M, int K0, int N0, int N1, void const* x, void const* w0, void const* b0, void const* w1,
                              void const* b1, void* y) {
  using C = ex13g_rf::ElementCompute;
  return v2ex13gemm<ex13g_rf::B2bGemm, false>(M, K0, N0, N1, x, w0, b0, w1, b1, y, C(1), C(0), C(1), C(1));
}
extern "C" int v2ex13g_shmem_run(int M, int K0, int N0, int N1, void const* x, void const* w0, void const* b0, void const* w1,
                                 void const* b1, void* y) {
  using C = ex13g_shmem::ElementCompute;
  return v2ex13gemm<ex13g_shmem::B2bGemm, false>(M, K0, N0, N1, x, w0, b0, w1, b1, y, C(1), C(0), C(1), C(1));
}
'''),
    "cutlass13_b2b_s8_gemm": dict(units="K0035, K0034", local=["device/b2b_gemm.h"], blocks=[
        ("ex13s8g_rf", E13 + "fused_two_gemms_s8_sm80_rf.cu", 139, "using ElementOutput", r"using B2bGemm = ", r"^\s*>;\s*$"),
        ("ex13s8g_shmem", E13 + "fused_two_gemms_s8_sm80_shmem.cu", 138, "using ElementOutput", r"using B2bGemm = ", r"^\s*>;\s*$")],
        entry=B2B_GEMM_ENTRY + r'''
// int8: the operands in the kernel's interleaved layouts (A0 ColumnMajorInterleaved<32>, B0 and B1 RowMajorInterleaved<32> with
// the runner's column reorders, D1 ColumnMajorInterleaved<32>), prepared by the harness; alpha0 = 2^-s0, beta0 0 (the example's),
// alpha1 = 2^-s1, beta1 1 (the example's: the bias); float epilogue compute, float Bias0 (ElementScaleBias); C1 the full int8
// [M, N1] matrix holding the per-channel bias, in the output's ColumnMajorInterleaved<32> layout (built by the harness)
extern "C" int v2ex13s8g_rf_run(int M, int K0, int N0, int N1, int s0, int s1, void const* x, void const* w0, void const* b0,
                                void const* w1, void const* c1, void* y) {
  using C = ex13s8g_rf::ElementCompute;
  return v2ex13gemm<ex13s8g_rf::B2bGemm, true>(M, K0, N0, N1, x, w0, b0, w1, c1, y, C(std::ldexp(1.0, -s0)), C(0),
                                               C(std::ldexp(1.0, -s1)), C(1));
}
extern "C" int v2ex13s8g_shmem_run(int M, int K0, int N0, int N1, int s0, int s1, void const* x, void const* w0, void const* b0,
                                   void const* w1, void const* c1, void* y) {
  using C = ex13s8g_shmem::ElementCompute;
  return v2ex13gemm<ex13s8g_shmem::B2bGemm, true>(M, K0, N0, N1, x, w0, b0, w1, c1, y, C(std::ldexp(1.0, -s0)), C(0),
                                                  C(std::ldexp(1.0, -s1)), C(1));
}
'''),
    "cutlass13_b2b_s8_conv": dict(units="K0033, K0036", local=["device/b2b_implicit_gemm_convolution.h"], blocks=[
        ("ex13s8c_rf", E13 + "fused_two_convs_s8_sm80_rf.cu", 148, "using ElementA", r"using B2bConv2dFprop = ", r";\s*$"),
        ("ex13s8c_shmem", E13 + "fused_two_convs_s8_sm80_shmem.cu", 147, "using ElementA", r"using B2bConv2dFprop = ", r";\s*$")],
        entry=r'''
// examples/13_two_tensor_op_fusion/b2b_interleaved_conv2d_run.h:560-590 (B2bInterleavedFusedConv2dRun::run): problem 0 a 3x3
// convolution with padding 1, problem 1 a 1x1 (fused_two_convs_s8_sm80_*.cu:45-60 with the workload's sizes); the tensors in
// the kernel's interleaved layouts (TensorNCxHWx<32> activations and output, TensorCxRSKx<32> filters with the runner's
// reorder_convK), prepared by the harness; no Scale0, the built-in Bias0 [1, K0] (float), C1 the full int8 output-shaped tensor
// holding the per-channel bias in TensorNCxHWx<32> (built by the harness: stride 0 is no per-channel broadcast in that layout);
// alpha0 = 2^-s0, beta0 0, alpha1 = 2^-s1, beta1 1 (the example's beta values).
template <typename Op, typename ECompute>
static int v2ex13conv(int N, int H, int W, int C, int K0, int K1, int s0, int s1, void const* x, void const* w0, void const* b0,
                      void const* w1, void const* c1, void* y) {
  using EA = typename Op::ElementA; using EB = typename Op::ElementB; using EC = typename Op::ElementC;
  using LA = typename Op::LayoutA; using LB = typename Op::LayoutB; using LC = typename Op::LayoutC;
  using ESB = typename Op::ElementScaleBias; using LSB = typename Op::LayoutScaleBias;
  cutlass::conv::Conv2dProblemSize ps0(N, H, W, C, K0, 3, 3, H, W, 1, 1, 1, 1, 1, 1, cutlass::conv::Mode::kCrossCorrelation, 1, 1);
  cutlass::conv::Conv2dProblemSize ps1(N, H, W, K0, K1, 1, 1, H, W, 0, 0, 1, 1, 1, 1, cutlass::conv::Mode::kCrossCorrelation, 1, 1);
  typename Op::Arguments args(ps0, ps1,
      {(EA*)x, LA::packed(ps0.activation_extent())}, {(EB*)w0, LB::packed(ps0.filter_extent())},
      {(EC*)y, LC::packed(ps0.output_extent())},
      {(ESB*)nullptr, LSB()}, {(ESB*)b0, LSB::packed({1, K0})},
      {(EB*)w1, LB::packed(ps1.filter_extent())},
      {(EC*)c1, LC::packed(ps1.output_extent())},
      {(EC*)y, LC::packed(ps1.output_extent())},
      {ECompute(std::ldexp(1.0, -s0)), ECompute(0)}, {ECompute(std::ldexp(1.0, -s1)), ECompute(1)},
      cutlass::conv::SplitKMode::kSerial);
  return v2_run_op<Op>(args);
}
extern "C" int v2ex13s8c_rf_run(int N, int H, int W, int C, int K0, int K1, int s0, int s1, void const* x, void const* w0,
                                void const* b0, void const* w1, void const* c1, void* y) {
  return v2ex13conv<ex13s8c_rf::B2bConv2dFprop, ex13s8c_rf::ElementCompute>(N, H, W, C, K0, K1, s0, s1, x, w0, b0, w1, c1, y);
}
extern "C" int v2ex13s8c_shmem_run(int N, int H, int W, int C, int K0, int K1, int s0, int s1, void const* x, void const* w0,
                                   void const* b0, void const* w1, void const* c1, void* y) {
  return v2ex13conv<ex13s8c_shmem::B2bConv2dFprop, ex13s8c_shmem::ElementCompute>(N, H, W, C, K0, K1, s0, s1, x, w0, b0, w1, c1, y);
}
'''),
    "cutlass13_b2b_grouped": dict(units="K0609", local=["device/b2b_gemm.h", "kernel/default_b2b_gemm.h",
                                                         "threadblock/grouped_threadblock_swizzle.h"], blocks=[
        ("ex13gr", E13 + "fused_two_gemms_grouped_f16_sm80_rf.cu", 64, "using ThreadblockShape0", r"^using WarpShape1 = ", r";\s*$"),
        ("ex13gr", E13 + "fused_two_gemms_grouped_f16_sm80_rf.cu", 189, "using ElementOutput",
         r"using B2bGemm = cutlass::gemm::device::BaseGrouped<B2bGemmKernel>", r";\s*$")],
        entry=r'''
// examples/13_two_tensor_op_fusion/b2b_grouped_gemm_run.h:180-299 (B2bFusedGroupedGemmRun::run): per problem i, m_i rows of x at
// its offset (the contract's ramp), problem 0 (m_i, N0, K0) and 1 (m_i, N1, N0), TensorRefs of A0, B0, C0 (unused), Scale0 (none:
// alpha0 1), Bias0 [1, N0] (ElementCompute, LayoutC), B1, C1 = bias1 at stride 0, D1, in device arrays; the threadblock count
// from BaseGrouped::sufficient; the example's alpha0 1, beta0 0, alpha1 1, beta1 1. Setup (untimed) builds the arrays and
// initializes the operator, as a grouped GEMM's caller holds them; run launches it.
struct v2ex13gr_state {
  typename ex13gr::B2bGemm op;
  std::unique_ptr<typename ex13gr::B2bGemm::Arguments> args;   // no default constructor: built in setup
  std::vector<void*> bufs;
  bool ready = false;
};
static v2ex13gr_state st13gr;

template <typename T>
static T* v2_upload(std::vector<T> const& v, std::vector<void*>& keep) {
  void* p = nullptr;
  if (cudaMalloc(&p, v.size() * sizeof(T)) != cudaSuccess) return nullptr;
  cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
  keep.push_back(p);
  return static_cast<T*>(p);
}

extern "C" int v2ex13gr_setup(int const* d, void const* x, void const* w0, void const* b0, void const* w1, void const* b1, void* y) {
  using Op = ex13gr::B2bGemm;
  using EA = typename Op::ElementA; using EB = typename Op::ElementB; using EC = typename Op::ElementC;
  using LA = typename Op::LayoutA; using LB = typename Op::LayoutB; using LC = typename Op::LayoutC;
  using ECmp = ex13gr::ElementCompute;
  int G = d[0], Mmax = d[1], K0 = d[2], N0 = d[3], N1 = d[4];
  for (void* p : st13gr.bufs) cudaFree(p);
  st13gr.bufs.clear();
  st13gr.ready = false;
  std::vector<cutlass::gemm::GemmCoord> p0(G), p1(G);
  std::vector<cutlass::TensorRef<EA, LA>> rA0(G);
  std::vector<cutlass::TensorRef<EB, LB>> rB0(G), rB1(G);
  std::vector<cutlass::TensorRef<EC, LC>> rC0(G), rC1(G), rD1(G);
  std::vector<cutlass::TensorRef<ECmp, LC>> rS0(G), rBi0(G);
  int64_t off = 0;
  for (int i = 0; i < G; ++i) {
    int m = 8 * int((int64_t(Mmax) * (i + 1) + 8 * G - 1) / (8 * G));
    p0[i] = cutlass::gemm::GemmCoord(m, N0, K0);
    p1[i] = cutlass::gemm::GemmCoord(m, N1, N0);
    rA0[i] = {(EA*)x + off * K0, LA::packed(cutlass::MatrixCoord(m, K0))};
    rB0[i] = {(EB*)w0 + int64_t(i) * N0 * K0, LB::packed(cutlass::MatrixCoord(K0, N0))};
    rC0[i] = {(EC*)y + off * N1, LC::packed(cutlass::MatrixCoord(m, N0))};
    rS0[i] = {(ECmp*)nullptr, LC::packed(cutlass::MatrixCoord(1, N0))};
    rBi0[i] = {(ECmp*)b0 + int64_t(i) * N0, LC::packed(cutlass::MatrixCoord(1, N0))};
    rB1[i] = {(EB*)w1 + int64_t(i) * N1 * N0, LB::packed(cutlass::MatrixCoord(N0, N1))};
    rC1[i] = {(EC*)b1 + int64_t(i) * N1, typename LC::Stride(0)};
    rD1[i] = {(EC*)y + off * N1, LC::packed(cutlass::MatrixCoord(m, N1))};
    off += m;
  }
  int tb = Op::sufficient(p1.data(), G);
  if (!tb) return 1;
  auto& k = st13gr.bufs;
  st13gr.args.reset(new typename Op::Arguments{G, v2_upload(p0, k), v2_upload(p1, k), v2_upload(rA0, k), v2_upload(rB0, k),
      v2_upload(rC0, k), v2_upload(rS0, k), v2_upload(rBi0, k), v2_upload(rB1, k), v2_upload(rC1, k), v2_upload(rD1, k),
      {ECmp(1), ECmp(0)}, {ECmp(1), ECmp(1)}, tb});
  if (st13gr.op.can_implement(*st13gr.args) != cutlass::Status::kSuccess) return 1;
  if (v2_ws(st13gr.op.get_workspace_size(*st13gr.args))) return 2;
  if (st13gr.op.initialize(*st13gr.args, g_ws) != cutlass::Status::kSuccess) return 3;
  st13gr.ready = true;
  return 0;
}
extern "C" int v2ex13gr_run() {
  if (!st13gr.ready) return 5;
  return st13gr.op.run() == cutlass::Status::kSuccess ? 0 : 4;
}
'''),
    "cutlass15_visitor": dict(units="K0336", local=[], blocks=[
        ("ex15v", E15V, 62, "using ElementAccumulator", r"^constexpr int kElementsPerElementE", r";\s*$")],
        entry=r'''
// examples/15_ampere_sparse_tensorop_gemm/ampere_sparse_tensorop_gemm_with_visitor.cu:186-290: problem (M, N, K); A compressed
// to [M, K / kSparse] with its metadata reordered (cutlass::reorder_meta), here from the dense input in setup, untimed (the
// example fills both at random); the epilogue-visitor tree D = acc + C (C an auxiliary load of an s32 [M, N] row-major
// matrix, :258-262; D an auxiliary store, :263-266), as v2f_sparse_s8s32's D = A @ B + C.
struct v2ex15_state {
  typename ex15v::Gemm::Arguments args;
  void* dev_a = nullptr;
  void* dev_e = nullptr;
  bool ready = false;
};
static v2ex15_state st15;

extern "C" int v2ex15_setup(int const* d, void const* a, void const* b, void const* c, void* out) {
  using G = ex15v::Gemm;
  using EA = ex15v::ElementInputA; using LA = ex15v::LayoutInputA; using LB = ex15v::LayoutInputB;
  using EE = ex15v::ElementInputE; using LE = ex15v::ReorderedLayoutInputE;
  int M = d[0], N = d[1], K = d[2];
  st15.ready = false;
  if (d[3] != 1 || d[4] != 0 || d[5] != 1) return 1;
  constexpr int kS = ex15v::kSparse, kEPE = ex15v::kElementsPerElementE;
  if (K % (kS * kEPE * 4) || M % 32) return 1;
  std::vector<EA> dense(size_t(M) * K);
  if (cudaMemcpy(dense.data(), a, dense.size() * sizeof(EA), cudaMemcpyDeviceToHost) != cudaSuccess) return 4;
  std::vector<EA> comp;
  std::vector<EE> meta;
  int rc = v2_compress<EA, LA, EE>(dense, M, K, comp, meta);
  if (rc) return rc;
  int ecols = K / kS / kEPE;
  LE le = LE::packed(cutlass::MatrixCoord(M, ecols));
  std::vector<EE> meta_r(le.capacity(cutlass::MatrixCoord(M, ecols)), EE(0));
  cutlass::reorder_meta(cutlass::TensorRef<EE, LE>(meta_r.data(), le),
                        cutlass::TensorRef<EE, cutlass::layout::RowMajor>(meta.data(), cutlass::layout::RowMajor(ecols)),
                        {M, N, ecols});
  if (st15.dev_a) { cudaFree(st15.dev_a); st15.dev_a = nullptr; }
  if (st15.dev_e) { cudaFree(st15.dev_e); st15.dev_e = nullptr; }
  if (cudaMalloc(&st15.dev_a, comp.size() * sizeof(EA)) != cudaSuccess) return 2;
  if (cudaMalloc(&st15.dev_e, meta_r.size() * sizeof(EE)) != cudaSuccess) return 2;
  cudaMemcpy(st15.dev_a, comp.data(), comp.size() * sizeof(EA), cudaMemcpyHostToDevice);
  cudaMemcpy(st15.dev_e, meta_r.data(), meta_r.size() * sizeof(EE), cudaMemcpyHostToDevice);
  typename ex15v::Bias::Arguments bias_arguments{(ex15v::ElementComputeEpilogue*)c, ex15v::ElementComputeEpilogue(0),
                                                 {int64_t(N), cute::_1{}, int64_t(M) * N}};
  typename ex15v::Output::Arguments output_arguments{(ex15v::ElementOutput*)out, {int64_t(N), cute::_1{}, int64_t(M) * N}};
  typename ex15v::EVTOutput::Arguments callback_arguments{{{}, bias_arguments, {}}, output_arguments};
  st15.args = typename G::Arguments{{M, N, K}, {(EA*)st15.dev_a, LA::packed(cutlass::MatrixCoord(M, K / kS))},
                                    {(ex15v::ElementInputB*)b, LB::packed(cutlass::MatrixCoord(K, N))},
                                    {(EE*)st15.dev_e, le}, callback_arguments};
  G op;
  if (op.can_implement(st15.args) != cutlass::Status::kSuccess) return 1;
  if (v2_ws(G::get_workspace_size(st15.args))) return 2;
  st15.ready = true;
  return 0;
}
extern "C" int v2ex15_run() {
  if (!st15.ready) return 5;
  return v2_run_op<ex15v::Gemm>(st15.args);
}
'''),
    "cutlass29_3xtf32_cplx": dict(units="K0503", local=[], blocks=[
        ("ex29", E29, 205, "using LayoutInputA", r"^using Gemm_3xTF32 = ", r"cutlass::arch::OpMultiplyAddComplexFastF32>;\s*$")],
        entry=r'''
// examples/29_ampere_3xtf32_fast_accurate_tensorop_complex_gemm/29_3xtf32_complex_gemm.cu:390-396: Gemm_3xTF32 (GemmComplex,
// OpMultiplyAddComplexFastF32) arguments {problem, A, B, C, D, {alpha, beta}, split-K 1}; the example's layouts (ColumnMajor A,
// RowMajor B and D) and transforms (none): flags ta 0, tb 1, tc 1, ca 0, cb 0
extern "C" int v2ex29_run(int M, int N, int K, int ta, int tb, int tc, int ca, int cb, void* a, void* b, void* d) {
  using G = ex29::Gemm_3xTF32;
  using E = cutlass::complex<float>;
  if (ta != 0 || tb != 1 || tc != 1 || ca != 0 || cb != 0) return 1;
  typename G::Arguments args{{M, N, K}, {(E*)a, G::LayoutA::packed(cutlass::MatrixCoord(M, K))},
      {(E*)b, G::LayoutB::packed(cutlass::MatrixCoord(K, N))}, {(E*)d, G::LayoutC::packed(cutlass::MatrixCoord(M, N))},
      {(E*)d, G::LayoutC::packed(cutlass::MatrixCoord(M, N))}, {E(1.f, 0.f), E(0.f, 0.f)}, 1};
  return v2_run_op<G>(args);
}
'''),
    "cutlass31_syrk": dict(units="K0892", local=[], blocks=[
        (None, E31, 75, "cudaError_t CutlassSsyrkNN(", r"^cudaError_t CutlassSsyrkNN", r"^\}\s*$")],
        entry=r'''
// examples/31_basic_syrk/basic_syrk.cu:75-165 (the example's launcher, copied above): column-major A [N, K] (lda N) and C [N, N]
// (ldc N), the lower triangle; alpha 1, beta 0 (C = D; its upper triangle untouched)
extern "C" int v2ex31_run(int N, int K, int ta, int tc, int lower, void* a, void* d) {
  if (ta != 0 || tc != 0 || lower != 1) return 1;
  return CutlassSsyrkNN(N, K, 1.0, static_cast<double const*>(a), N, 0.0, static_cast<double*>(d), N) == cudaSuccess ? 0 : 4;
}
'''),
    "cutlass32_trmm": dict(units="K0707", local=[], blocks=[
        (None, E32, 75, "cudaError_t CutlassStrmmNN(", r"^cudaError_t CutlassStrmmNN", r"^\}\s*$")],
        entry=r'''
// examples/32_basic_trmm/basic_trmm.cu:75-170 (the example's launcher, copied above): left side, lower, non-unit diagonal;
// column-major A [M, M] (lda M), B [M, N] (ldb M) and D [M, N] (ldc M); alpha 1
extern "C" int v2ex32_run(int M, int N, int left, int lower, int unit, int ta, int tb, int tc, void* a, void* b, void* d) {
  if (left != 1 || lower != 1 || unit != 0 || ta != 0 || tb != 0 || tc != 0) return 1;
  return CutlassStrmmNN(M, N, 1.0, static_cast<double const*>(a), M, static_cast<double const*>(b), M, static_cast<double*>(d), M)
      == cudaSuccess ? 0 : 4;
}
'''),
    "cutlass33_symm": dict(units="K0204", local=[], blocks=[
        ("ex33", E33, 172, "using LayoutInputA", r"^using Symm_3xTF32 = ", r"cutlass::arch::OpMultiplyAddFastF32>;\s*$")],
        entry=r'''
// examples/33_ampere_3xtf32_tensorop_symm/ampere_3xtf32_tensorop_symm.cu:405-422: Symm_3xTF32 arguments (kGemm, problem
// (M, N, M) on the left side, batch 1, {alpha 1, beta 0}, A, B, C = D, batch strides, the column-major layouts' strides); the
// example's left side, lower fill and alignment 4 (:110-118)
extern "C" int v2ex33_run(int M, int N, int left, int lower, int ta, int tb, int tc, void* a, void* b, void* d) {
  using G = ex33::Symm_3xTF32;
  if (left != 1 || lower != 1 || ta != 0 || tb != 0 || tc != 0 || M % 4 || N % 4) return 1;
  typename G::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm, {M, N, M}, 1, {1.f, 0.f}, a, b, d, d,
      int64_t(M) * M, int64_t(M) * N, int64_t(M) * N, int64_t(M) * N,
      G::LayoutA::packed(cutlass::MatrixCoord(M, M)).stride(0), G::LayoutB::packed(cutlass::MatrixCoord(M, N)).stride(0),
      G::LayoutC::packed(cutlass::MatrixCoord(M, N)).stride(0), G::LayoutC::packed(cutlass::MatrixCoord(M, N)).stride(0)};
  return v2_run_op<G>(args);
}
'''),
    "cutlass43_ell": dict(units="K0398", local=[], blocks=[
        ("ex43", E43, 681, "using ElementA = cutlass::half_t;", r"using Gemm = typename cutlass::gemm::device::EllGemm", r"kStages, kAlignmentA, kAlignmentB>;\s*$")],
        entry=r'''
// examples/43_ell_block_sparse_gemm/ell_block_sparse_gemm.cu:498-509: EllGemm arguments (problem (M, N, K), the blocked-ELL
// values [M, ell_cols] (RowMajor), B, C = D, the block-column indices [M / block, ell_cols / block] (int32), ell_cols, the block
// size, base 0 (the example's default), {alpha 1, beta 0}); the values and indices are packed from the dense A by the harness in
// setup, untimed; the example's layouts: RowMajor A, ColumnMajor B and D (flags 1, 0, 0)
extern "C" int v2ex43_run(int M, int N, int K, int ta, int tb, int tc, int ec, int bs, void* vals, void* idx, void* b, void* d) {
  using G = ex43::Gemm;
  if (ta != 1 || tb != 0 || tc != 0) return 1;
  typename G::Arguments args({M, N, K}, {(ex43::ElementA*)vals, ex43::LayoutA::packed(cutlass::MatrixCoord(M, ec))},
      {(ex43::ElementB*)b, ex43::LayoutB::packed(cutlass::MatrixCoord(K, N))},
      {(ex43::ElementOutput*)d, ex43::LayoutC::packed(cutlass::MatrixCoord(M, N))},
      {(ex43::ElementOutput*)d, ex43::LayoutC::packed(cutlass::MatrixCoord(M, N))}, (int32_t*)idx, ec, bs, 0, {1.f, 0.f});
  return v2_run_op<G>(args);
}
'''),
    "cutlass59_gather": dict(units="K0290", local=["ampere_conv_kernel.h", "gather_tensor.hpp"], blocks=[
        (None, E59, 71, "using namespace cute;", r"void kernel_entrypoint", r"^\}\s*$")],
        entry=r'''
// examples/59_ampere_gather_scatter_conv/ampere_gather_scatter_conv.cu:176-270 (ampere_gather_scatter_conv_fprop), without its
// timing loop and prints: the kernel's static shape (D, H, W, C, K, T, R, S), N a multiple of the CTA tiler's N; the gather
// layout of the input voxels (IndexedGather over gi, rows of C channels), the KTRSC filter layout, the scatter layout of the
// output voxels (rows of K channels over si); one launch of kernel_entrypoint (copied above) with the example's grid and shared
// memory size.
extern "C" int v2ex59_run(int N_, int D_, int H_, int W_, int C_, int K_, int T_, int R_, int S_, void* x, void* w, void* gi,
                          void* si, void* y) {
  auto D = typename AmpereUnpredicatedFprop::D{};
  auto H = typename AmpereUnpredicatedFprop::H{};
  auto W = typename AmpereUnpredicatedFprop::W{};
  auto Z = typename AmpereUnpredicatedFprop::Z{};
  auto P = typename AmpereUnpredicatedFprop::P{};
  auto Q = typename AmpereUnpredicatedFprop::Q{};
  auto C = typename AmpereUnpredicatedFprop::C{};
  auto K = typename AmpereUnpredicatedFprop::K{};
  auto S = typename AmpereUnpredicatedFprop::S{};
  auto R = typename AmpereUnpredicatedFprop::R{};
  auto T = typename AmpereUnpredicatedFprop::T{};
  if (D_ != int(D) || H_ != int(H) || W_ != int(W) || C_ != int(C) || K_ != int(K) || T_ != int(T) || R_ != int(R) ||
      S_ != int(S)) return 1;
  int N = N_;
  if (N % int(typename AmpereUnpredicatedFprop::Tiler_N{}) != 0) return 1;
  uint32_t* gather_idx_buf = static_cast<uint32_t*>(gi);
  uint32_t* scatter_idx_buf = static_cast<uint32_t*>(si);
  auto filter_layout = AmpereUnpredicatedFprop::GmemLayoutFlt{};
  auto output_layout = make_ordered_layout(
    make_shape( K,   make_shape( N,   Z,   P,   Q)),
    make_tuple(_0{}, make_tuple(_4{},_3{},_2{},_1{})));
  auto EG = E<0>{};
  auto EC = E<1>{};
  auto xformed_act_logical_inner = make_layout(
    make_shape (make_shape (       N,      Z,    P,  Q), make_shape ( C,      T,    R,  S)),
    make_stride(make_stride(D*H*W*EG, H*W*EG, W*EG, EG), make_stride(EC, H*W*EG, W*EG, EG)));
  auto xformed_act_gather_outer = make_layout(
    make_shape(_1{},_1{}),
    make_stride(CustomStride{IndexedGather{gather_idx_buf}, C}, _1{}));
  auto xformed_act_composed_layout = composition(
    xformed_act_gather_outer,
    make_arithmetic_tuple(_0{}, _0{}),
    xformed_act_logical_inner);
  auto out_basis_stride = make_stride(
    E<1>{},
    make_stride(Z*P*Q*E<0>{}, P*Q*E<0>{}, Q*E<0>{}, _1{}*E<0>{}));
  auto out_basis_layout = make_layout(shape(output_layout), out_basis_stride);
  auto out_scatter_layout = make_layout(
    make_shape(_1{},_1{}),
    make_stride(CustomStride{IndexedGather{scatter_idx_buf}, K}, _1{}));
  auto out_composed_layout = composition(
    out_scatter_layout,
    make_arithmetic_tuple(_0{},_0{}),
    out_basis_layout);
  Tensor mXformedActGather = make_tensor(make_gmem_ptr(static_cast<float*>(x)), xformed_act_composed_layout);
  Tensor mFilter = make_tensor(make_gmem_ptr(static_cast<float*>(w)), filter_layout);
  Tensor mOutputScatter = make_tensor(make_gmem_ptr(static_cast<float*>(y)), out_composed_layout);
  Tensor gOutput_mn = zipped_divide(mOutputScatter, typename AmpereUnpredicatedFprop::TilerOut{});
  dim3 lauch_grid {static_cast<uint32_t>(size<1,1>(gOutput_mn)), static_cast<uint32_t>(size<1,0>(gOutput_mn)), 1};
  constexpr size_t smem_size = sizeof(typename AmpereUnpredicatedFprop::SharedStorage);
  if (cudaFuncSetAttribute(
      kernel_entrypoint<AmpereUnpredicatedFprop, decltype(mFilter), decltype(mXformedActGather), decltype(mOutputScatter)>,
      cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size) != cudaSuccess) return 3;
  kernel_entrypoint<AmpereUnpredicatedFprop, decltype(mFilter), decltype(mXformedActGather), decltype(mOutputScatter)>
    <<<lauch_grid, AmpereUnpredicatedFprop::MaxThreadsPerBlock, smem_size>>>(mFilter, mXformedActGather, mOutputScatter);
  return cudaPeekAtLastError() == cudaSuccess ? 0 : 4;
}
'''),
}

INC_RE = re.compile(r'^\s*#include\s+[<"]((?:cutlass|cute)/[^>"]+)[>"]', re.M)
SKIP_INC = ("cutlass/util/command_line.h",)


def main(cu_tree, out_dir):
    commit = subprocess.run(["git", "-C", cu_tree, "log", "-1", "--format=%h"], capture_output=True, text=True).stdout.strip() or "?"
    index = {}
    for name, w in WRAPPERS.items():
        incs, body, ranges, open_ns = [], [], [], None
        for ns, f, a, first, after_re, end_re in w["blocks"]:
            text = open(os.path.join(cu_tree, f)).read()
            for h in INC_RE.findall(text):
                if h not in incs and h not in SKIP_INC:
                    incs.append(h)
            lines = text.split("\n")
            if not lines[a - 1].strip().startswith(first):
                raise SystemExit(f"{f}:{a} does not start with '{first}' (the example changed?)")
            at = next((i for i in range(a, len(lines) + 1) if re.search(after_re, lines[i - 1])), None)
            b = None if at is None else next((i for i in range(at, len(lines) + 1) if re.search(end_re, lines[i - 1])), None)
            if b is None:
                raise SystemExit(f"{f}: no end of the block from line {a}")
            code = "\n".join(lines[a - 1:b])
            ranges.append(f"{f}:{a}-{b}")
            if ns and ns == open_ns:      # a second block of the same namespace
                body[-1] = body[-1].rsplit(f"}}  // namespace {ns}\n", 1)[0] + f"// {f}:{a}-{b}, verbatim\n{code}\n}}  // namespace {ns}\n"
            else:
                body.append(f"\n// {f}:{a}-{b}, verbatim\n" + (f"namespace {ns} {{\n{code}\n}}  // namespace {ns}\n" if ns else code + "\n"))
            open_ns = ns
        head = (f"// GENERATED by inputs/expert_wrappers/v2/gen_b5_examples.py from CUTLASS {commit}: do not edit.\n"
                f"// Corpus unit(s) {w['units']}: the example's own code, verbatim (file:lines below), and an entry that builds the\n"
                f"// problem as the example's main() or runner does.\n")
        src = (head + "#include <cassert>\n#include <cmath>\n#include <memory>\n" + "".join(f'#include "{h}"\n' for h in incs)
               + "".join(f'#include "{h}"\n' for h in w["local"]) + GBW.PRE + "".join(body) + w["entry"])
        with open(os.path.join(out_dir, name + ".cu"), "w") as fh:
            fh.write(src)
        index[name] = {"units": w["units"], "blocks": ranges}
    for k, v in index.items():
        print(k, v)


if __name__ == "__main__":
    main(*sys.argv[1:3])
