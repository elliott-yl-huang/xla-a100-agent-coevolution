#!/usr/bin/env python3
"""Generate the wrappers of the batch-B3 CUTLASS example programs (gate G1 of the r03 pairing; written 2026-11-29).

    python3 -I inputs/expert_wrappers/v2/gen_fwd_examples.py <cutlass tree> <out dir>

Each example's type definitions are copied verbatim from the example (the line ranges below; the script stops if a range no
longer starts and ends where it should), inside a namespace of their own; the C entry under them builds the problem and the
arguments as the example's own main() does (file:lines in each entry's comment) and runs the device operator. The expert's
sources are only read. Entries: int <prefix>_run(the workload shape's ints..., pointers...) (tools/harness/references_v2.py
_B3_EXAMPLES); 0 on success, 1 when the kernel or the example's constraints refuse the problem, 2..4 on workspace, initialize
or run errors. A wrapper never changes the example's kernel: where the example takes options, its defaults are used.
"""
import os
import subprocess
import sys

# name -> (prefix of the blocks, [(namespace, example file, first line, last line, last-line text)], includes, entries)
PRE = r'''#include <cuda_runtime.h>

static void* g_ws = nullptr;
static size_t g_ws_bytes = 0;

static int v2ex_ws(size_t n) {
  if (n > g_ws_bytes) {
    if (g_ws) cudaFree(g_ws);
    if (cudaMalloc(&g_ws, n) != cudaSuccess) { g_ws = nullptr; g_ws_bytes = 0; return 2; }
    g_ws_bytes = n;
  }
  return 0;
}

template <typename Op>
static int v2ex_run_op(typename Op::Arguments const& args) {
  Op op;
  if (op.can_implement(args) != cutlass::Status::kSuccess) return 1;
  if (v2ex_ws(op.get_workspace_size(args))) return 2;
  if (op.initialize(args, g_ws) != cutlass::Status::kSuccess) return 3;
  return op() == cutlass::Status::kSuccess ? 0 : 4;
}

// N, H, W, C, K, R, S, stride, pad (dilation 1, cross-correlation), as the harness's shapes give them
static cutlass::conv::Conv2dProblemSize v2ex_ps2(int N, int H, int W, int C, int K, int R, int S, int st, int pd, int groups = 1,
                                                 int splitk = 1) {
  return cutlass::conv::Conv2dProblemSize(N, H, W, C, K, R, S, (H + 2 * pd - R) / st + 1, (W + 2 * pd - S) / st + 1, pd, pd, st, st,
                                          1, 1, cutlass::conv::Mode::kCrossCorrelation, splitk, groups);
}

static cutlass::conv::Conv3dProblemSize v2ex_ps3(int N, int D, int H, int W, int C, int K, int T, int R, int S, int st, int pd) {
  return cutlass::conv::Conv3dProblemSize(N, D, H, W, C, K, T, R, S, (D + 2 * pd - T) / st + 1, (H + 2 * pd - R) / st + 1,
                                          (W + 2 * pd - S) / st + 1, pd, pd, pd, st, st, st, 1, 1, 1,
                                          cutlass::conv::Mode::kCrossCorrelation, 1, 1);
}

// A plain implicit-GEMM convolution: tensors packed in the extents of the operator, c the source (or a per-channel bias at
// stride 0, as example 17 passes it), d the output.
template <typename NS, typename Op, typename PS>
static int v2ex_implicit(PS const& ps, void const* a, void const* b, void const* c, bool c_is_bias, void* d,
                         typename Op::EpilogueOutputOp::Params const& ep) {
  using EA = typename Op::ElementA; using EB = typename Op::ElementB; using EC = typename Op::ElementC;
  using LA = typename Op::LayoutA; using LB = typename Op::LayoutB; using LC = typename Op::LayoutC;
  auto ea = cutlass::conv::implicit_gemm_tensor_a_extent(Op::kConvolutionalOperator, ps);
  auto eb = cutlass::conv::implicit_gemm_tensor_b_extent(Op::kConvolutionalOperator, ps);
  auto ec = cutlass::conv::implicit_gemm_tensor_c_extent(Op::kConvolutionalOperator, ps);
  cutlass::TensorRef<EC, LC> rc = c_is_bias ? cutlass::TensorRef<EC, LC>((EC*)c, LC(typename LC::Stride(0)))
                                            : cutlass::TensorRef<EC, LC>((EC*)c, LC::packed(ec));
  typename Op::Arguments args{ps, {(EA*)a, LA::packed(ea)}, {(EB*)b, LB::packed(eb)}, rc, {(EC*)d, LC::packed(ec)}, ep};
  return v2ex_run_op<Op>(args);
}
'''

CONV_INC = ['cutlass/cutlass.h', 'cutlass/conv/kernel/default_conv2d_fprop.h', 'cutlass/conv/kernel/default_conv2d_dgrad.h',
            'cutlass/conv/device/implicit_gemm_convolution.h', 'cutlass/epilogue/thread/linear_combination.h',
            'cutlass/epilogue/thread/linear_combination_relu.h']
E = "examples/"
FWD_ARGS = ("int N, int H, int W, int C, int K, int R, int S, int st, int pd, int epi, void const* x, void const* w, void* y, "
            "void const* bias, void const* res")

WRAPPERS = {
    "cutlass16_fprop": dict(
        units="K0289 (A29)", inc=CONV_INC,
        blocks=[("ex16", E + "16_ampere_tensorop_conv2dfprop/ampere_tensorop_conv2dfprop.cu", 234, 301, "using ImplicitGemm =")],
        entry=f'''// v2d_fprop2d_f16f32 [N, H, W, C, K, R, S, stride, pad, epi]: x [N,H,W,C], w [K,R,S,C] fp16 -> y [N,P,Q,K] f32. The example's
// epilogue is LinearCombination (alpha 1, beta 0, its defaults), so only epi 0; its kernel is unity-stride (OutputStride kUnity).
// Arguments as the example's profile run builds them (ampere_tensorop_conv2dfprop.cu:597-640): packed NHWC tensors.
extern "C" int v2ex16_run({FWD_ARGS}) {{
  if (epi != 0) return 1;
  return v2ex_implicit<void, ex16::ImplicitGemm>(v2ex_ps2(N, H, W, C, K, R, S, st, pd), x, w, y, false, y,
      {{ex16::ElementComputeEpilogue(1), ex16::ElementComputeEpilogue(0)}});
}}
'''),
    "cutlass17_fprop_bias": dict(
        units="K0958 (A43)", inc=CONV_INC,
        blocks=[("ex17", E + "17_fprop_per_channel_bias/fprop_per_channel_bias.cu", 60, 122, "using ImplicitGemm =")],
        entry=f'''// v2d_fprop2d_f16f32 epi 1: y = relu(conv(x, w) + bias), bias [K] f32 passed as the C tensor at stride 0 and alpha 1, as the
// example does (fprop_per_channel_bias.cu:184-198, LinearCombinationRelu with ScaleType::NoBetaScaling: D = relu(alpha * acc + C)).
extern "C" int v2ex17_run({FWD_ARGS}) {{
  if (epi != 1) return 1;
  return v2ex_implicit<void, ex17::ImplicitGemm>(v2ex_ps2(N, H, W, C, K, R, S, st, pd), x, w, bias, true, y,
      {{ex17::ElementComputeEpilogue(1)}});
}}
'''),
    "cutlass28_3xtf32": dict(
        units="K0891 (A28)", inc=CONV_INC,
        blocks=[("ex28", E + "28_ampere_3xtf32_fast_accurate_tensorop_fprop/ampere_3xtf32_fast_accurate_tensorop_fprop.cu", 64, 145,
                 "using ImplicitGemm_1xTF32 =")],
        entry=f'''// v2d_fprop2d_f32 epi 0 with the example's 3xTF32 kernel (ImplicitGemm_3xTF32, OpMultiplyAddFastF32); LinearCombination,
// alpha 1, beta 0 (the example's defaults; its arguments at ampere_3xtf32_fast_accurate_tensorop_fprop.cu:463-520).
extern "C" int v2ex28_run({FWD_ARGS}) {{
  if (epi != 0) return 1;
  return v2ex_implicit<void, ex28::ImplicitGemm_3xTF32>(v2ex_ps2(N, H, W, C, K, R, S, st, pd), x, w, y, false, y,
      {{ex28::ElementComputeEpilogue(1), ex28::ElementComputeEpilogue(0)}});
}}
'''),
    "cutlass34_deconv": dict(
        units="K0890 (A25)", inc=CONV_INC,
        blocks=[("ex34", E + "34_transposed_conv2d/34_transposed_conv2d.cu", 63, 128, "using ImplicitGemm =")],
        entry=f'''// v2d_deconv2d_f16 [N, H, W, C, K, R, S, stride, pad, epi] in CUTLASS's kDeconv convention: x [N,P,Q,K] -> y [N,H,W,C].
// The example computes the transposed convolution as a strided Dgrad (34_transposed_conv2d.cu:455-486): problem size with the
// transposed output as the activation, x as Dgrad's output gradient, the filter as Dgrad's [K, R, S, C] (the harness side passes
// w [C, R, S, K] with its first and last axes swapped, untimed: references_v2._deconv_to_dgrad_filter). The example requires
// padding = filter / 2 (:178); alpha 1, beta 0.
extern "C" int v2ex34_run({FWD_ARGS}) {{
  if (epi != 0 || pd != R / 2 || pd != S / 2) return 1;
  return v2ex_implicit<void, ex34::ImplicitGemm>(v2ex_ps2(N, H, W, C, K, R, S, st, pd), x, w, y, false, y,
      {{ex34::ElementComputeEpilogue(1), ex34::ElementComputeEpilogue(0)}});
}}
'''),
    "cutlass42_group": dict(
        units="K0300 (A40)", inc=CONV_INC + ['cutlass/conv/kernel/default_conv2d_group_fprop.h'],
        blocks=[("ex42", E + "42_ampere_tensorop_group_conv/ampere_tensorop_group_conv.cu", 71, 169, "using OptimizedSingleGroupOperation =")],
        entry='''// v2d_group2d_f16f32 [N, H, W, C, K, R, S, stride, pad, groups]: x [N,H,W,C], w [K,R,S,C/g] fp16 -> y [N,P,Q,K] f32. The example's
// dispatch without --optimized (ampere_tensorop_group_conv.cu:634-651): K/g below the CTA's N -> AnalyticMultipleGroupOperation,
// else AnalyticSingleGroupOperation; arguments as :479-493 (alpha 1, beta 0).
extern "C" int v2ex42_run(int N, int H, int W, int C, int K, int R, int S, int st, int pd, int g, void const* x, void const* w, void* y) {
  if (g < 1 || C % g || K % g) return 1;
  auto ps = v2ex_ps2(N, H, W, C, K, R, S, st, pd, g);
  if (K / g < ex42::ThreadblockShape::kN)
    return v2ex_implicit<void, ex42::AnalyticMultipleGroupOperation>(ps, x, w, y, false, y,
        {ex42::ElementComputeEpilogue(1), ex42::ElementComputeEpilogue(0)});
  return v2ex_implicit<void, ex42::AnalyticSingleGroupOperation>(ps, x, w, y, false, y,
      {ex42::ElementComputeEpilogue(1), ex42::ElementComputeEpilogue(0)});
}
'''),
    "cutlass46_depthwise": dict(
        units="K0299 (A38)", inc=['cutlass/cutlass.h', 'cutlass/conv/kernel/default_depthwise_fprop.h',
                                  'cutlass/conv/device/direct_convolution.h', 'cutlass/epilogue/thread/linear_combination.h'],
        blocks=[("ex46", E + "46_depthwise_simt_conv2dfprop/depthwise_simt_conv2dfprop.cu", 80, 171, "using Direct2dConv =")],
        entry='''// v2d_depthwise2d_f16 [N, H, W, C, R, S, stride, pad]: x [N,H,W,C], w [C,R,S,1] -> y [N,P,Q,C], groups = C. The example's kernel
// takes a 3x3 filter, stride and dilation 1 (kFixedStrideDilation) and C a multiple of groups_per_cta; its default split-K 1;
// the transposed-filter workspace as its tensor_b_transpose (depthwise_simt_conv2dfprop.cu:460-480); alpha 1, beta 0.
static void* g_wt = nullptr;
static size_t g_wt_bytes = 0;
extern "C" int v2ex46_run(int N, int H, int W, int C, int R, int S, int st, int pd, void const* x, void const* w, void* y) {
  using namespace ex46;
  if (R != 3 || S != 3 || st != 1) return 1;
  auto ps = v2ex_ps2(N, H, W, C, C, R, S, st, pd, C, 1);
  size_t wt = size_t(C) * R * S * sizeof(ElementInputB);
  if (wt > g_wt_bytes) {
    if (g_wt) cudaFree(g_wt);
    if (cudaMalloc(&g_wt, wt) != cudaSuccess) { g_wt = nullptr; g_wt_bytes = 0; return 2; }
    g_wt_bytes = wt;
  }
  typename Direct2dConv::Arguments args{ps,
      {(ElementInputA*)x, LayoutInputA::packed(ps.activation_extent())},
      {(ElementInputB*)w, LayoutInputB::packed(ps.filter_extent())},
      {(ElementOutput*)y, LayoutOutput::packed(ps.output_extent())},
      {(ElementOutput*)y, LayoutOutput::packed(ps.output_extent())},
      {ElementComputeEpilogue(1), ElementComputeEpilogue(0)},
      {(ElementInputB*)g_wt, LayoutInputB::packed(ps.filter_extent())}};
  return v2ex_run_op<Direct2dConv>(args);
}
'''),
    "cutlass13_b2b": dict(
        units="K0607, K0610 (A41)", ex_dir="13_two_tensor_op_fusion",
        inc=CONV_INC + ['device/b2b_implicit_gemm_convolution.h'],
        blocks=[("ex13rf", E + "13_two_tensor_op_fusion/fused_two_convs_f16_sm80_rf.cu", 147, 203, "  using B2bConv2dFprop ="),
                ("ex13shmem", E + "13_two_tensor_op_fusion/fused_two_convs_f16_sm80_shmem.cu", 148, 206, "  using B2bConv2dFprop =")],
        entry='''// v2d_b2b2d_f16 [N, H, W, C, K0, K1]: h = relu(conv3x3(x, w0, pad 1) + b0); y = relu(conv1x1(h, w1) + b1), fp16. Problem sizes as
// fused_two_convs_f16_sm80_*.cu:45-60 with the workload's N, H, W, C, K0, K1; arguments as B2bFusedConv2dRun (b2b_conv2d_run.h:
// 543-557): alpha0 1 (no per-channel scale: :490), the built-in Bias0 [1, K0], beta0 0 (C0 not read), C1 = bias1 at stride 0,
// alpha1 1 and beta1 1 (the example's values). The fused kernel ties K0 and K1 to its tiles; can_implement refuses others.
template <typename Op, typename ECompute>
static int v2ex13(int N, int H, int W, int C, int K0, int K1, void const* x, void const* w0, void const* b0, void const* w1,
                  void const* b1, void* y) {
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
      {(EC*)b1, LC(typename LC::Stride(0))},
      {(EC*)y, LC::packed(ps1.output_extent())},
      {ECompute(1), ECompute(0)}, {ECompute(1), ECompute(1)}, cutlass::conv::SplitKMode::kSerial);
  return v2ex_run_op<Op>(args);
}
extern "C" int v2ex13rf_run(int N, int H, int W, int C, int K0, int K1, void const* x, void const* w0, void const* b0,
                            void const* w1, void const* b1, void* y) {
  return v2ex13<ex13rf::B2bConv2dFprop, ex13rf::ElementCompute>(N, H, W, C, K0, K1, x, w0, b0, w1, b1, y);
}
extern "C" int v2ex13shmem_run(int N, int H, int W, int C, int K0, int K1, void const* x, void const* w0, void const* b0,
                               void const* w1, void const* b1, void* y) {
  return v2ex13<ex13shmem::B2bConv2dFprop, ex13shmem::ElementCompute>(N, H, W, C, K0, K1, x, w0, b0, w1, b1, y);
}
'''),
    "cutlass25_ssr": dict(
        units="K0431, K0432 (A45)", inc=['cutlass/cutlass.h', 'cutlass/conv/kernel/default_conv2d_fprop_fusion.h',
                                        'cutlass/conv/kernel/default_conv3d_fprop_fusion.h',
                                        'cutlass/conv/device/implicit_gemm_convolution_fusion.h',
                                        'cutlass/epilogue/thread/linear_combination.h'],
        blocks=[("ex25", E + "25_ampere_fprop_mainloop_fusion/ampere_fprop_mainloop_fusion.cu", 77, 140, "using ImplicitGemmFusion ="),
                ("ex25_3d", E + "25_ampere_fprop_mainloop_fusion/ampere_3d_fprop_mainloop_fusion.cu", 77, 140, "using ImplicitGemmFusion =")],
        entry='''// v2d_ssr_fprop{2,3}d_f16: a = relu(x * scale + shift) per input channel inside the mainloop, y = conv(a, w) f32. Arguments as
// the examples build them (ampere_fprop_mainloop_fusion.cu:478-487, ampere_3d_fprop_mainloop_fusion.cu:484-493): A, B, the scale
// and the bias vectors [1, C] of A, C, D, alpha 1, beta 0 (their defaults).
template <typename Op, typename NSA, typename NSB, typename ESB, typename LSB, typename EO, typename LO, typename ECompute,
          typename PS>
static int v2ex_fusion(PS const& ps, void const* a, void const* b, void const* scale, void const* shift, void* d, int len) {
  auto ea = cutlass::conv::implicit_gemm_tensor_a_extent(Op::kConvolutionalOperator, ps);
  auto eb = cutlass::conv::implicit_gemm_tensor_b_extent(Op::kConvolutionalOperator, ps);
  auto ec = cutlass::conv::implicit_gemm_tensor_c_extent(Op::kConvolutionalOperator, ps);
  typename Op::Arguments args{ps, {(typename NSA::E*)a, NSA::L::packed(ea)}, {(typename NSB::E*)b, NSB::L::packed(eb)},
      {(ESB*)scale, LSB::packed({1, len})}, {(ESB*)shift, LSB::packed({1, len})},
      {(EO*)d, LO::packed(ec)}, {(EO*)d, LO::packed(ec)}, {ECompute(1), ECompute(0)}};
  return v2ex_run_op<Op>(args);
}
template <typename E_, typename L_> struct v2ex_t { using E = E_; using L = L_; };
extern "C" int v2ex25_run(int N, int H, int W, int C, int K, int R, int S, int st, int pd, void const* x, void const* w,
                          void const* scale, void const* shift, void* y) {
  using namespace ex25;
  return v2ex_fusion<ImplicitGemmFusion, v2ex_t<ElementInputA, LayoutInputA>, v2ex_t<ElementInputB, LayoutInputB>,
                     ElementInputScaleBias, LayoutInputScaleBias, ElementOutput, LayoutOutput, ElementComputeEpilogue>(
      v2ex_ps2(N, H, W, C, K, R, S, st, pd), x, w, scale, shift, y, C);
}
extern "C" int v2ex25_3d_run(int N, int D, int H, int W, int C, int K, int T, int R, int S, int st, int pd, void const* x,
                             void const* w, void const* scale, void const* shift, void* y) {
  using namespace ex25_3d;
  return v2ex_fusion<ImplicitGemmFusion, v2ex_t<ElementInputA, LayoutInputA>, v2ex_t<ElementInputB, LayoutInputB>,
                     ElementInputScaleBias, LayoutInputScaleBias, ElementOutput, LayoutOutput, ElementComputeEpilogue>(
      v2ex_ps3(N, D, H, W, C, K, T, R, S, st, pd), x, w, scale, shift, y, C);
}
'''),
    "cutlass26_ssr_wgrad": dict(
        units="K0174 (A46)", inc=['cutlass/cutlass.h', 'cutlass/conv/kernel/default_conv2d_wgrad_fusion.h',
                                 'cutlass/conv/device/implicit_gemm_convolution_fusion.h',
                                 'cutlass/epilogue/thread/linear_combination.h'],
        blocks=[("ex26", E + "26_ampere_wgrad_mainloop_fusion/ampere_wgrad_mainloop_fusion.cu", 74, 137, "using ImplicitGemmFusion =")],
        entry='''// v2c_ssr_wgrad2d_f16 [N, H, W, C, K, R, S, stride, pad]: dw = the weight gradient of conv2d(relu(x * scale + shift), w) for dy,
// scale and shift applied to B (the activation x) in the mainloop, f32 dw; arguments as ampere_wgrad_mainloop_fusion.cu:476-485
// (A = dy, B = x, the scale and bias vectors [1, C] of B, C, D, alpha 1, beta 0).
extern "C" int v2ex26_run(int N, int H, int W, int C, int K, int R, int S, int st, int pd, void const* dy, void const* x,
                          void const* scale, void const* shift, void* dw) {
  using namespace ex26;
  using Op = ImplicitGemmFusion;
  auto ps = v2ex_ps2(N, H, W, C, K, R, S, st, pd);
  auto ea = cutlass::conv::implicit_gemm_tensor_a_extent(Op::kConvolutionalOperator, ps);
  auto eb = cutlass::conv::implicit_gemm_tensor_b_extent(Op::kConvolutionalOperator, ps);
  auto ec = cutlass::conv::implicit_gemm_tensor_c_extent(Op::kConvolutionalOperator, ps);
  typename Op::Arguments args{ps, {(ElementInputA*)dy, LayoutInputA::packed(ea)}, {(ElementInputB*)x, LayoutInputB::packed(eb)},
      {(ElementInputScaleBias*)scale, LayoutInputScaleBias::packed({1, C})},
      {(ElementInputScaleBias*)shift, LayoutInputScaleBias::packed({1, C})},
      {(ElementOutput*)dw, LayoutOutput::packed(ec)}, {(ElementOutput*)dw, LayoutOutput::packed(ec)},
      {ElementComputeEpilogue(1), ElementComputeEpilogue(0)}};
  return v2ex_run_op<Op>(args);
}
'''),
}


def main(cu_tree, out_dir):
    commit = subprocess.run(["git", "-C", cu_tree, "log", "-1", "--format=%h"], capture_output=True, text=True).stdout.strip() or "?"
    index = {}
    for name, w in WRAPPERS.items():
        parts = [f"// GENERATED by inputs/expert_wrappers/v2/gen_fwd_examples.py from CUTLASS {commit}: do not edit.\n"
                 f"// Corpus units {w['units']}: the example's own type definitions, verbatim (file:lines per namespace), and an\n"
                 f"// entry that builds the problem as the example's main() does.\n"]
        parts += [f'#include "{h}"\n' for h in w["inc"]]
        parts.append(PRE)
        for ns, f, a, b, last in w["blocks"]:
            lines = open(os.path.join(cu_tree, f)).read().split("\n")
            block = lines[a - 1:b]
            if not (block[0].lstrip().startswith("using") and block[-1].startswith(last)):
                raise SystemExit(f"{f}:{a}-{b} does not run from a type alias to '{last}' (the example changed?)")
            parts.append(f"\n// {f}:{a}-{b}\nnamespace {ns} {{\n" + "\n".join(block) + f"\n}}  // namespace {ns}\n")
        parts.append("\n" + w["entry"])
        with open(os.path.join(out_dir, name + ".cu"), "w") as fh:
            fh.write("".join(parts))
        index[name] = {"units": w["units"], "blocks": [f"{f}:{a}-{b}" for ns, f, a, b, last in w["blocks"]], "ex_dir": w.get("ex_dir")}
    print(index)


if __name__ == "__main__":
    main(*sys.argv[1:3])
