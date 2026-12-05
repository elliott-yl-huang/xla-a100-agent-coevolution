#!/usr/bin/env python3
"""Generate the CUTLASS convolution wrappers of the v2 batch B2 (gate G1 of the pairing): one .cu file per workload family,
one namespace per corpus unit. Each unit's kernel type is the unit test's own definition, copied verbatim from its TEST
block in the pinned CUTLASS tree (the expert's sources are only read, never changed); the wrapper adds a C entry point
that builds the problem, checks can_implement and runs the device operator, as the unit testbed does
(test/unit/conv/device/conv2d_testbed.h, conv3d_testbed.h: implicit_gemm_tensor_{a,b,c}_extent, packed layouts, alpha 1,
beta 0, serial split-K 1).

    python3 -I inputs/expert_wrappers/v2/gen_conv_wrappers.py <cutlass tree> <out dir>

Entry points: int v2conv_<unit>(int const* d, void const* a, void const* b, void* c), where (a, b, c) are the implicit-GEMM
operands of the unit's operator (dgrad: a = dy, b = filter, c = dx; wgrad: a = dy, b = x, c = dw) and d holds
  2-D: N, H, W, C, K, R, S, stride, pad            (dilation 1, cross-correlation)
  3-D: N, D, H, W, C, K, T, R, S, stride, pad
Return 0 on success, 1 when the kernel refuses the problem (can_implement), 2..4 on workspace, initialize or run errors.
"""
import json
import re
import sys

BATCHES = __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "..", "expert_corpus_a100", "top250", "batches_v2.json")

# family -> (dims, [(unit, test file, test name, variant)])
UNITS = {
    "v2c_dgrad2d_f16": (2, [
        ("K0883", "conv2d_dgrad_implicit_gemm_f16nhwc_f16nhwc_f16nhwc_tensor_op_f16_sm80.cu",
         "SM80_Device_Conv2d_Dgrad_Optimized_ImplicitGemm_f16nhwc_f16nhwc_f16nhwc_tensor_op_f16", "128x128_64x3_64x64x64"),
        ("K0884", "conv2d_strided_dgrad_implicit_gemm_swizzling4_sm80.cu",
         "SM80_Device_Conv2d_Strided_Dgrad_Optimized_ImplicitGemm_f16nhwc_f16nhwc_f16nhwc_tensor_op_f32_swizzle4", "128x64_32x3_64x32x32"),
        ("K0885", "conv2d_dgrad_implicit_gemm_f16nhwc_f16nhwc_f16nhwc_tensor_op_f16_sm80.cu",
         "SM80_Device_Conv2d_Dgrad_Optimized_ImplicitGemm_f16nhwc_f16nhwc_f16nhwc_tensor_op_f16_align2", "128x64_64x3_64x32x64"),
        ("K0886", "conv2d_dgrad_implicit_gemm_f16nhwc_f16nhwc_f16nhwc_tensor_op_f16_sm80.cu",
         "SM80_Device_Conv2d_Dgrad_Optimized_ImplicitGemm_f16nhwc_f16nhwc_f16nhwc_tensor_op_f16_align4", "128x128_64x3_64x64x64"),
        ("K0887", "conv2d_dgrad_implicit_gemm_f16nhwc_f16nhwc_f16nhwc_tensor_op_f16_sm80.cu",
         "SM80_Device_Conv2d_Dgrad_Analytic_ImplicitGemm_f16nhwc_f16nhwc_f16nhwc_tensor_op_f16_align4", "128x128_64x3_64x64x64"),
        ("K0888", "conv2d_dgrad_implicit_gemm_f16nhwc_f16nhwc_f16nhwc_tensor_op_f16_sm80.cu",
         "SM80_Device_Conv2d_Dgrad_Analytic_ImplicitGemm_f16nhwc_f16nhwc_f16nhwc_tensor_op_f16", "128x128_64x3_64x64x64"),
    ]),
    "v2c_dgrad2d_f16f32": (2, [
        ("K0910", "conv2d_strided_dgrad_implicit_gemm_f16nhwc_f16nhwc_f32nhwc_tensor_op_f32_sm80.cu",
         "SM80_Device_Conv2d_Strided_Dgrad_Analytic_ImplicitGemm_f16nhwc_f16nhwc_f32nhwc_tensor_op_f32", "128x256_64x3_64x64x64"),
        ("K0913", "conv2d_strided_dgrad_implicit_gemm_f16nhwc_f16nhwc_f32nhwc_tensor_op_f32_sm80.cu",
         "SM80_Device_Conv2d_Strided_Dgrad_Analytic_ImplicitGemm_f16nhwc_f16nhwc_f32nhwc_tensor_op_f32", "128x256_32x3_64x64x32"),
        ("K0918", "conv2d_dgrad_implicit_gemm_f16nhwc_f16nhwc_f32nhwc_tensor_op_f32_sm80.cu",
         "SM80_Device_Conv2d_Dgrad_Optimized_ImplicitGemm_f16nhwc_f16nhwc_f32nhwc_tensor_op_f32_unity_stride", "128x128_64x4_64x64x64"),
        ("K0919", "conv2d_strided_dgrad_implicit_gemm_f16nhwc_f16nhwc_f32nhwc_tensor_op_f32_sm80.cu",
         "SM80_Device_Conv2d_Strided_Dgrad_Optimized_ImplicitGemm_f16nhwc_f16nhwc_f32nhwc_tensor_op_f32", "128x128_32x3_64x64x32"),
        ("K0925", "conv2d_strided_dgrad_implicit_gemm_f16nhwc_f16nhwc_f32nhwc_tensor_op_f32_sm80.cu",
         "SM80_Device_Conv2d_Strided_Dgrad_Optimized_ImplicitGemm_f16nhwc_f16nhwc_f32nhwc_tensor_op_f32_align4", "128x128_32x3_64x64x32"),
    ]),
    "v2c_dgrad2d_f32": (2, [
        ("K0905", "conv2d_dgrad_implicit_gemm_tf32nhwc_tf32nhwc_f32nhwc_tensor_op_f32_sm80.cu",
         "SM80_Device_Conv2d_Dgrad_Optimized_ImplicitGemm_tf32nhwc_tf32nhwc_f32nhwc_tensor_op_f32", "128x128_32x3_64x64x32"),
        ("K0911", "conv2d_strided_dgrad_implicit_gemm_tf32nhwc_tf32nhwc_f32nhwc_tensor_op_f32_sm80.cu",
         "SM80_Device_Conv2d_Strided_Dgrad_Optimized_ImplicitGemm_tf32nhwc_tf32nhwc_f32nhwc_tensor_op_f32_align4", "64x64_32x5_32x32x32"),
    ]),
    "v2c_wgrad2d_f16": (2, [
        ("K0477", "conv2d_wgrad_implicit_gemm_f16nhwc_f16nhwc_f16nhwc_tensor_op_f16_sm80.cu",
         "SM80_Device_Conv2d_Wgrad_Optimized_ImplicitGemm_f16nhwc_f16nhwc_f16nhwc_tensor_op_f16", "128x128_64x3_64x64x64"),
        ("K0478", "conv2d_wgrad_implicit_gemm_f16nhwc_f16nhwc_f16nhwc_tensor_op_f16_sm80.cu",
         "SM80_Device_Conv2d_Wgrad_Analytic_ImplicitGemm_f16nhwc_f16nhwc_f16nhwc_tensor_op_f16", "128x128_64x3_64x64x64"),
    ]),
    "v2c_wgrad2d_f16f32": (2, [
        ("K0039", "conv2d_wgrad_implicit_gemm_f16nhwc_f16nhwc_f32nhwc_tensor_op_f32_sm80.cu",
         "SM80_Device_Conv2d_Wgrad_Optimized_ImplicitGemm_f16nhwc_f16nhwc_f32nhwc_tensor_op_f32", "64x256_32x4_64x64x32"),
        ("K0042", "conv2d_wgrad_implicit_gemm_f16nhwc_f16nhwc_f32nhwc_tensor_op_f32_sm80.cu",
         "SM80_Device_Conv2d_Wgrad_Optimized_ImplicitGemm_f16nhwc_f16nhwc_f32nhwc_tensor_op_f32_align4", "128x128_32x3_64x64x32"),
        ("K0047", "conv2d_wgrad_implicit_gemm_f16nhwc_f16nhwc_f32nhwc_tensor_op_f32_sm80.cu",
         "SM80_Device_Conv2d_Wgrad_Optimized_ImplicitGemm_f16nhwc_f16nhwc_f32nhwc_tensor_op_f32", "128x128_32x3_64x64x32"),
    ]),
    "v2c_wgrad2d_f32": (2, [
        ("K0037", "conv2d_wgrad_implicit_gemm_tf32nhwc_tf32nhwc_f32nhwc_tensor_op_f32_sm80.cu",
         "SM80_Device_Conv2d_Wgrad_Optimized_ImplicitGemm_tf32nhwc_tf32nhwc_f32nhwc_tensor_op_f32", "128x128_32x3_64x64x32"),
        ("K0040", "conv2d_wgrad_implicit_gemm_tf32nhwc_tf32nhwc_f32nhwc_tensor_op_f32_sm80.cu",
         "SM80_Device_Conv2d_Wgrad_Optimized_ImplicitGemm_tf32nhwc_tf32nhwc_f32nhwc_tensor_op_f32_align1", "128x128_32x3_64x64x32"),
        ("K0046", "conv2d_wgrad_implicit_gemm_f32nhwc_f32nhwc_f32nhwc_simt_f32_sm80.cu",
         "SM80_Device_Conv2d_Wgrad_Optimized_ImplicitGemm_f32nhwc_f32nhwc_f32nhwc_simt_f32", "128x128_8x4_64x32x8"),
    ]),
    "v2c_dgrad3d_f16f32": (3, [
        ("K0758", "conv3d_dgrad_implicit_gemm_f16ndhwc_f16ndhwc_f32ndhwc_tensor_op_f32_sm80.cu",
         "SM80_Device_Conv3d_Dgrad_Optimized_ImplicitGemm_f16ndhwc_f16ndhwc_f32ndhwc_tensor_op_f32", "128x128_32x4_64x64x32"),
    ]),
    "v2c_dgrad3d_f32": (3, [
        ("K0762", "conv3d_dgrad_implicit_gemm_tf32ndhwc_tf32ndhwc_f32ndhwc_tensor_op_f32_sm80.cu",
         "SM80_Device_Conv3d_Dgrad_Optimized_ImplicitGemm_tf32ndhwc_tf32ndhwc_f32ndhwc_tensor_op_f32", "128x128_32x3_64x64x32"),
        ("K0765", "conv3d_dgrad_implicit_gemm_f32ndhwc_f32ndhwc_f32ndhwc_simt_f32_sm80.cu",
         "SM80_Device_Conv3d_Dgrad_Analytic_ImplicitGemm_f32ndhwc_f32ndhwc_f32ndhwc_simt_f32", "128x128_8x4_32x64x8"),
    ]),
    "v2c_wgrad3d_f16f32": (3, [
        ("K0469", "conv3d_wgrad_implicit_gemm_f16ndhwc_f16ndhwc_f32ndhwc_tensor_op_f32_sm80.cu",
         "SM80_Device_Conv3d_Wgrad_Optimized_ImplicitGemm_f16ndhwc_f16ndhwc_f32ndhwc_tensor_op_f32", "64x256_32x4_64x64x32"),
    ]),
    "v2c_wgrad3d_f32": (3, [
        ("K0470", "conv3d_wgrad_implicit_gemm_f32ndhwc_f32ndhwc_f32ndhwc_simt_f32_sm80.cu",
         "SM80_Device_Conv3d_Wgrad_Optimized_ImplicitGemm_f32ndhwc_f32ndhwc_f32ndhwc_simt_f32", "128x128_8x4_64x32x8"),
        ("K0475", "conv3d_wgrad_implicit_gemm_tf32ndhwc_tf32ndhwc_f32ndhwc_tensor_op_f32_sm80.cu",
         "SM80_Device_Conv3d_Wgrad_Optimized_ImplicitGemm_tf32ndhwc_tf32ndhwc_f32ndhwc_tensor_op_f32", "128x128_32x3_64x64x32"),
    ]),
}

HEAD = r'''// GENERATED by inputs/expert_wrappers/v2/gen_conv_wrappers.py from CUTLASS %(commit)s unit tests: do not edit.
// Family %(family)s. Each namespace holds one corpus unit's kernel type, copied verbatim from its TEST block (file:lines below).
#include "cutlass/cutlass.h"
#include "cutlass/conv/kernel/default_conv2d_dgrad.h"
#include "cutlass/conv/kernel/default_conv2d_wgrad.h"
#include "cutlass/conv/kernel/default_conv3d_dgrad.h"
#include "cutlass/conv/kernel/default_conv3d_wgrad.h"
#include "cutlass/conv/device/implicit_gemm_convolution.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include <cuda_runtime.h>

static void* g_ws = nullptr;
static size_t g_ws_bytes = 0;

template <typename Op, typename PS>
static int v2conv_run(PS const& ps, void const* a, void const* b, void* c) {
  using EA = typename Op::ElementA; using EB = typename Op::ElementB; using EC = typename Op::ElementC;
  using LA = typename Op::LayoutA; using LB = typename Op::LayoutB; using LC = typename Op::LayoutC;
  using ECompute = typename Op::EpilogueOutputOp::ElementCompute;
  auto ea = cutlass::conv::implicit_gemm_tensor_a_extent(Op::kConvolutionalOperator, ps);
  auto eb = cutlass::conv::implicit_gemm_tensor_b_extent(Op::kConvolutionalOperator, ps);
  auto ec = cutlass::conv::implicit_gemm_tensor_c_extent(Op::kConvolutionalOperator, ps);
  typename Op::Arguments args{ps,
      {static_cast<EA*>(const_cast<void*>(a)), LA::packed(ea)}, {static_cast<EB*>(const_cast<void*>(b)), LB::packed(eb)},
      {static_cast<EC*>(c), LC::packed(ec)}, {static_cast<EC*>(c), LC::packed(ec)}, {ECompute(1), ECompute(0)}};
  Op op;
  if (op.can_implement(args) != cutlass::Status::kSuccess) return 1;
  size_t ws = op.get_workspace_size(args);
  if (ws > g_ws_bytes) {
    if (g_ws) cudaFree(g_ws);
    if (cudaMalloc(&g_ws, ws) != cudaSuccess) return 2;
    g_ws_bytes = ws;
  }
  if (op.initialize(args, g_ws) != cutlass::Status::kSuccess) return 3;
  return op() == cutlass::Status::kSuccess ? 0 : 4;
}

static cutlass::conv::Conv2dProblemSize v2conv_ps2(int const* d) {  // N, H, W, C, K, R, S, stride, pad
  int N = d[0], H = d[1], W = d[2], C = d[3], K = d[4], R = d[5], S = d[6], st = d[7], pd = d[8];
  return cutlass::conv::Conv2dProblemSize(N, H, W, C, K, R, S, (H + 2 * pd - R) / st + 1, (W + 2 * pd - S) / st + 1, pd, pd, st, st,
                                          1, 1, cutlass::conv::Mode::kCrossCorrelation, 1, 1);
}

static cutlass::conv::Conv3dProblemSize v2conv_ps3(int const* d) {  // N, D, H, W, C, K, T, R, S, stride, pad
  int N = d[0], D = d[1], H = d[2], W = d[3], C = d[4], K = d[5], T = d[6], R = d[7], S = d[8], st = d[9], pd = d[10];
  return cutlass::conv::Conv3dProblemSize(N, D, H, W, C, K, T, R, S, (D + 2 * pd - T) / st + 1, (H + 2 * pd - R) / st + 1,
                                          (W + 2 * pd - S) / st + 1, pd, pd, pd, st, st, st, 1, 1, 1,
                                          cutlass::conv::Mode::kCrossCorrelation, 1, 1);
}
'''


# Batch B3 (round r03, written 2026-11-29): forward, transposed and grouped convolution unit tests. unit -> (family, dims, kind);
# the test file and TEST name come from inputs/expert_corpus_a100/top250/batches_v2.json. kind: fwd (plain epilogue), bcast
# (LinearCombinationBiasElementwise<ReLu>: relu(acc + bias)), resid (LinearCombinationResidualBlock<Identity, plus, ReLu>:
# relu(acc + bias + residual)), group (grouped fprop; the problem size carries the group count).
B3_UNITS = {
    "K0282": ("v2d_fprop2d_f16", 2, "fwd"), "K0283": ("v2d_fprop2d_f16", 2, "fwd"), "K0284": ("v2d_fprop2d_f16", 2, "fwd"),
    "K0285": ("v2d_fprop2d_f16", 2, "fwd"), "K0286": ("v2d_fprop2d_f16", 2, "fwd"), "K0753": ("v2d_fprop2d_f16", 2, "fwd"),
    "K0744": ("v2d_fprop2d_f16", 2, "fwd"), "K0739": ("v2d_fprop2d_f16", 2, "fwd"), "K0748": ("v2d_fprop2d_f16", 2, "fwd"),
    "K0757": ("v2d_fprop2d_f16", 2, "fwd"), "K0755": ("v2d_fprop2d_f16", 2, "fwd"), "K0746": ("v2d_fprop2d_f16", 2, "fwd"),
    "K0754": ("v2d_fprop2d_f16f32", 2, "fwd"),
    "K0741": ("v2d_fprop2d_f32", 2, "fwd"), "K0751": ("v2d_fprop2d_f32", 2, "fwd"), "K0752": ("v2d_fprop2d_f32", 2, "fwd"),
    "K0742": ("v2d_fprop2d_f32", 2, "bcast"), "K0743": ("v2d_fprop2d_f32", 2, "resid"),
    "K0269": ("v2d_fprop3d_f16f32", 3, "fwd"),
    "K0271": ("v2d_fprop3d_f32", 3, "fwd"), "K0275": ("v2d_fprop3d_f32", 3, "fwd"), "K0274": ("v2d_fprop3d_f32", 3, "resid"),
    "K0915": ("v2d_deconv2d_f32", 2, "fwd"), "K0912": ("v2d_deconv2d_f32", 2, "bcast"), "K0909": ("v2d_deconv2d_f32", 2, "resid"),
    "K0874": ("v2d_group2d_f16", 2, "group"), "K0875": ("v2d_group2d_f16", 2, "group"), "K0877": ("v2d_group2d_f16", 2, "group"),
    "K0878": ("v2d_group2d_f16", 2, "group"), "K0879": ("v2d_group2d_f16", 2, "group"), "K0880": ("v2d_group2d_f16", 2, "group"),
    "K0881": ("v2d_group2d_f16", 2, "group"), "K0882": ("v2d_group2d_f16", 2, "group"),
}

HEAD_B3 = r"""// GENERATED by inputs/expert_wrappers/v2/gen_conv_wrappers.py from CUTLASS %(commit)s unit tests: do not edit.
// Family %(family)s (batch B3). Each namespace holds one corpus unit's kernel type, copied verbatim from its TEST block (or the
// test's function template, its template arguments bound by alias templates), file:lines below.
#include "cutlass/cutlass.h"
#include "cutlass/conv/kernel/default_conv2d_fprop.h"
#include "cutlass/conv/kernel/default_conv3d_fprop.h"
#include "cutlass/conv/kernel/default_deconv2d.h"
#include "cutlass/conv/kernel/default_conv2d_group_fprop.h"
#include "cutlass/conv/kernel/default_conv2d_fprop_with_broadcast.h"
#include "cutlass/conv/kernel/default_conv3d_fprop_with_broadcast.h"
#include "cutlass/conv/kernel/default_deconv2d_with_broadcast.h"
#include "cutlass/conv/device/implicit_gemm_convolution.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/epilogue/thread/linear_combination_bias_elementwise.h"
#include "cutlass/epilogue/thread/linear_combination_residual_block.h"
#include "cutlass/epilogue/thread/activation.h"
#include "cutlass/functional.h"
#include <cuda_runtime.h>

static void* g_ws = nullptr;
static size_t g_ws_bytes = 0;

static int v2conv_ws(size_t ws) {
  if (ws > g_ws_bytes) {
    if (g_ws) cudaFree(g_ws);
    if (cudaMalloc(&g_ws, ws) != cudaSuccess) { g_ws = nullptr; g_ws_bytes = 0; return 2; }
    g_ws_bytes = ws;
  }
  return 0;
}

// The unit testbed's call (conv2d_testbed.h): packed tensors, alpha 1, beta 0, serial split-K 1; c is the output (not read at beta 0).
template <typename Op, typename PS>
static int v2conv_run(PS const& ps, void const* a, void const* b, void* c) {
  using EA = typename Op::ElementA; using EB = typename Op::ElementB; using EC = typename Op::ElementC;
  using LA = typename Op::LayoutA; using LB = typename Op::LayoutB; using LC = typename Op::LayoutC;
  using ECompute = typename Op::EpilogueOutputOp::ElementCompute;
  auto ea = cutlass::conv::implicit_gemm_tensor_a_extent(Op::kConvolutionalOperator, ps);
  auto eb = cutlass::conv::implicit_gemm_tensor_b_extent(Op::kConvolutionalOperator, ps);
  auto ec = cutlass::conv::implicit_gemm_tensor_c_extent(Op::kConvolutionalOperator, ps);
  typename Op::Arguments args{ps,
      {static_cast<EA*>(const_cast<void*>(a)), LA::packed(ea)}, {static_cast<EB*>(const_cast<void*>(b)), LB::packed(eb)},
      {static_cast<EC*>(c), LC::packed(ec)}, {static_cast<EC*>(c), LC::packed(ec)}, {ECompute(1), ECompute(0)}};
  Op op;
  if (op.can_implement(args) != cutlass::Status::kSuccess) return 1;
  if (v2conv_ws(op.get_workspace_size(args))) return 2;
  if (op.initialize(args, g_ws) != cutlass::Status::kSuccess) return 3;
  return op() == cutlass::Status::kSuccess ? 0 : 4;
}

// The broadcast testbed's call (conv2d_with_broadcast_testbed.h): source C, output Z, the broadcast vector (bias), no T stored.
template <typename Op, typename PS>
static int v2conv_run_bcast(PS const& ps, void const* a, void const* b, void const* csrc, void* z, void const* bias, float alpha,
                            float beta) {
  using EA = typename Op::ElementA; using EB = typename Op::ElementB; using EC = typename Op::ElementC;
  using LA = typename Op::LayoutA; using LB = typename Op::LayoutB; using LC = typename Op::LayoutC;
  using ECompute = typename Op::EpilogueOutputOp::ElementCompute;
  auto ea = cutlass::conv::implicit_gemm_tensor_a_extent(Op::kConvolutionalOperator, ps);
  auto eb = cutlass::conv::implicit_gemm_tensor_b_extent(Op::kConvolutionalOperator, ps);
  auto ec = cutlass::conv::implicit_gemm_tensor_c_extent(Op::kConvolutionalOperator, ps);
  typename Op::Arguments args(ps,
      {static_cast<EA*>(const_cast<void*>(a)), LA::packed(ea)}, {static_cast<EB*>(const_cast<void*>(b)), LB::packed(eb)},
      {static_cast<EC*>(const_cast<void*>(csrc)), LC::packed(ec)}, {static_cast<EC*>(z), LC::packed(ec)},
      {ECompute(alpha), ECompute(beta)}, cutlass::conv::SplitKMode::kSerial, const_cast<void*>(bias), nullptr, 0, ec.c());
  Op op;
  if (op.can_implement(args) != cutlass::Status::kSuccess) return 1;
  if (v2conv_ws(op.get_workspace_size(args))) return 2;
  if (op.initialize(args, g_ws) != cutlass::Status::kSuccess) return 3;
  return op() == cutlass::Status::kSuccess ? 0 : 4;
}

static cutlass::conv::Conv2dProblemSize v2conv_ps2(int const* d, int groups = 1) {  // N, H, W, C, K, R, S, stride, pad
  int N = d[0], H = d[1], W = d[2], C = d[3], K = d[4], R = d[5], S = d[6], st = d[7], pd = d[8];
  return cutlass::conv::Conv2dProblemSize(N, H, W, C, K, R, S, (H + 2 * pd - R) / st + 1, (W + 2 * pd - S) / st + 1, pd, pd, st, st,
                                          1, 1, cutlass::conv::Mode::kCrossCorrelation, 1, groups);
}

static cutlass::conv::Conv3dProblemSize v2conv_ps3(int const* d) {  // N, D, H, W, C, K, T, R, S, stride, pad
  int N = d[0], D = d[1], H = d[2], W = d[3], C = d[4], K = d[5], T = d[6], R = d[7], S = d[8], st = d[9], pd = d[10];
  return cutlass::conv::Conv3dProblemSize(N, D, H, W, C, K, T, R, S, (D + 2 * pd - T) / st + 1, (H + 2 * pd - R) / st + 1,
                                          (W + 2 * pd - S) / st + 1, pd, pd, pd, st, st, st, 1, 1, 1,
                                          cutlass::conv::Mode::kCrossCorrelation, 1, 1);
}
"""

B3_ENTRY = {   # kind -> the extern "C" entry body; d[EPI] is the shape's epi field (the epilogue the workload asks for)
    "fwd": 'extern "C" int v2fwd_%(uid)s(int const* d, void const* x, void const* w, void* y, void const* bias, void const* res) {\n'
           '  if (d[%(epi)d] != 0) return 1;  // the unit has no such epilogue\n'
           '  return v2conv_run<u_%(uid)s::%(alias)s>(v2conv_ps%(dims)d(d), x, w, y);\n}\n',
    "bcast": 'extern "C" int v2fwd_%(uid)s(int const* d, void const* x, void const* w, void* y, void const* bias, void const* res) {\n'
             '  if (d[%(epi)d] != 1) return 1;  // relu(acc + bias) only\n'
             '  return v2conv_run_bcast<u_%(uid)s::%(alias)s>(v2conv_ps%(dims)d(d), x, w, y, y, bias, 1.f, 0.f);\n}\n',
    "resid": 'extern "C" int v2fwd_%(uid)s(int const* d, void const* x, void const* w, void* y, void const* bias, void const* res) {\n'
             '  if (d[%(epi)d] != 2) return 1;  // relu(acc + bias + residual) only\n'
             '  return v2conv_run_bcast<u_%(uid)s::%(alias)s>(v2conv_ps%(dims)d(d), x, w, res, y, bias, 1.f, 1.f);\n}\n',
    "group": 'extern "C" int v2conv_%(uid)s(int const* d, void const* x, void const* w, void* y) {  // N, H, W, C, K, R, S, stride, pad, groups\n'
             '  return v2conv_run<u_%(uid)s::%(alias)s>(v2conv_ps2(d, d[9]), x, w, y);\n}\n',
}


def block_tmpl(text, name, variant):
    """A TEST block that calls a test function template (the *_with_broadcast residual-block tests): the template's type
    definitions up to the device operator alias, preceded by alias templates that bind its template template parameters to the
    TEST's arguments."""
    m = re.search(r"TEST\(\s*" + re.escape(name) + r"\s*,\s*" + re.escape(variant) + r"\s*\)\s*\{", text)
    if not m:
        raise SystemExit(f"no TEST({name}, {variant})")
    call = re.search(r"(\w+)<([^;]*)>\(\);", text[m.end():m.end() + 600])
    if not call:
        raise SystemExit(f"{name}: neither a device operator alias nor a test template call")
    fn, args = call.group(1), [a.strip() for a in call.group(2).split(",")]
    hd = re.search(r"template\s*<(.*?)>\s*static void " + re.escape(fn) + r"\(\)\s*\{", text, re.S)
    if not hd:
        raise SystemExit(f"no template {fn}")
    params = re.findall(r"template\s*<\s*typename\s+T\s*>\s*class\s+(\w+)", hd.group(1))
    if len(params) != 3 or len(args) != 3:
        raise SystemExit(f"{fn}: expected three template template parameters, got {params} / {args}")
    i, depth = hd.end(), 1
    while depth:
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        i += 1
    body = text[hd.end():i - 1]
    d = re.search(r"using\s+(\w+)\s*=\s*cutlass::conv::device::ImplicitGemmConvolution\s*<[^;]*;", body)
    if not d:
        raise SystemExit(f"{fn}: no ImplicitGemmConvolution alias")
    line0 = text[:hd.end()].count("\n") + 1
    binds = "".join(f"template <typename T> using {p} = {a}<T>;  // TEST({name}, {variant}) argument\n" for p, a in zip(params, args))
    return binds + body[:d.end()], d.group(1), line0, line0 + body[:d.end()].count("\n")


def block(text, name, variant):
    m = re.search(r"TEST\(\s*" + re.escape(name) + r"\s*,\s*" + re.escape(variant) + r"\s*\)\s*\{", text)
    if not m:
        raise SystemExit(f"no TEST({name}, {variant})")
    i, depth = m.end(), 1
    while depth:
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        i += 1
    body = text[m.end():i - 1]
    line0 = text[:m.end()].count("\n") + 1
    # the type definitions: everything up to and including the device operator alias
    d = re.search(r"using\s+(\w+)\s*=\s*cutlass::conv::device::ImplicitGemmConvolution\s*<[^;]*;", body)
    if not d:
        raise SystemExit(f"{name}: no ImplicitGemmConvolution alias")
    defs = body[:d.end()]
    return defs, d.group(1), line0, line0 + defs.count("\n")


def main(cu_tree, out_dir):
    import os
    import subprocess
    commit = subprocess.run(["git", "-C", cu_tree, "log", "-1", "--format=%h"], capture_output=True, text=True).stdout.strip() or "?"
    index = {}
    for fam, (dims, units) in UNITS.items():
        parts = [HEAD % {"commit": commit, "family": fam}]
        for uid, f, name, variant in units:
            path = os.path.join(cu_tree, "test", "unit", "conv", "device", f)
            defs, alias, l0, l1 = block(open(path).read(), name, variant)
            parts.append(f"\n// {uid}: test/unit/conv/device/{f}:{l0}-{l1}, TEST({name}, {variant})\nnamespace u_{uid} {{\n"
                         f"{defs}\n}}  // namespace u_{uid}\n"
                         f'extern "C" int v2conv_{uid}(int const* d, void const* a, void const* b, void* c) {{\n'
                         f"  return v2conv_run<u_{uid}::{alias}>(v2conv_ps{dims}(d), a, b, c);\n}}\n")
            index[uid] = {"family": fam, "dims": dims, "source": f"test/unit/conv/device/{f}:{l0}-{l1}", "test": f"{name}.{variant}",
                          "alias": alias, "entry": f"v2conv_{uid}", "lib": f"cutlass_v2/libcutlass_conv_{fam}.so"}
        with open(os.path.join(out_dir, f"cutlass_conv_{fam}.cu"), "w") as fh:
            fh.write("".join(parts))
    names = {u["id"]: (u["file"], u["name"]) for b in json.load(open(BATCHES))["batches"] if b["batch"] == "B3" for u in b["units"]}
    fams = {}
    for uid, (fam, dims, kind) in B3_UNITS.items():
        fams.setdefault(fam, []).append((uid, dims, kind))
    for fam, units in fams.items():
        parts = [HEAD_B3 % {"commit": commit, "family": fam}]
        for uid, dims, kind in units:
            f, full = names[uid]
            name, variant = full.split(".", 1)
            text = open(os.path.join(cu_tree, f)).read()
            defs, alias, l0, l1 = block_tmpl(text, name, variant) if kind == "resid" else block(text, name, variant)
            epi = 9 if dims == 2 else 11
            parts.append(f"\n// {uid}: {f}:{l0}-{l1}, TEST({name}, {variant})\nnamespace u_{uid} {{\n{defs}\n}}  // namespace u_{uid}\n"
                         + B3_ENTRY[kind] % {"uid": uid, "alias": alias, "dims": dims, "epi": epi})
            index[uid] = {"family": fam, "dims": dims, "kind": kind, "source": f"{f}:{l0}-{l1}", "test": f"{name}.{variant}",
                          "alias": alias, "entry": ("v2conv_" if kind == "group" else "v2fwd_") + uid,
                          "lib": f"cutlass_v2/libcutlass_conv_{fam}.so"}
        with open(os.path.join(out_dir, f"cutlass_conv_{fam}.cu"), "w") as fh:
            fh.write("".join(parts))
    with open(os.path.join(out_dir, "cutlass_conv_units.json"), "w") as fh:
        json.dump({"written_by": "inputs/expert_wrappers/v2/gen_conv_wrappers.py", "cutlass_commit": commit, "units": index}, fh, indent=1)
        fh.write("\n")
    print(json.dumps({u: (v["family"], v["source"]) for u, v in index.items()}, indent=0))


if __name__ == "__main__":
    main(*sys.argv[1:3])
