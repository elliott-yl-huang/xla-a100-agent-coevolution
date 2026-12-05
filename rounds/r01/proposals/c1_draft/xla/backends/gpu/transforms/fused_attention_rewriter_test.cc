/* Copyright 2026 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "xla/backends/gpu/transforms/fused_attention_rewriter.h"

#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status_matchers.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/codegen/triton/fused_attention.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/filecheck.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/transforms/simplifiers/float_normalization.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/gpu_device_info_for_tests.h"
#include "xla/service/gpu/gpu_float_support.h"
#include "xla/service/gpu/ir_emission_utils.h"
#include "xla/stream_executor/cuda/cuda_compute_capability.h"
#include "xla/stream_executor/device_description.h"

namespace xla::gpu {
namespace {

using ::absl_testing::IsOkAndHolds;

// See fused_attention_test.cc: the frontend's attention after layout
// assignment, grouped-query, causal.
constexpr absl::string_view kAttention = R"(
HloModule m
max_c {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT r = f32[] maximum(a, b)
}
add_c {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT r = f32[] add(a, b)
}
ENTRY e {
  iota.col = s64[1024,1024]{1,0} iota(), iota_dimension=1
  iota.row = s64[1024,1024]{1,0} iota(), iota_dimension=0
  le = pred[1024,1024]{1,0} compare(iota.col, iota.row), direction=LE
  masked = pred[1024,1024]{1,0} not(le)
  masked.b = pred[64,1024,1024]{2,1,0} broadcast(masked), dimensions={1,2}
  ninf = f32[] constant(-inf)
  ninf.b = f32[64,1024,1024]{2,1,0} broadcast(ninf), dimensions={}
  q = f16[2,32,1024,64]{3,2,1,0} parameter(0)
  scale = f16[] constant(0.125)
  scale.b = f16[2,32,1024,64]{3,2,1,0} broadcast(scale), dimensions={}
  qs = f16[2,32,1024,64]{3,2,1,0} multiply(q, scale.b)
  qs.r = f16[64,1024,64]{2,1,0} bitcast(qs)
  k = f16[2,8,1024,64]{3,2,1,0} parameter(1)
  k.b = f16[2,8,4,1024,64]{4,3,2,1,0} broadcast(k), dimensions={0,1,3,4}
  k.r = f16[64,1024,64]{2,1,0} bitcast(k.b)
  s = f16[64,1024,1024]{2,1,0} dot(qs.r, k.r), lhs_batch_dims={0}, lhs_contracting_dims={2}, rhs_batch_dims={0}, rhs_contracting_dims={2}
  s.f = f32[64,1024,1024]{2,1,0} convert(s)
  s.m = f32[64,1024,1024]{2,1,0} select(masked.b, ninf.b, s.f)
  s.m4 = f32[2,32,1024,1024]{3,2,1,0} bitcast(s.m)
  mx = f32[64,1024]{1,0} reduce(s.m, ninf), dimensions={2}, to_apply=max_c
  mx.r = f32[2,32,1024]{2,1,0} bitcast(mx)
  mx.b = f32[2,32,1024,1024]{3,2,1,0} broadcast(mx.r), dimensions={0,1,2}
  d = f32[2,32,1024,1024]{3,2,1,0} subtract(s.m4, mx.b)
  ex = f32[2,32,1024,1024]{3,2,1,0} exponential(d)
  zero = f32[] constant(0)
  sm = f32[2,32,1024]{2,1,0} reduce(ex, zero), dimensions={3}, to_apply=add_c
  sm.b = f32[2,32,1024,1024]{3,2,1,0} broadcast(sm), dimensions={0,1,2}
  p = f32[2,32,1024,1024]{3,2,1,0} divide(ex, sm.b)
  p.h = f16[2,32,1024,1024]{3,2,1,0} convert(p)
  p.r = f16[64,1024,1024]{2,1,0} bitcast(p.h)
  v = f16[2,8,1024,64]{3,2,1,0} parameter(2)
  v.b = f16[2,8,4,1024,64]{4,3,2,1,0} broadcast(v), dimensions={0,1,3,4}
  v.r = f16[64,1024,64]{2,1,0} bitcast(v.b)
  o = f16[64,1024,64]{2,1,0} dot(p.r, v.r), lhs_batch_dims={0}, lhs_contracting_dims={2}, rhs_batch_dims={0}, rhs_contracting_dims={1}
  ROOT o.r = f16[2,32,1024,64]{3,2,1,0} bitcast(o)
})";

class FusedAttentionRewriterTest : public HloHardwareIndependentTestBase {};

TEST_F(FusedAttentionRewriterTest, FusesTheAttentionIntoOneFusion) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kAttention));
  FusedAttentionRewriter pass(TestGpuDeviceInfo::A100SXMDeviceInfo());
  ASSERT_THAT(pass.Run(module.get()), IsOkAndHolds(true));
  EXPECT_THAT(RunFileCheck(module->ToString(), R"(
CHECK: fused_attention_computation
CHECK: exponential(
CHECK: ENTRY
CHECK: fusion(%q, %k, %v), kind=kCustom
CHECK-SAME: __triton_fused_attention
)"),
              IsOkAndHolds(true));
  // The root's operand is the fusion; the emitter recovers the same attention
  // from its fused computation.
  const HloInstruction* fusion =
      module->entry_computation()->root_instruction()->operand(0);
  ASSERT_EQ(fusion->opcode(), HloOpcode::kFusion);
  ASSERT_OK_AND_ASSIGN(
      FusedAttentionMatch match,
      MatchFusedAttention(
          Cast<HloFusionInstruction>(fusion)->fused_expression_root()));
  EXPECT_EQ(match.spec.group, 4);
  EXPECT_EQ(match.spec.batch_heads, 64);
  EXPECT_TRUE(match.spec.mask.has_value());
  EXPECT_EQ(match.q->opcode(), HloOpcode::kParameter);
  ASSERT_OK_AND_ASSIGN(GpuBackendConfig config,
                       fusion->backend_config<GpuBackendConfig>());
  EXPECT_EQ(config.fusion_backend_config().kind(),
            kTritonFusedAttentionFusionKind);
  const auto& block = config.fusion_backend_config().block_level_fusion_config();
  ASSERT_EQ(block.output_tiles_size(), 1);
  EXPECT_THAT(block.output_tiles(0).sizes(),
              ::testing::ElementsAre(1, 128, 64));
  EXPECT_EQ(block.num_warps(), 4);
  EXPECT_EQ(block.num_stages(), 3);
}

TEST_F(FusedAttentionRewriterTest, LeavesTheModuleOnANonCudaDevice) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kAttention));
  FusedAttentionRewriter pass(TestGpuDeviceInfo::AMDMI300DeviceInfo());
  EXPECT_THAT(pass.Run(module.get()), IsOkAndHolds(false));
}

TEST_F(FusedAttentionRewriterTest, LeavesDecodeAttention) {
  // One query row per (batch, head): too few rows for the fused kernel.
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(R"(
HloModule m
max_c {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT r = f32[] maximum(a, b)
}
add_c {
  a = f32[] parameter(0)
  b = f32[] parameter(1)
  ROOT r = f32[] add(a, b)
}
ENTRY e {
  q = f16[2,32,1,64]{3,2,1,0} parameter(0)
  scale = f16[] constant(0.125)
  scale.b = f16[2,32,1,64]{3,2,1,0} broadcast(scale), dimensions={}
  qs = f16[2,32,1,64]{3,2,1,0} multiply(q, scale.b)
  qs.r = f16[64,1,64]{2,1,0} bitcast(qs)
  k = f16[2,8,1024,64]{3,2,1,0} parameter(1)
  k.b = f16[2,8,4,1024,64]{4,3,2,1,0} broadcast(k), dimensions={0,1,3,4}
  k.r = f16[64,1024,64]{2,1,0} bitcast(k.b)
  s = f16[64,1,1024]{2,1,0} dot(qs.r, k.r), lhs_batch_dims={0}, lhs_contracting_dims={2}, rhs_batch_dims={0}, rhs_contracting_dims={2}
  s.f = f32[64,1,1024]{2,1,0} convert(s)
  ninf = f32[] constant(-inf)
  mx = f32[64,1]{1,0} reduce(s.f, ninf), dimensions={2}, to_apply=max_c
  mx.b = f32[64,1,1024]{2,1,0} broadcast(mx), dimensions={0,1}
  d = f32[64,1,1024]{2,1,0} subtract(s.f, mx.b)
  ex = f32[64,1,1024]{2,1,0} exponential(d)
  zero = f32[] constant(0)
  sm = f32[64,1]{1,0} reduce(ex, zero), dimensions={2}, to_apply=add_c
  sm.b = f32[64,1,1024]{2,1,0} broadcast(sm), dimensions={0,1}
  p = f32[64,1,1024]{2,1,0} divide(ex, sm.b)
  p.h = f16[64,1,1024]{2,1,0} convert(p)
  v = f16[2,8,1024,64]{3,2,1,0} parameter(2)
  v.b = f16[2,8,4,1024,64]{4,3,2,1,0} broadcast(v), dimensions={0,1,3,4}
  v.r = f16[64,1024,64]{2,1,0} bitcast(v.b)
  ROOT o = f16[64,1,64]{2,1,0} dot(p.h, v.r), lhs_batch_dims={0}, lhs_contracting_dims={2}, rhs_batch_dims={0}, rhs_contracting_dims={1}
})"));
  // The matcher accepts the attention; the tiling refuses a single query row.
  ASSERT_TRUE(MatchFusedAttention(
                  module->entry_computation()->root_instruction())
                  .ok());
  FusedAttentionRewriter pass(TestGpuDeviceInfo::A100SXMDeviceInfo());
  EXPECT_THAT(pass.Run(module.get()), IsOkAndHolds(false));
}

// bf16 elementwise ops are not native on compute capability 8.0, so float
// normalization would upcast them; it must leave the fused computation alone,
// or the emitter would no longer see the query's scale.
TEST_F(FusedAttentionRewriterTest, FloatNormalizationLeavesTheFusedComputation) {
  std::string text = absl::StrReplaceAll(kAttention, {{"f16[", "bf16["}});
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(text));
  FusedAttentionRewriter pass(TestGpuDeviceInfo::A100SXMDeviceInfo());
  ASSERT_THAT(pass.Run(module.get()), IsOkAndHolds(true));
  GpuFloatSupport bf16_support(
      stream_executor::GpuComputeCapability{
          stream_executor::CudaComputeCapability(8, 0)},
      BF16);
  FloatNormalization normalization(&bf16_support);
  ASSERT_THAT(normalization.Run(module.get()), ::absl_testing::IsOk());
  const HloInstruction* fusion =
      module->entry_computation()->root_instruction()->operand(0);
  ASSERT_EQ(fusion->opcode(), HloOpcode::kFusion);
  ASSERT_OK_AND_ASSIGN(
      FusedAttentionMatch match,
      MatchFusedAttention(
          Cast<HloFusionInstruction>(fusion)->fused_expression_root()));
  EXPECT_EQ(match.spec.type, BF16);
  EXPECT_EQ(match.spec.q_ops.size(), 1);
  EXPECT_EQ(match.q->opcode(), HloOpcode::kParameter);
}

TEST_F(FusedAttentionRewriterTest, LeavesASoftmaxWhoseResultIsAlsoAnOutput) {
  std::string text = absl::StrReplaceAll(
      kAttention,
      {{"ROOT o.r = f16[2,32,1024,64]{3,2,1,0} bitcast(o)",
        "o.r = f16[2,32,1024,64]{3,2,1,0} bitcast(o)\n  ROOT t = "
        "(f16[2,32,1024,64]{3,2,1,0}, f16[2,32,1024,1024]{3,2,1,0}) "
        "tuple(o.r, p.h)"}});
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(text));
  FusedAttentionRewriter pass(TestGpuDeviceInfo::A100SXMDeviceInfo());
  EXPECT_THAT(pass.Run(module.get()), IsOkAndHolds(false));
}

}  // namespace
}  // namespace xla::gpu
