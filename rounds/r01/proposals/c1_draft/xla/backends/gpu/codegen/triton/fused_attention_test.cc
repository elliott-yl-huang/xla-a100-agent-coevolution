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

#include "xla/backends/gpu/codegen/triton/fused_attention.h"

#include <cstdint>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Parser/Parser.h"
#include "xla/backends/gpu/codegen/triton/xtile_compiler.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/service/gpu/gpu_device_info_for_tests.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

using ::testing::HasSubstr;

// An attention in the form the frontend's export reaches the GPU pipeline
// after layout assignment (rounds/r01/inspect/xla_passes of the v2 run):
// q scaled in f16, grouped-query K/V (2 KV heads, 8 query heads), f16 scores,
// a causal iota mask, f32 softmax, f16 probabilities.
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

class FusedAttentionTest : public HloHardwareIndependentTestBase {
 protected:
  HloInstruction* SecondDot(HloModule* module) {
    return module->entry_computation()->root_instruction()->mutable_operand(0);
  }
};

TEST_F(FusedAttentionTest, MatchesCausalGroupedQueryAttention) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kAttention));
  ASSERT_OK_AND_ASSIGN(FusedAttentionMatch match,
                       MatchFusedAttention(SecondDot(module.get())));
  const FusedAttentionSpec& spec = match.spec;
  EXPECT_EQ(spec.type, F16);
  EXPECT_EQ(spec.score_type, F16);
  EXPECT_EQ(spec.batch_heads, 64);
  EXPECT_EQ(spec.group, 4);
  EXPECT_EQ(spec.q_len, 1024);
  EXPECT_EQ(spec.kv_len, 1024);
  EXPECT_EQ(spec.head_dim, 64);
  ASSERT_EQ(spec.q_ops.size(), 1);
  EXPECT_EQ(spec.q_ops[0].kind, FusedAttentionElementwiseOp::Kind::kMultiply);
  EXPECT_EQ(spec.q_ops[0].constant_bits, 0x3000);  // 0.125 in f16
  ASSERT_EQ(spec.score_ops.size(), 1);
  EXPECT_EQ(spec.score_ops[0].kind, FusedAttentionElementwiseOp::Kind::kConvert);
  EXPECT_EQ(spec.score_ops[0].type, F32);
  ASSERT_TRUE(spec.mask.has_value());
  EXPECT_EQ(spec.mask->shift, 0);
  EXPECT_TRUE(spec.mask->masked_value_is_neg_inf);
  EXPECT_EQ(match.q->name(), "q");
  EXPECT_EQ(match.k->name(), "k");
  EXPECT_EQ(match.v->name(), "v");
}

TEST_F(FusedAttentionTest, RejectsProbabilitiesWithAnotherUser) {
  std::string text = absl::StrReplaceAll(
      kAttention,
      {{"ROOT o.r = f16[2,32,1024,64]{3,2,1,0} bitcast(o)",
        "o.r = f16[2,32,1024,64]{3,2,1,0} bitcast(o)\n  ROOT t = "
        "(f16[2,32,1024,64]{3,2,1,0}, f32[2,32,1024,1024]{3,2,1,0}) "
        "tuple(o.r, p)"}});
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(text));
  HloInstruction* dot = module->entry_computation()
                            ->root_instruction()
                            ->mutable_operand(0)
                            ->mutable_operand(0);
  ASSERT_EQ(dot->opcode(), HloOpcode::kDot);
  EXPECT_THAT(MatchFusedAttention(dot).status().message(),
              HasSubstr("has a user outside"));
}

TEST_F(FusedAttentionTest, RejectsAMaskThatIsATensor) {
  std::string text = absl::StrReplaceAll(
      kAttention,
      {{"masked = pred[1024,1024]{1,0} not(le)",
        "masked = pred[1024,1024]{1,0} parameter(3)"}});
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(text));
  EXPECT_FALSE(MatchFusedAttention(SecondDot(module.get())).ok());
}

TEST_F(FusedAttentionTest, ChoosesATilingOnlyForSupportedDevicesAndShapes) {
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kAttention));
  ASSERT_OK_AND_ASSIGN(FusedAttentionMatch match,
                       MatchFusedAttention(SecondDot(module.get())));
  ASSERT_OK_AND_ASSIGN(
      FusedAttentionTiling tiling,
      ChooseFusedAttentionTiling(match.spec,
                                 TestGpuDeviceInfo::A100SXMDeviceInfo()));
  EXPECT_EQ(tiling.head_dim_padded, 64);
  EXPECT_EQ(tiling.block_q, 128);
  EXPECT_LE(FusedAttentionSharedMemoryBytes(match.spec, tiling),
            TestGpuDeviceInfo::A100SXMDeviceInfo()
                .shared_memory_per_block_optin());
  EXPECT_FALSE(ChooseFusedAttentionTiling(
                   match.spec, TestGpuDeviceInfo::AMDMI300DeviceInfo())
                   .ok());
  FusedAttentionSpec decode = match.spec;
  decode.q_len = 1;
  EXPECT_FALSE(ChooseFusedAttentionTiling(
                   decode, TestGpuDeviceInfo::A100SXMDeviceInfo())
                   .ok());
  FusedAttentionSpec wide = match.spec;  // head size above 128
  wide.head_dim = 192;
  EXPECT_FALSE(ChooseFusedAttentionTiling(
                   wide, TestGpuDeviceInfo::A100SXMDeviceInfo())
                   .ok());
}

// Every variant of the generated kernel parses as Triton IR.
TEST_F(FusedAttentionTest, GeneratedIrParses) {
  using Kind = FusedAttentionElementwiseOp::Kind;
  std::vector<FusedAttentionSpec> specs;
  FusedAttentionSpec base;
  base.type = F16;
  base.score_type = F16;
  base.batch_heads = 64;
  base.group = 4;
  base.q_len = 1000;  // not a multiple of the query tile
  base.kv_len = 1000;
  base.head_dim = 64;
  base.q_ops = {{Kind::kMultiply, F16, 0x3000}};
  base.score_ops = {{Kind::kConvert, F32}};
  base.mask = FusedAttentionMask{0, F32, 0xFF800000, true};
  specs.push_back(base);
  FusedAttentionSpec softcap = base;  // bf16, head size 96, softcap 50
  softcap.type = BF16;
  softcap.score_type = BF16;
  softcap.head_dim = 96;
  softcap.q_ops = {{Kind::kMultiply, BF16, 0x3DD1}};
  softcap.score_ops = {{Kind::kMultiply, BF16, 0x3CA4},
                       {Kind::kTanh, BF16},
                       {Kind::kMultiply, BF16, 0x4248},
                       {Kind::kConvert, F32}};
  specs.push_back(softcap);
  FusedAttentionSpec f32_scores = base;  // f32 scores, finite mask, shift
  f32_scores.score_type = F32;
  f32_scores.head_dim = 128;
  f32_scores.q_ops.clear();
  f32_scores.score_ops = {{Kind::kDivide, F32, 0x41000000}};
  f32_scores.mask = FusedAttentionMask{-3, F32, 0xC61C4000, false};
  specs.push_back(f32_scores);
  FusedAttentionSpec unmasked = base;
  unmasked.mask.reset();
  unmasked.head_dim = 128;
  unmasked.group = 1;
  specs.push_back(unmasked);
  FusedAttentionSpec f32_tanh = base;  // a tanh in f32 (libdevice)
  f32_tanh.head_dim = 32;
  f32_tanh.score_ops = {{Kind::kConvert, F32},
                        {Kind::kDivide, F32, 0x42480000},
                        {Kind::kTanh, F32},
                        {Kind::kMultiply, F32, 0x42480000}};
  specs.push_back(f32_tanh);

  mlir::MLIRContext context;
  LoadMlirDialectsForTriton(context);
  for (const FusedAttentionSpec& spec : specs) {
    SCOPED_TRACE(spec.ToString());
    ASSERT_OK_AND_ASSIGN(
        FusedAttentionTiling tiling,
        ChooseFusedAttentionTiling(spec,
                                   TestGpuDeviceInfo::A100SXMDeviceInfo()));
    std::string ir = FusedAttentionTritonIr(spec, tiling, "attention_impl");
    mlir::OwningOpRef<mlir::ModuleOp> parsed =
        mlir::parseSourceString<mlir::ModuleOp>(ir, &context);
    EXPECT_TRUE(parsed) << ir;
    EXPECT_THAT(ir, HasSubstr("tt.func public @attention_impl("));
  }
}

}  // namespace
}  // namespace xla::gpu
