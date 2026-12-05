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

#include "xla/backends/gpu/transforms/integer_dot_convert_folding.h"

#include <memory>
#include <string>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/utils/hlo_matchers.h"
#include "xla/xla_data.pb.h"
#include "tsl/platform/statusor.h"

namespace xla::gpu {
namespace {

namespace op = ::xla::testing::opcode_matchers;

using IntegerDotConvertFoldingTest = HloHardwareIndependentTestBase;

// Every folded dot below has at least 2^24 multiply-adds (result elements,
// batch included, times the contracting size), the pass's lower size bound.
TEST_F(IntegerDotConvertFoldingTest, FoldsWidenedS8OperandsOfAnS32Dot) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule m

    ENTRY main {
      p0 = s8[256,512]{1,0} parameter(0)
      p1 = s8[512,256]{1,0} parameter(1)
      c0 = s32[256,512]{1,0} convert(p0)
      c1 = s32[512,256]{1,0} convert(p1)
      ROOT dot = s32[256,256]{1,0} dot(c0, c1), lhs_contracting_dims={1},
                                                rhs_contracting_dims={0}
    })hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       IntegerDotConvertFolding().Run(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              AllOf(op::Dot(op::Parameter(0), op::Parameter(1)),
                    op::Shape("s32[256,256]{1,0}")));
}

// The frontend's form of an int8 GEMM with B stored [N, K]: the transpose comes
// before the convert.
TEST_F(IntegerDotConvertFoldingTest, FoldsAConvertOfATranspose) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule m

    ENTRY main {
      p0 = s8[256,512]{1,0} parameter(0)
      p1 = s8[256,512]{1,0} parameter(1)
      t1 = s8[512,256]{1,0} transpose(p1), dimensions={1,0}
      c0 = s32[256,512]{1,0} convert(p0)
      c1 = s32[512,256]{1,0} convert(t1)
      ROOT dot = s32[256,256]{1,0} dot(c0, c1), lhs_contracting_dims={1},
                                                rhs_contracting_dims={0}
    })hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       IntegerDotConvertFolding().Run(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              AllOf(op::Dot(op::Parameter(0), op::Transpose(op::Parameter(1))),
                    op::Shape("s32[256,256]{1,0}")));
}

// The batch dimension counts toward the size bound: 4 x 128 x 128 x 256 = 2^24
// multiply-adds, a quarter of that per batch element.
TEST_F(IntegerDotConvertFoldingTest, FoldsATransposeOfAConvertAtS8) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule m

    ENTRY main {
      p0 = s8[4,128,256]{2,1,0} parameter(0)
      p1 = s8[4,128,256]{2,1,0} parameter(1)
      c0 = s32[4,128,256]{2,1,0} convert(p0)
      c1 = s32[4,128,256]{2,1,0} convert(p1)
      t1 = s32[4,256,128]{2,1,0} transpose(c1), dimensions={0,2,1}
      ROOT dot = s32[4,128,128]{2,1,0} dot(c0, t1), lhs_batch_dims={0},
          rhs_batch_dims={0}, lhs_contracting_dims={2}, rhs_contracting_dims={1}
    })hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       IntegerDotConvertFolding().Run(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(
      module->entry_computation()->root_instruction(),
      AllOf(op::Dot(op::Parameter(0), AllOf(op::Transpose(op::Parameter(1)),
                                            op::Shape("s8[4,256,128]{2,1,0}"))),
            op::Shape("s32[4,128,128]{2,1,0}")));
}

// The largest contracting size at which no s32 sum of s8 products can overflow.
TEST_F(IntegerDotConvertFoldingTest, FoldsAtTheLargestSafeContractingSize) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule m

    ENTRY main {
      p0 = s8[16,131071]{1,0} parameter(0)
      p1 = s8[131071,16]{1,0} parameter(1)
      c0 = s32[16,131071]{1,0} convert(p0)
      c1 = s32[131071,16]{1,0} convert(p1)
      ROOT dot = s32[16,16]{1,0} dot(c0, c1), lhs_contracting_dims={1},
                                              rhs_contracting_dims={0}
    })hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       IntegerDotConvertFolding().Run(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Dot(op::Parameter(0), op::Parameter(1)));
}

// Exactly 2^24 multiply-adds: the smallest product that folds.
TEST_F(IntegerDotConvertFoldingTest, FoldsAtTheMultiplyAddBound) {
  constexpr absl::string_view kHlo = R"hlo(
    HloModule m

    ENTRY main {
      p0 = s8[256,256]{1,0} parameter(0)
      p1 = s8[256,256]{1,0} parameter(1)
      c0 = s32[256,256]{1,0} convert(p0)
      c1 = s32[256,256]{1,0} convert(p1)
      ROOT dot = s32[256,256]{1,0} dot(c0, c1), lhs_contracting_dims={1},
                                                rhs_contracting_dims={0}
    })hlo";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       IntegerDotConvertFolding().Run(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              op::Dot(op::Parameter(0), op::Parameter(1)));
}

// Each of the following keeps its converts: the folded dot would not be an
// s8 x s8 -> s32 dot, its sums could overflow s32, or it has fewer than 2^24
// multiply-adds. Every case kept for another reason is at least that large.
struct KeptCase {
  absl::string_view name;
  absl::string_view hlo;
};

class IntegerDotConvertFoldingKeepsTest
    : public HloHardwareIndependentTestBase,
      public ::testing::WithParamInterface<KeptCase> {};

TEST_P(IntegerDotConvertFoldingKeepsTest, KeepsTheConverts) {
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<HloModule> module,
                       ParseAndReturnVerifiedModule(GetParam().hlo));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       IntegerDotConvertFolding().Run(module.get()));
  EXPECT_FALSE(changed);
  const HloInstruction* root = module->entry_computation()->root_instruction();
  EXPECT_EQ(root->operand(0)->opcode(), HloOpcode::kConvert);
}

INSTANTIATE_TEST_SUITE_P(
    Kept, IntegerDotConvertFoldingKeepsTest,
    ::testing::Values(
        KeptCase{"S16Operands", R"hlo(
          HloModule m
          ENTRY main {
            p0 = s16[256,256]{1,0} parameter(0)
            p1 = s16[256,256]{1,0} parameter(1)
            c0 = s32[256,256]{1,0} convert(p0)
            c1 = s32[256,256]{1,0} convert(p1)
            ROOT dot = s32[256,256]{1,0} dot(c0, c1), lhs_contracting_dims={1},
                                                      rhs_contracting_dims={0}
          })hlo"},
        KeptCase{"U8Operands", R"hlo(
          HloModule m
          ENTRY main {
            p0 = u8[256,256]{1,0} parameter(0)
            p1 = u8[256,256]{1,0} parameter(1)
            c0 = s32[256,256]{1,0} convert(p0)
            c1 = s32[256,256]{1,0} convert(p1)
            ROOT dot = s32[256,256]{1,0} dot(c0, c1), lhs_contracting_dims={1},
                                                      rhs_contracting_dims={0}
          })hlo"},
        KeptCase{"FloatingPointOperands", R"hlo(
          HloModule m
          ENTRY main {
            p0 = f16[256,256]{1,0} parameter(0)
            p1 = f16[256,256]{1,0} parameter(1)
            c0 = f32[256,256]{1,0} convert(p0)
            c1 = f32[256,256]{1,0} convert(p1)
            ROOT dot = f32[256,256]{1,0} dot(c0, c1), lhs_contracting_dims={1},
                                                      rhs_contracting_dims={0}
          })hlo"},
        KeptCase{"S8ToF32Operands", R"hlo(
          HloModule m
          ENTRY main {
            p0 = s8[256,256]{1,0} parameter(0)
            p1 = s8[256,256]{1,0} parameter(1)
            c0 = f32[256,256]{1,0} convert(p0)
            c1 = f32[256,256]{1,0} convert(p1)
            ROOT dot = f32[256,256]{1,0} dot(c0, c1), lhs_contracting_dims={1},
                                                      rhs_contracting_dims={0}
          })hlo"},
        KeptCase{"OneWidenedOperand", R"hlo(
          HloModule m
          ENTRY main {
            p0 = s8[256,256]{1,0} parameter(0)
            p1 = s32[256,256]{1,0} parameter(1)
            c0 = s32[256,256]{1,0} convert(p0)
            ROOT dot = s32[256,256]{1,0} dot(c0, p1), lhs_contracting_dims={1},
                                                      rhs_contracting_dims={0}
          })hlo"},
        KeptCase{"S64Result", R"hlo(
          HloModule m
          ENTRY main {
            p0 = s8[256,256]{1,0} parameter(0)
            p1 = s8[256,256]{1,0} parameter(1)
            c0 = s64[256,256]{1,0} convert(p0)
            c1 = s64[256,256]{1,0} convert(p1)
            ROOT dot = s64[256,256]{1,0} dot(c0, c1), lhs_contracting_dims={1},
                                                      rhs_contracting_dims={0}
          })hlo"},
        KeptCase{"ContractingSizeThatCanOverflow", R"hlo(
          HloModule m
          ENTRY main {
            p0 = s8[16,131072]{1,0} parameter(0)
            p1 = s8[131072,16]{1,0} parameter(1)
            c0 = s32[16,131072]{1,0} convert(p0)
            c1 = s32[131072,16]{1,0} convert(p1)
            ROOT dot = s32[16,16]{1,0} dot(c0, c1), lhs_contracting_dims={1},
                                                    rhs_contracting_dims={0}
          })hlo"},
        // 256 x 255 x 256 = 2^24 - 65536 multiply-adds.
        KeptCase{"BelowTheMultiplyAddBound", R"hlo(
          HloModule m
          ENTRY main {
            p0 = s8[256,256]{1,0} parameter(0)
            p1 = s8[256,255]{1,0} parameter(1)
            c0 = s32[256,256]{1,0} convert(p0)
            c1 = s32[256,255]{1,0} convert(p1)
            ROOT dot = s32[256,255]{1,0} dot(c0, c1), lhs_contracting_dims={1},
                                                      rhs_contracting_dims={0}
          })hlo"},
        // 3 x 128 x 128 x 256 = 3 * 2^22 multiply-adds, batch included.
        KeptCase{"BatchedBelowTheMultiplyAddBound", R"hlo(
          HloModule m
          ENTRY main {
            p0 = s8[3,128,256]{2,1,0} parameter(0)
            p1 = s8[3,256,128]{2,1,0} parameter(1)
            c0 = s32[3,128,256]{2,1,0} convert(p0)
            c1 = s32[3,256,128]{2,1,0} convert(p1)
            ROOT dot = s32[3,128,128]{2,1,0} dot(c0, c1), lhs_batch_dims={0},
                rhs_batch_dims={0}, lhs_contracting_dims={2},
                rhs_contracting_dims={1}
          })hlo"},
        KeptCase{"Convolution", R"hlo(
          HloModule m
          ENTRY main {
            p0 = s8[16,64,64,64]{3,2,1,0} parameter(0)
            p1 = s8[3,3,64,64]{3,2,1,0} parameter(1)
            c0 = s32[16,64,64,64]{3,2,1,0} convert(p0)
            c1 = s32[3,3,64,64]{3,2,1,0} convert(p1)
            ROOT conv = s32[16,64,64,64]{3,2,1,0} convolution(c0, c1),
                window={size=3x3 pad=1_1x1_1}, dim_labels=b01f_01io->b01f
          })hlo"}),
    [](const ::testing::TestParamInfo<KeptCase>& info) {
      return std::string(info.param.name);
    });

}  // namespace
}  // namespace xla::gpu
