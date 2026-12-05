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

#include <cstdint>

#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

// Every product of two s8 values lies in [-2^14 + 2^7, 2^14], so a sum of at
// most this many products, and every partial sum of it, stays in the s32 range.
// Accumulators that wrap (the s32 dot) and accumulators that saturate (int8 MMA
// with .satfinite) then compute the same integer, in any order of summation.
constexpr int64_t kMaxContractingSize = (int64_t{1} << 17) - 1;

// The fewest multiply-adds (result elements, batch included, times the
// contracting size) for which the folded dot is worth a GEMM. A small int8 GEMM
// costs one or two kernels of mostly fixed latency (10 to 16 us on an A100 at
// its base clock, split over K or not), while the unfolded dot becomes a single
// reduction kernel (DotStrengthReduction) whose time grows with the
// multiply-adds: about 12 us at 5.3 million and 30 us at 17 million. At this
// bound the reduction is predicted at about 29 us, well above the GEMM.
constexpr int64_t kMinMultiplyAdds = int64_t{1} << 24;

}  // namespace

bool IntegerDotConvertFolding::CanFold(const HloInstruction& instruction,
                                       PrimitiveType lhs,
                                       PrimitiveType rhs) const {
  if (instruction.opcode() != HloOpcode::kDot ||
      instruction.operand_count() != 2) {
    return false;
  }
  if (lhs != S8 || rhs != S8 || instruction.shape().element_type() != S32 ||
      instruction.precision_config().algorithm() !=
          PrecisionConfig::ALG_UNSET) {
    return false;
  }
  const Shape& lhs_shape = instruction.operand(0)->shape();
  if (!lhs_shape.is_static() || !instruction.shape().is_static()) {
    return false;
  }
  int64_t contracting_size = 1;
  for (int64_t dim :
       instruction.dot_dimension_numbers().lhs_contracting_dimensions()) {
    contracting_size *= lhs_shape.dimensions(dim);
  }
  if (contracting_size > kMaxContractingSize) {
    return false;
  }
  return ShapeUtil::ElementsIn(instruction.shape()) * contracting_size >=
         kMinMultiplyAdds;
}

}  // namespace xla::gpu
