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

#ifndef XLA_BACKENDS_GPU_TRANSFORMS_INTEGER_DOT_CONVERT_FOLDING_H_
#define XLA_BACKENDS_GPU_TRANSFORMS_INTEGER_DOT_CONVERT_FOLDING_H_

#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/transforms/simplifiers/convert_operand_folder.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {

// Folds the value-preserving converts that widen s8 values into the operands of
// an s32 dot: dot(convert(s8 -> s32), convert(s8 -> s32)) -> s32 becomes
// dot(s8, s8) -> s32, looking through the formatting ops ConvertOperandFolding
// looks through (reshape, transpose, slice, broadcast, gather, ...). Every
// product of two s8 values and every s32 sum of them is the same integer either
// way, so the result is unchanged. The folded dot is an int8 GEMM, which cuBLAS
// and the Triton GEMM emitter run on int8 tensor cores; the unfolded s32 x s32
// -> s32 dot has no GEMM backend and is rewritten into broadcast, multiply and
// reduce by DotStrengthReduction.
//
// Only that case is folded: a dot (not a convolution) of exactly two operands,
// both s8 after folding, with an s32 result, no dot algorithm, static shapes,
// a contracting size of at most 2^17 - 1 and at least 2^24 multiply-adds.
// Below that contracting size no sum of s8 products can leave the s32 range, so
// the int8 GEMM's saturating accumulators and the s32 dot's wrapping ones agree
// on every input. Below that number of multiply-adds (the result's elements,
// batch included, times the contracting size) the GEMM's mostly fixed cost
// exceeds that of the single reduction kernel DotStrengthReduction makes of the
// unfolded dot. Other integer and floating-point types, a single widened
// operand, wider results, longer contractions and smaller products keep their
// converts. Where no GEMM backend takes a folded dot (for example a
// matrix-vector product), OperandUpcaster widens its operands again, which is
// the original dot.
class IntegerDotConvertFolding : public ConvertOperandFolding {
 public:
  absl::string_view name() const override {
    return "integer-dot-convert-folding";
  }

 protected:
  bool CanFold(const HloInstruction& instruction, PrimitiveType lhs,
               PrimitiveType rhs) const override;
};

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_TRANSFORMS_INTEGER_DOT_CONVERT_FOLDING_H_
