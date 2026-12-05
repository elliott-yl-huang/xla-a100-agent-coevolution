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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "xla/comparison_util.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/primitive_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_description.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

using Op = FusedAttentionElementwiseOp;

absl::Status Reject(absl::string_view why) {
  return absl::InvalidArgumentError(absl::StrCat("not a fused attention: ", why));
}

bool IsBitcastLike(const HloInstruction* instr) {
  return instr->opcode() == HloOpcode::kBitcast ||
         (instr->opcode() == HloOpcode::kReshape &&
          ShapeUtil::ReshapeIsBitcast(instr->operand(0)->shape(),
                                      instr->shape()));
}

HloInstruction* SkipBitcasts(HloInstruction* instr) {
  while (IsBitcastLike(instr)) {
    instr = instr->mutable_operand(0);
  }
  return instr;
}

bool HasDefaultLayout(const Shape& shape) {
  return shape.IsArray() && !shape.is_dynamic() &&
         (!shape.has_layout() ||
          LayoutUtil::IsMonotonicWithDim0Major(shape.layout()));
}

int64_t Rank(const HloInstruction* instr) {
  return instr->shape().dimensions().size();
}

int64_t Dim(const HloInstruction* instr, int64_t i) {
  return instr->shape().dimensions(i);
}

// The scalar constant behind `instr` (a constant, or a broadcast of a scalar
// constant, through bitcasts), if any.
const HloInstruction* ScalarConstant(HloInstruction* instr) {
  instr = SkipBitcasts(instr);
  if (instr->opcode() == HloOpcode::kBroadcast) {
    instr = SkipBitcasts(instr->mutable_operand(0));
  }
  if (instr->opcode() == HloOpcode::kConstant &&
      ShapeUtil::IsEffectiveScalar(instr->shape())) {
    return instr;
  }
  return nullptr;
}

// The bits of a scalar floating-point constant, in its own element type.
std::optional<uint64_t> ConstantBits(const HloInstruction* constant) {
  const Literal& literal = constant->literal();
  int bytes = primitive_util::ByteWidth(literal.shape().element_type());
  if (!primitive_util::IsFloatingPointType(literal.shape().element_type()) ||
      (bytes != 2 && bytes != 4)) {
    return std::nullopt;
  }
  uint64_t bits = 0;
  std::memcpy(&bits, literal.untyped_data(), bytes);
  return bits;
}

std::optional<double> ConstantValue(const HloInstruction* constant) {
  if (constant->opcode() != HloOpcode::kConstant ||
      !ShapeUtil::IsEffectiveScalar(constant->shape())) {
    return std::nullopt;
  }
  std::vector<int64_t> index(constant->shape().dimensions().size(), 0);
  return constant->literal().GetAsDouble(index);
}

constexpr double kNegInf = -std::numeric_limits<double>::infinity();

// The direction of `b DIR' a` equivalent to `a DIR b`.
ComparisonDirection SwapOperands(ComparisonDirection dir) {
  switch (dir) {
    case ComparisonDirection::kLe:
      return ComparisonDirection::kGe;
    case ComparisonDirection::kGe:
      return ComparisonDirection::kLe;
    case ComparisonDirection::kLt:
      return ComparisonDirection::kGt;
    case ComparisonDirection::kGt:
      return ComparisonDirection::kLt;
    default:
      return dir;
  }
}

bool IsReduceOf(const HloInstruction* reduce, HloOpcode combiner) {
  if (reduce->opcode() != HloOpcode::kReduce || reduce->operand_count() != 2) {
    return false;
  }
  const HloInstruction* root = reduce->to_apply()->root_instruction();
  return root->opcode() == combiner &&
         root->operand(0)->opcode() == HloOpcode::kParameter &&
         root->operand(1)->opcode() == HloOpcode::kParameter;
}

bool BroadcastsAllButLast(const HloInstruction* broadcast) {
  if (broadcast->opcode() != HloOpcode::kBroadcast) return false;
  int64_t rank = Rank(broadcast);
  if (static_cast<int64_t>(broadcast->dimensions().size()) != rank - 1) {
    return false;
  }
  for (int64_t i = 0; i < rank - 1; ++i) {
    if (broadcast->dimensions(i) != i) return false;
  }
  return true;
}

// Checks a batched dot [b..., m, k] x rhs -> [b..., m, n] with leading batch
// dimensions, the lhs contracting its last dimension and the rhs contracting
// `rhs_contracting`.
absl::Status CheckBatchedDot(const HloInstruction* dot,
                             int64_t rhs_contracting) {
  const DotDimensionNumbers& d = dot->dot_dimension_numbers();
  int64_t rank = Rank(dot);
  if (rank < 3 || Rank(dot->operand(0)) != rank ||
      Rank(dot->operand(1)) != rank) {
    return Reject("dot rank");
  }
  int64_t batch = rank - 2;
  if (d.lhs_batch_dimensions_size() != batch ||
      d.rhs_batch_dimensions_size() != batch) {
    return Reject("dot batch dimensions");
  }
  for (int64_t i = 0; i < batch; ++i) {
    if (d.lhs_batch_dimensions(i) != i || d.rhs_batch_dimensions(i) != i) {
      return Reject("dot batch dimensions are not leading");
    }
  }
  if (d.lhs_contracting_dimensions_size() != 1 ||
      d.lhs_contracting_dimensions(0) != rank - 1 ||
      d.rhs_contracting_dimensions_size() != 1 ||
      d.rhs_contracting_dimensions(0) != rhs_contracting) {
    return Reject("dot contracting dimensions");
  }
  PrecisionConfig::Algorithm algorithm = dot->precision_config().algorithm();
  if (algorithm != PrecisionConfig::ALG_UNSET &&
      algorithm != PrecisionConfig::ALG_DOT_F16_F16_F32 &&
      algorithm != PrecisionConfig::ALG_DOT_BF16_BF16_F32) {
    return Reject("dot algorithm other than 16-bit inputs, f32 accumulation");
  }
  for (const HloInstruction* operand : dot->operands()) {
    if (!HasDefaultLayout(operand->shape())) {
      return Reject("dot operand layout");
    }
  }
  return absl::OkStatus();
}

// An integer index expression of an iota: value = index[axis] + offset.
struct IndexExpr {
  int64_t axis;
  int64_t offset;
};

std::optional<IndexExpr> MatchIndexExpr(HloInstruction* instr) {
  instr = SkipBitcasts(instr);
  switch (instr->opcode()) {
    case HloOpcode::kIota:
      return IndexExpr{Cast<HloIotaInstruction>(instr)->iota_dimension(), 0};
    case HloOpcode::kConvert:
      if (!primitive_util::IsIntegralType(instr->shape().element_type()) ||
          !primitive_util::IsIntegralType(
              instr->operand(0)->shape().element_type())) {
        return std::nullopt;
      }
      return MatchIndexExpr(instr->mutable_operand(0));
    case HloOpcode::kBroadcast: {
      if (ShapeUtil::IsEffectiveScalar(instr->operand(0)->shape())) {
        return std::nullopt;
      }
      std::optional<IndexExpr> inner = MatchIndexExpr(instr->mutable_operand(0));
      if (!inner.has_value()) return std::nullopt;
      inner->axis = instr->dimensions(inner->axis);
      return inner;
    }
    case HloOpcode::kAdd:
    case HloOpcode::kSubtract: {
      for (int i = 0; i < 2; ++i) {
        const HloInstruction* c = ScalarConstant(instr->mutable_operand(1 - i));
        if (c == nullptr) continue;
        std::optional<IndexExpr> inner = MatchIndexExpr(instr->mutable_operand(i));
        std::vector<int64_t> index(c->shape().dimensions().size(), 0);
        std::optional<int64_t> v = c->literal().GetIntegralAsS64(index);
        if (!inner.has_value() || !v.has_value()) return std::nullopt;
        if (instr->opcode() == HloOpcode::kAdd) {
          inner->offset += *v;
        } else if (i == 0) {  // x - c
          inner->offset -= *v;
        } else {  // c - x: not an index expression of the supported form
          return std::nullopt;
        }
        return inner;
      }
      return std::nullopt;
    }
    default:
      return std::nullopt;
  }
}

// Matches a predicate over [rows, cols] (axes row_axis, col_axis) of the
// supported form and returns `shift` such that the predicate is
// "col <= row + shift" (keep == true) or its negation (keep == false).
struct RowColPredicate {
  int64_t shift;
  bool true_means_col_le_row_plus_shift;
};

std::optional<RowColPredicate> MatchRowColPredicate(HloInstruction* pred,
                                                    int64_t row_axis,
                                                    int64_t col_axis) {
  pred = SkipBitcasts(pred);
  if (pred->opcode() == HloOpcode::kNot) {
    std::optional<RowColPredicate> inner =
        MatchRowColPredicate(pred->mutable_operand(0), row_axis, col_axis);
    if (!inner.has_value()) return std::nullopt;
    inner->true_means_col_le_row_plus_shift =
        !inner->true_means_col_le_row_plus_shift;
    return inner;
  }
  if (pred->opcode() == HloOpcode::kBroadcast &&
      !ShapeUtil::IsEffectiveScalar(pred->operand(0)->shape())) {
    // A predicate of a lower rank broadcast along the other dimensions: map
    // the row and column axes into the operand.
    auto dims = pred->dimensions();
    auto row = absl::c_find(dims, row_axis);
    auto col = absl::c_find(dims, col_axis);
    if (row == dims.end() || col == dims.end() || dims.size() != 2 ||
        Rank(pred->operand(0)) != 2) {
      return std::nullopt;
    }
    return MatchRowColPredicate(pred->mutable_operand(0), row - dims.begin(),
                                col - dims.begin());
  }
  if (pred->opcode() != HloOpcode::kCompare) return std::nullopt;
  std::optional<IndexExpr> a = MatchIndexExpr(pred->mutable_operand(0));
  std::optional<IndexExpr> b = MatchIndexExpr(pred->mutable_operand(1));
  if (!a.has_value() || !b.has_value()) return std::nullopt;
  ComparisonDirection dir = pred->comparison_direction();
  // Normalize to "col_expr DIR row_expr".
  if (a->axis == row_axis && b->axis == col_axis) {
    std::swap(a, b);
    dir = SwapOperands(dir);
  }
  if (a->axis != col_axis || b->axis != row_axis) return std::nullopt;
  // col + oa DIR row + ob  <=>  col DIR row + (ob - oa)
  int64_t t = b->offset - a->offset;
  switch (dir) {
    case ComparisonDirection::kLe:
      return RowColPredicate{t, true};
    case ComparisonDirection::kLt:
      return RowColPredicate{t - 1, true};
    case ComparisonDirection::kGt:  // col > row + t == !(col <= row + t)
      return RowColPredicate{t, false};
    case ComparisonDirection::kGe:  // col >= row + t == !(col <= row + t - 1)
      return RowColPredicate{t - 1, false};
    default:
      return std::nullopt;
  }
}

std::optional<Op::Kind> BinaryKind(HloOpcode opcode) {
  switch (opcode) {
    case HloOpcode::kMultiply:
      return Op::Kind::kMultiply;
    case HloOpcode::kDivide:
      return Op::Kind::kDivide;
    case HloOpcode::kAdd:
      return Op::Kind::kAdd;
    case HloOpcode::kSubtract:
      return Op::Kind::kSubtract;
    default:
      return std::nullopt;
  }
}

bool IsSupportedFloat(PrimitiveType t) {
  return t == F16 || t == BF16 || t == F32;
}

// Walks from `instr` towards its sources through bitcasts and supported
// elementwise ops (with scalar constants), appending the ops in reverse order.
// Stops at `stop` (when given) or at the first instruction that is neither.
// `allow_convert`: converts between supported float types are ops of the
// chain (the score chain); otherwise they end the walk (the query chain).
HloInstruction* WalkElementwiseChain(HloInstruction* instr,
                                     const HloInstruction* stop,
                                     bool allow_convert,
                                     std::vector<Op>& reversed_ops) {
  while (true) {
    instr = SkipBitcasts(instr);
    if (instr == stop) return instr;
    PrimitiveType t = instr->shape().element_type();
    if (!IsSupportedFloat(t) || !HasDefaultLayout(instr->shape())) {
      return instr;
    }
    if (allow_convert && instr->opcode() == HloOpcode::kConvert &&
        IsSupportedFloat(instr->operand(0)->shape().element_type())) {
      reversed_ops.push_back(Op{Op::Kind::kConvert, t});
      instr = instr->mutable_operand(0);
      continue;
    }
    if (instr->opcode() == HloOpcode::kTanh) {
      reversed_ops.push_back(Op{Op::Kind::kTanh, t});
      instr = instr->mutable_operand(0);
      continue;
    }
    std::optional<Op::Kind> kind = BinaryKind(instr->opcode());
    HloInstruction* next = nullptr;
    if (kind.has_value()) {
      for (int i = 0; i < 2 && next == nullptr; ++i) {
        const HloInstruction* c = ScalarConstant(instr->mutable_operand(i));
        if (c == nullptr || c->shape().element_type() != t) continue;
        std::optional<uint64_t> bits = ConstantBits(c);
        if (!bits.has_value()) break;
        reversed_ops.push_back(Op{*kind, t, *bits, /*constant_is_lhs=*/i == 0});
        next = instr->mutable_operand(1 - i);
      }
    }
    if (next == nullptr) return instr;
    instr = next;
  }
}

// The source of a K or V operand of the dots: through bitcasts and at most one
// broadcast that repeats each KV head for its query heads (inserted right
// before the [kv_len, head_dim] dimensions). Sets `group`.
absl::StatusOr<HloInstruction*> KvSource(HloInstruction* operand,
                                         int64_t& group) {
  HloInstruction* instr = SkipBitcasts(operand);
  group = 1;
  if (instr->opcode() == HloOpcode::kBroadcast) {
    int64_t rank = Rank(instr);
    if (rank < 3 || !HasDefaultLayout(instr->shape()) ||
        static_cast<int64_t>(instr->dimensions().size()) != rank - 1) {
      return Reject("K/V broadcast");
    }
    int64_t inserted = rank - 3;
    for (int64_t i = 0, j = 0; i < rank; ++i) {
      if (i == inserted) continue;
      if (instr->dimensions(j++) != i) {
        return Reject("K/V broadcast is not a repeat of KV heads");
      }
    }
    group = Dim(instr, inserted);
    instr = SkipBitcasts(instr->mutable_operand(0));
  }
  if (!HasDefaultLayout(instr->shape())) return Reject("K/V layout");
  return instr;
}

}  // namespace

std::string FusedAttentionSpec::ToString() const {
  return absl::StrFormat(
      "type=%s batch_heads=%d group=%d q_len=%d kv_len=%d head_dim=%d "
      "q_ops=%d score_ops=%d mask=%s",
      primitive_util::LowercasePrimitiveTypeName(type), batch_heads, group,
      q_len, kv_len, head_dim, q_ops.size(), score_ops.size(),
      mask.has_value() ? absl::StrCat("col<=row+", mask->shift) : "none");
}

absl::StatusOr<FusedAttentionMatch> MatchFusedAttention(HloInstruction* dot) {
  if (dot->opcode() != HloOpcode::kDot) return Reject("root is not a dot");
  FusedAttentionMatch match;
  FusedAttentionSpec& spec = match.spec;
  spec.type = dot->shape().element_type();
  if (spec.type != F16 && spec.type != BF16) {
    return Reject("output type is not f16 or bf16");
  }
  if (!HasDefaultLayout(dot->shape())) return Reject("output layout");
  int64_t rank = Rank(dot);
  // Second dot: probabilities [b..., q, kv] x V [b..., kv, d] -> [b..., q, d].
  ABSL_RETURN_IF_ERROR(CheckBatchedDot(dot, /*rhs_contracting=*/rank - 2));
  spec.batch_heads = 1;
  for (int64_t i = 0; i < rank - 2; ++i) spec.batch_heads *= Dim(dot, i);
  spec.q_len = Dim(dot, rank - 2);
  spec.head_dim = Dim(dot, rank - 1);
  spec.kv_len = Dim(dot->operand(0), rank - 1);
  for (const HloInstruction* operand : dot->operands()) {
    if (operand->shape().element_type() != spec.type) {
      return Reject("second dot operand type");
    }
  }

  // Probabilities: convert(divide(e, broadcast(reduce-add(e)))) to `type`.
  HloInstruction* p = SkipBitcasts(dot->mutable_operand(0));
  if (p->opcode() != HloOpcode::kConvert ||
      p->operand(0)->shape().element_type() != F32) {
    return Reject("probabilities are not converted from f32");
  }
  HloInstruction* div = SkipBitcasts(p->mutable_operand(0));
  if (div->opcode() != HloOpcode::kDivide) return Reject("no softmax divide");
  HloInstruction* e = SkipBitcasts(div->mutable_operand(0));
  HloInstruction* sum_b = SkipBitcasts(div->mutable_operand(1));
  if (!BroadcastsAllButLast(sum_b)) return Reject("softmax sum broadcast");
  HloInstruction* sum = SkipBitcasts(sum_b->mutable_operand(0));
  if (!IsReduceOf(sum, HloOpcode::kAdd) ||
      sum->dimensions().size() != 1 ||
      sum->dimensions(0) != Rank(sum->operand(0)) - 1 ||
      SkipBitcasts(sum->mutable_operand(0)) != e ||
      ConstantValue(sum->operand(1)) != std::optional<double>(0.0)) {
    return Reject("softmax sum");
  }
  if (e->opcode() != HloOpcode::kExp || e->shape().element_type() != F32) {
    return Reject("softmax exp");
  }
  HloInstruction* sub = SkipBitcasts(e->mutable_operand(0));
  if (sub->opcode() != HloOpcode::kSubtract) return Reject("softmax subtract");
  HloInstruction* x = SkipBitcasts(sub->mutable_operand(0));
  HloInstruction* max_b = SkipBitcasts(sub->mutable_operand(1));
  if (!BroadcastsAllButLast(max_b)) return Reject("softmax max broadcast");
  HloInstruction* max = SkipBitcasts(max_b->mutable_operand(0));
  std::optional<double> max_init =
      IsReduceOf(max, HloOpcode::kMaximum) ? ConstantValue(max->operand(1))
                                           : std::nullopt;
  if (!max_init.has_value() || *max_init != kNegInf ||
      max->dimensions().size() != 1 ||
      max->dimensions(0) != Rank(max->operand(0)) - 1 ||
      SkipBitcasts(max->mutable_operand(0)) != x) {
    return Reject("softmax max");
  }
  if (x->shape().element_type() != F32 ||
      x->shape().dimensions().back() != spec.kv_len) {
    return Reject("softmax input");
  }

  // Optional mask: select(pred(row, col), scores, c) or select(pred, c, scores).
  HloInstruction* scores = x;
  if (x->opcode() == HloOpcode::kSelect) {
    int value_operand = -1;
    for (int i = 1; i <= 2; ++i) {
      if (ScalarConstant(x->mutable_operand(i)) != nullptr) value_operand = i;
    }
    if (value_operand < 0) return Reject("select without a constant");
    int64_t r = Rank(x);
    std::optional<RowColPredicate> pred =
        MatchRowColPredicate(x->mutable_operand(0), r - 2, r - 1);
    if (!pred.has_value()) return Reject("mask is not a row/column predicate");
    // The scores are kept where the select picks them.
    bool keep_when_true = value_operand == 2;
    if (keep_when_true != pred->true_means_col_le_row_plus_shift) {
      return Reject("mask keeps col > row + shift");
    }
    const HloInstruction* c = ScalarConstant(x->mutable_operand(value_operand));
    std::optional<uint64_t> bits = ConstantBits(c);
    std::optional<double> value = ConstantValue(c);
    if (!bits.has_value() || !value.has_value() ||
        c->shape().element_type() != F32) {
      return Reject("mask value");
    }
    spec.mask = FusedAttentionMask{pred->shift, F32, *bits, *value == kNegInf};
    scores = SkipBitcasts(x->mutable_operand(3 - value_operand));
  }

  // Score chain down to the first dot.
  std::vector<Op> reversed;
  HloInstruction* dot1 = nullptr;
  {
    HloInstruction* cur = scores;
    // Find the first dot below the chain.
    std::vector<Op> ops;
    HloInstruction* end =
        WalkElementwiseChain(cur, /*stop=*/nullptr, /*allow_convert=*/true, ops);
    if (end->opcode() != HloOpcode::kDot) {
      return Reject("score chain does not end at a dot");
    }
    dot1 = end;
    reversed = std::move(ops);
  }
  spec.score_ops.assign(reversed.rbegin(), reversed.rend());
  // The chain must end in f32 (the softmax's type).
  PrimitiveType chain_type = dot1->shape().element_type();
  for (const Op& op : spec.score_ops) chain_type = op.type;
  if (chain_type != F32) return Reject("scores do not reach the softmax as f32");
  spec.score_type = dot1->shape().element_type();
  if (spec.score_type != spec.type && spec.score_type != F32) {
    return Reject("first dot type");
  }

  // First dot: q [b..., q, d] x K [b..., kv, d] -> [b..., q, kv].
  ABSL_RETURN_IF_ERROR(CheckBatchedDot(dot1, /*rhs_contracting=*/rank - 1));
  for (int64_t i = 0; i < rank - 2; ++i) {
    if (Dim(dot1, i) != Dim(dot, i)) return Reject("batch dimensions differ");
  }
  if (Dim(dot1, rank - 2) != spec.q_len || Dim(dot1, rank - 1) != spec.kv_len ||
      Dim(dot1->operand(0), rank - 1) != spec.head_dim ||
      Dim(dot->operand(1), rank - 2) != spec.kv_len) {
    return Reject("dot shapes do not chain");
  }
  for (const HloInstruction* operand : dot1->operands()) {
    if (operand->shape().element_type() != spec.type) {
      return Reject("first dot operand type");
    }
  }

  // Query chain and sources.
  std::vector<Op> q_reversed;
  match.q = WalkElementwiseChain(dot1->mutable_operand(0), /*stop=*/nullptr,
                                 /*allow_convert=*/false, q_reversed);
  spec.q_ops.assign(q_reversed.rbegin(), q_reversed.rend());
  for (const Op& op : spec.q_ops) {
    if (op.type != spec.type) return Reject("query op type");
  }
  if (match.q->shape().element_type() != spec.type ||
      !HasDefaultLayout(match.q->shape()) ||
      ShapeUtil::ElementsIn(match.q->shape()) !=
          spec.batch_heads * spec.q_len * spec.head_dim) {
    return Reject("query source");
  }
  int64_t k_group = 1, v_group = 1;
  ABSL_ASSIGN_OR_RETURN(match.k, KvSource(dot1->mutable_operand(1), k_group));
  ABSL_ASSIGN_OR_RETURN(match.v, KvSource(dot->mutable_operand(1), v_group));
  if (k_group != v_group || spec.batch_heads % k_group != 0) {
    return Reject("K and V group sizes");
  }
  spec.group = k_group;
  int64_t kv_elements = spec.batch_heads / spec.group * spec.kv_len *
                        spec.head_dim;
  for (const HloInstruction* src : {match.k, match.v}) {
    if (src->shape().element_type() != spec.type ||
        ShapeUtil::ElementsIn(src->shape()) != kv_elements) {
      return Reject("K/V source");
    }
  }
  if (match.q == match.k || match.q == match.v || match.k == match.v) {
    return Reject("q, k and v are not distinct");
  }

  // Collect the pattern: every instruction between the sources and the root.
  // Instructions that depend on no source (constants, iotas and what is
  // computed from them) are cloned into the fusion; every other instruction
  // must have all its users inside the pattern.
  match.root = dot;
  absl::flat_hash_set<HloInstruction*> sources = {match.q, match.k, match.v};
  absl::flat_hash_map<HloInstruction*, bool> depends_on_source;
  std::vector<HloInstruction*> post_order;
  std::function<bool(HloInstruction*)> visit =
      [&](HloInstruction* instr) -> bool {
    if (sources.contains(instr)) return true;
    auto it = depends_on_source.find(instr);
    if (it != depends_on_source.end()) return it->second;
    if (instr->opcode() == HloOpcode::kParameter) {
      depends_on_source[instr] = true;  // an unexpected input: rejected below
      post_order.push_back(instr);
      return true;
    }
    bool depends = false;
    for (HloInstruction* operand : instr->mutable_operands()) {
      depends |= visit(operand);
    }
    depends_on_source[instr] = depends;
    post_order.push_back(instr);
    return depends;
  };
  visit(dot);
  absl::flat_hash_set<HloInstruction*> in_pattern(post_order.begin(),
                                                  post_order.end());
  for (HloInstruction* instr : post_order) {
    if (instr->opcode() == HloOpcode::kParameter) {
      return Reject("an input other than q, k and v");
    }
    if (instr->HasSideEffect()) return Reject("side effect");
    if (instr == dot || !depends_on_source[instr]) continue;
    for (const HloInstruction* user : instr->users()) {
      if (!in_pattern.contains(user)) {
        return Reject(absl::StrCat(instr->name(), " has a user outside"));
      }
    }
  }
  match.instructions = std::move(post_order);
  return match;
}

int64_t FusedAttentionBlockKv(int64_t head_dim_padded) { return 64; }

namespace {

int64_t PowerOfTwoAtLeast(int64_t n) {
  int64_t p = 1;
  while (p < n) p *= 2;
  return p;
}

}  // namespace

int64_t FusedAttentionNumPrograms(const FusedAttentionSpec& spec,
                                  const FusedAttentionTiling& tiling) {
  return spec.batch_heads *
         ((spec.q_len + tiling.block_q - 1) / tiling.block_q);
}

int64_t FusedAttentionSharedMemoryBytes(const FusedAttentionSpec& spec,
                                        const FusedAttentionTiling& tiling) {
  int64_t b = primitive_util::ByteWidth(spec.type);
  // K and V tiles per pipeline stage, the q tile, and the probability tile
  // converted for the second dot.
  return tiling.num_stages * 2 * tiling.block_kv * tiling.head_dim_padded * b +
         tiling.block_q * tiling.head_dim_padded * b +
         tiling.block_q * tiling.block_kv * b;
}

absl::StatusOr<FusedAttentionTiling> FusedAttentionTilingFromConfig(
    const FusedAttentionSpec& spec, int64_t block_q, int64_t num_warps,
    int64_t num_stages) {
  FusedAttentionTiling t;
  t.head_dim_padded = std::max<int64_t>(16, PowerOfTwoAtLeast(spec.head_dim));
  t.block_kv = FusedAttentionBlockKv(t.head_dim_padded);
  t.block_q = block_q;
  t.num_warps = num_warps;
  t.num_stages = num_stages;
  if (t.head_dim_padded > 128 || block_q < 16 ||
      block_q != PowerOfTwoAtLeast(block_q) || num_warps < 1 ||
      num_stages < 1) {
    return absl::InvalidArgumentError("invalid fused attention tiling");
  }
  return t;
}

absl::StatusOr<FusedAttentionTiling> ChooseFusedAttentionTiling(
    const FusedAttentionSpec& spec, const se::DeviceDescription& device) {
  const se::CudaComputeCapability* cc =
      device.gpu_compute_capability().cuda_compute_capability();
  if (cc == nullptr || !cc->IsAtLeastAmpere()) {
    return absl::FailedPreconditionError(
        "fused attention needs CUDA compute capability >= 8.0");
  }
  // Above 128 the kernel's accumulator and query tile exceed what a 4-warp
  // program holds in registers without spilling; measured slower than the
  // unfused program on the A100 (v2 run, rounds/r01/inspect/experiments/
  // x1c_sweep: best 0.86x at head size 192).
  if (spec.head_dim > 128) {
    return absl::FailedPreconditionError("head size above 128");
  }
  // Prefill-like attention only: with few query rows a program holds mostly
  // padding rows, and without splitting the key sequence (not implemented)
  // short-query attention has too few programs to fill the device.
  if (spec.q_len < 64) {
    return absl::FailedPreconditionError("fewer than 64 query rows");
  }
  FusedAttentionTiling t;
  t.head_dim_padded = std::max<int64_t>(16, PowerOfTwoAtLeast(spec.head_dim));
  t.block_kv = FusedAttentionBlockKv(t.head_dim_padded);
  // 128 query rows x 64 key rows, 4 warps (x1b_template, x1d_sweep: 8 warps
  // and 128-row key tiles measured slower); 3 pipeline stages up to head size
  // 64, 2 at 128 (shared memory).
  t.block_q = 128;
  t.num_warps = 4;
  t.num_stages = t.head_dim_padded <= 64 ? 3 : 2;
  t.block_q = std::min(t.block_q, PowerOfTwoAtLeast(spec.q_len));
  while (t.num_stages > 1 && FusedAttentionSharedMemoryBytes(spec, t) >
                                 device.shared_memory_per_block_optin()) {
    --t.num_stages;
  }
  if (FusedAttentionSharedMemoryBytes(spec, t) >
      device.shared_memory_per_block_optin()) {
    return absl::FailedPreconditionError("tiles exceed shared memory");
  }
  if (FusedAttentionNumPrograms(spec, t) < device.core_count()) {
    return absl::FailedPreconditionError("too few programs for the device");
  }
  return t;
}

namespace {

// Writes the kernel's Triton IR. Names are unique SSA values; tile types are
// spelled out in full.
class IrWriter {
 public:
  std::string Name(absl::string_view prefix) {
    // The "w_" prefix keeps generated names apart from the fixed ones.
    return absl::StrCat("%w_", prefix, counter_++);
  }
  void Line(absl::string_view text) { absl::StrAppend(&ir_, "    ", text, "\n"); }
  std::string ir_;

 private:
  int counter_ = 0;
};

std::string TypeName(PrimitiveType t) {
  switch (t) {
    case F16:
      return "f16";
    case BF16:
      return "bf16";
    case F32:
      return "f32";
    default:
      return "invalid";
  }
}

std::string Tensor(absl::Span<const int64_t> dims, absl::string_view element) {
  return absl::StrCat("tensor<", absl::StrJoin(dims, "x"), "x", element, ">");
}

std::string HexBits(uint64_t bits, PrimitiveType t) {
  return t == F32 ? absl::StrFormat("0x%08X", bits)
                  : absl::StrFormat("0x%04X", bits);
}

// Applies `ops` to the 2-D tile `value` of element type `type` and shape
// `dims`; 16-bit ops are computed in f32 and rounded to their type, as XLA's
// elementwise code does. Returns the result and updates `type`.
std::string ApplyOps(IrWriter& w, absl::Span<const FusedAttentionElementwiseOp> ops,
                     std::string value, PrimitiveType& type,
                     absl::Span<const int64_t> dims) {
  std::string f32_tile = Tensor(dims, "f32");
  auto to_f32 = [&](const std::string& v, PrimitiveType t) -> std::string {
    if (t == F32) return v;
    std::string r = w.Name("ext");
    w.Line(absl::StrCat(r, " = arith.extf ", v, " : ", Tensor(dims, TypeName(t)),
                        " to ", f32_tile));
    return r;
  };
  auto from_f32 = [&](const std::string& v, PrimitiveType t) -> std::string {
    if (t == F32) return v;
    std::string r = w.Name("trunc");
    w.Line(absl::StrCat(r, " = arith.truncf ", v, " : ", f32_tile, " to ",
                        Tensor(dims, TypeName(t))));
    return r;
  };
  for (const FusedAttentionElementwiseOp& op : ops) {
    std::string x = to_f32(value, type);
    std::string y;
    switch (op.kind) {
      case Op::Kind::kConvert:
        y = x;
        break;
      case Op::Kind::kTanh: {
        y = w.Name("tanh");
        if (op.type == F32) {
          w.Line(absl::StrCat(
              y, " = tt.extern_elementwise ", x,
              " {libname = \"\", libpath = \"\", pure = true, symbol = "
              "\"__nv_tanhf\"} : (",
              f32_tile, ") -> ", f32_tile));
        } else {
          // A 16-bit tanh: the hardware approximation (MUFU.TANH, compute
          // capability >= 7.5; max relative error 2^-10.987, about one
          // rounding step of the result type), as FlashAttention applies
          // softcap; the result is rounded to the op's type below.
          w.Line(absl::StrCat(
              y, " = tt.elementwise_inline_asm \"tanh.approx.f32 $0, $1;\" "
              "{constraints = \"=f,f\", packed_element = 1 : i32, pure = true} ",
              x, " : ", f32_tile, " -> ", f32_tile));
        }
        break;
      }
      default: {
        // The constant in its own type, widened exactly to f32.
        std::string c = w.Name("c");
        w.Line(absl::StrCat(c, " = arith.constant dense<",
                            HexBits(op.constant_bits, op.type), "> : ",
                            Tensor(dims, TypeName(op.type))));
        std::string cf = to_f32(c, op.type);
        const char* mnemonic = op.kind == Op::Kind::kMultiply ? "arith.mulf"
                               : op.kind == Op::Kind::kDivide ? "arith.divf"
                               : op.kind == Op::Kind::kAdd    ? "arith.addf"
                                                              : "arith.subf";
        y = w.Name("e");
        const std::string& lhs = op.constant_is_lhs ? cf : x;
        const std::string& rhs = op.constant_is_lhs ? x : cf;
        w.Line(absl::StrCat(y, " = ", mnemonic, " ", lhs, ", ", rhs, " : ",
                            f32_tile));
        break;
      }
    }
    value = from_f32(y, op.type);
    type = op.type;
  }
  return value;
}

}  // namespace

std::string FusedAttentionTritonIr(const FusedAttentionSpec& spec,
                                   const FusedAttentionTiling& tiling,
                                   absl::string_view fn_name) {
  const int64_t BM = tiling.block_q, BN = tiling.block_kv,
                Dp = tiling.head_dim_padded;
  const int64_t D = spec.head_dim, Sq = spec.q_len, Sk = spec.kv_len;
  const int64_t NM = (Sq + BM - 1) / BM, NK = (Sk + BN - 1) / BN;
  const std::string T = TypeName(spec.type);
  const std::string ptr = absl::StrCat("!tt.ptr<", T, ">");
  auto tens = [](std::initializer_list<int64_t> dims, absl::string_view e) {
    return Tensor(std::vector<int64_t>(dims), e);
  };
  auto ptrs = [&](std::initializer_list<int64_t> dims) {
    return tens(dims, ptr);
  };
  IrWriter w;
  std::string out = "module {\n";
  absl::StrAppend(&out, "  tt.func public @", fn_name, "(%q: ", ptr,
                  " {tt.divisibility = 16 : i32}, %k: ", ptr,
                  " {tt.divisibility = 16 : i32}, %v: ", ptr,
                  " {tt.divisibility = 16 : i32}, %o: ", ptr,
                  " {tt.divisibility = 16 : i32}) attributes {noinline = false} {\n");
  // Program -> (batch-head bh, query tile i); KV row block bh / group.
  w.Line("%pid = tt.get_program_id x : i32");
  w.Line(absl::StrCat("%cNM = arith.constant ", NM, " : i32"));
  w.Line("%i = arith.remsi %pid, %cNM : i32");
  w.Line("%bh = arith.divsi %pid, %cNM : i32");
  w.Line(absl::StrCat("%cG = arith.constant ", spec.group, " : i32"));
  w.Line("%bk = arith.divsi %bh, %cG : i32");
  w.Line("%bh64 = arith.extsi %bh : i32 to i64");
  w.Line("%bk64 = arith.extsi %bk : i32 to i64");
  w.Line(absl::StrCat("%cSqD = arith.constant ", Sq * D, " : i64"));
  w.Line(absl::StrCat("%cSkD = arith.constant ", Sk * D, " : i64"));
  w.Line("%qoff = arith.muli %bh64, %cSqD : i64");
  w.Line("%koff = arith.muli %bk64, %cSkD : i64");
  w.Line(absl::StrCat("%qb = tt.addptr %q, %qoff : ", ptr, ", i64"));
  w.Line(absl::StrCat("%ob = tt.addptr %o, %qoff : ", ptr, ", i64"));
  w.Line(absl::StrCat("%kb = tt.addptr %k, %koff : ", ptr, ", i64"));
  w.Line(absl::StrCat("%vb = tt.addptr %v, %koff : ", ptr, ", i64"));
  // Index ranges and the [BM, Dp] offsets and mask of q and o.
  w.Line(absl::StrCat("%rm = tt.make_range {end = ", BM, " : i32, start = 0 : i32} : ", tens({BM}, "i32")));
  w.Line(absl::StrCat("%rn = tt.make_range {end = ", BN, " : i32, start = 0 : i32} : ", tens({BN}, "i32")));
  w.Line(absl::StrCat("%rd = tt.make_range {end = ", Dp, " : i32, start = 0 : i32} : ", tens({Dp}, "i32")));
  w.Line(absl::StrCat("%cBM = arith.constant ", BM, " : i32"));
  w.Line("%m0 = arith.muli %i, %cBM : i32");
  w.Line(absl::StrCat("%m0s = tt.splat %m0 : i32 -> ", tens({BM}, "i32")));
  w.Line(absl::StrCat("%om = arith.addi %m0s, %rm : ", tens({BM}, "i32")));
  w.Line(absl::StrCat("%ome = tt.expand_dims %om {axis = 1 : i32} : ", tens({BM}, "i32"), " -> ", tens({BM, 1}, "i32")));
  w.Line(absl::StrCat("%cD_m = arith.constant dense<", D, "> : ", tens({BM, 1}, "i32")));
  w.Line(absl::StrCat("%omD = arith.muli %ome, %cD_m : ", tens({BM, 1}, "i32")));
  w.Line(absl::StrCat("%omDb = tt.broadcast %omD : ", tens({BM, 1}, "i32"), " -> ", tens({BM, Dp}, "i32")));
  w.Line(absl::StrCat("%rde0 = tt.expand_dims %rd {axis = 0 : i32} : ", tens({Dp}, "i32"), " -> ", tens({1, Dp}, "i32")));
  w.Line(absl::StrCat("%rdb_m = tt.broadcast %rde0 : ", tens({1, Dp}, "i32"), " -> ", tens({BM, Dp}, "i32")));
  w.Line(absl::StrCat("%qo_off = arith.addi %omDb, %rdb_m : ", tens({BM, Dp}, "i32")));
  w.Line(absl::StrCat("%cSq_m = arith.constant dense<", Sq, "> : ", tens({BM, 1}, "i32")));
  w.Line(absl::StrCat("%mrow = arith.cmpi slt, %ome, %cSq_m : ", tens({BM, 1}, "i32")));
  w.Line(absl::StrCat("%mrowb = tt.broadcast %mrow : ", tens({BM, 1}, "i1"), " -> ", tens({BM, Dp}, "i1")));
  w.Line(absl::StrCat("%cD_d = arith.constant dense<", D, "> : ", tens({1, Dp}, "i32")));
  w.Line(absl::StrCat("%mcol = arith.cmpi slt, %rde0, %cD_d : ", tens({1, Dp}, "i32")));
  w.Line(absl::StrCat("%mcolb_m = tt.broadcast %mcol : ", tens({1, Dp}, "i1"), " -> ", tens({BM, Dp}, "i1")));
  w.Line(absl::StrCat("%qmask = arith.andi %mrowb, %mcolb_m : ", tens({BM, Dp}, "i1")));
  w.Line(absl::StrCat("%qbs = tt.splat %qb : ", ptr, " -> ", ptrs({BM, Dp})));
  w.Line(absl::StrCat("%qp = tt.addptr %qbs, %qo_off : ", ptrs({BM, Dp}), ", ", tens({BM, Dp}, "i32")));
  w.Line(absl::StrCat("%zq = arith.constant dense<0.000000e+00> : ", tens({BM, Dp}, T)));
  w.Line(absl::StrCat("%q0 = tt.load %qp, %qmask, %zq : ", ptrs({BM, Dp})));
  PrimitiveType q_type = spec.type;
  std::string q_tile = ApplyOps(w, spec.q_ops, "%q0", q_type, {BM, Dp});
  // K^T [Dp, BN] and V [BN, Dp] offsets.
  w.Line(absl::StrCat("%rde1 = tt.expand_dims %rd {axis = 1 : i32} : ", tens({Dp}, "i32"), " -> ", tens({Dp, 1}, "i32")));
  w.Line(absl::StrCat("%rdb_k = tt.broadcast %rde1 : ", tens({Dp, 1}, "i32"), " -> ", tens({Dp, BN}, "i32")));
  w.Line(absl::StrCat("%cD_k1 = arith.constant dense<", D, "> : ", tens({Dp, 1}, "i32")));
  w.Line(absl::StrCat("%mcol_k = arith.cmpi slt, %rde1, %cD_k1 : ", tens({Dp, 1}, "i32")));
  w.Line(absl::StrCat("%mcolb_k = tt.broadcast %mcol_k : ", tens({Dp, 1}, "i1"), " -> ", tens({Dp, BN}, "i1")));
  w.Line(absl::StrCat("%rne0 = tt.expand_dims %rn {axis = 0 : i32} : ", tens({BN}, "i32"), " -> ", tens({1, BN}, "i32")));
  w.Line(absl::StrCat("%rne1 = tt.expand_dims %rn {axis = 1 : i32} : ", tens({BN}, "i32"), " -> ", tens({BN, 1}, "i32")));
  w.Line(absl::StrCat("%rdb_v = tt.broadcast %rde0 : ", tens({1, Dp}, "i32"), " -> ", tens({BN, Dp}, "i32")));
  w.Line(absl::StrCat("%mcolb_v = tt.broadcast %mcol : ", tens({1, Dp}, "i1"), " -> ", tens({BN, Dp}, "i1")));
  w.Line(absl::StrCat("%kbs = tt.splat %kb : ", ptr, " -> ", ptrs({Dp, BN})));
  w.Line(absl::StrCat("%vbs = tt.splat %vb : ", ptr, " -> ", ptrs({BN, Dp})));
  w.Line(absl::StrCat("%zk = arith.constant dense<0.000000e+00> : ", tens({Dp, BN}, T)));
  w.Line(absl::StrCat("%zv = arith.constant dense<0.000000e+00> : ", tens({BN, Dp}, T)));
  w.Line(absl::StrCat("%cD_n0 = arith.constant dense<", D, "> : ", tens({1, BN}, "i32")));
  w.Line(absl::StrCat("%cD_n1 = arith.constant dense<", D, "> : ", tens({BN, 1}, "i32")));
  w.Line(absl::StrCat("%cSk_n0 = arith.constant dense<", Sk, "> : ", tens({1, BN}, "i32")));
  w.Line(absl::StrCat("%cSk_n1 = arith.constant dense<", Sk, "> : ", tens({BN, 1}, "i32")));
  w.Line(absl::StrCat("%cSk_mn = arith.constant dense<", Sk, "> : ", tens({BM, BN}, "i32")));
  w.Line(absl::StrCat("%ninf = arith.constant dense<0xFF800000> : ", tens({BM, BN}, "f32")));
  w.Line(absl::StrCat("%zs = arith.constant dense<0.000000e+00> : ", tens({BM, BN}, "f32")));
  w.Line(absl::StrCat("%ninf_m = arith.constant dense<0xFF800000> : ", tens({BM}, "f32")));
  w.Line(absl::StrCat("%zero_m = arith.constant dense<0.000000e+00> : ", tens({BM}, "f32")));
  w.Line(absl::StrCat("%acc0 = arith.constant dense<0.000000e+00> : ", tens({BM, Dp}, "f32")));
  if (spec.mask.has_value()) {
    w.Line(absl::StrCat("%csh = arith.constant dense<", spec.mask->shift, "> : ", tens({BM, 1}, "i32")));
    w.Line(absl::StrCat("%rlim = arith.addi %ome, %csh : ", tens({BM, 1}, "i32")));
    w.Line(absl::StrCat("%rlimb = tt.broadcast %rlim : ", tens({BM, 1}, "i32"), " -> ", tens({BM, BN}, "i32")));
    w.Line(absl::StrCat("%cmv = arith.constant dense<", HexBits(spec.mask->masked_value_bits, F32), "> : ", tens({BM, BN}, "f32")));
  }
  // Loop bound: all key tiles, or, when masked entries are -inf, the tiles up
  // to the last kept column of the program's last row.
  w.Line(absl::StrCat("%cNK = arith.constant ", NK, " : i32"));
  w.Line("%c0 = arith.constant 0 : i32");
  w.Line("%c1 = arith.constant 1 : i32");
  if (spec.mask.has_value() && spec.mask->masked_value_is_neg_inf) {
    w.Line(absl::StrCat("%cBN = arith.constant ", BN, " : i32"));
    w.Line("%ip1 = arith.addi %i, %c1 : i32");
    w.Line("%rowend = arith.muli %ip1, %cBM : i32");
    // kept columns of the last row: 0 .. rowend - 1 + shift, i.e. a count of
    // rowend + shift
    w.Line(absl::StrCat("%cshift = arith.constant ", spec.mask->shift, " : i32"));
    w.Line("%ncols0 = arith.addi %rowend, %cshift : i32");
    w.Line("%ncols = arith.maxsi %ncols0, %c0 : i32");
    w.Line(absl::StrCat("%cBNm1 = arith.constant ", BN - 1, " : i32"));
    w.Line("%ncolsr = arith.addi %ncols, %cBNm1 : i32");
    w.Line("%nend0 = arith.divsi %ncolsr, %cBN : i32");
    w.Line("%nend = arith.minsi %nend0, %cNK : i32");
  } else {
    w.Line("%nend = arith.addi %cNK, %c0 : i32");
  }
  w.Line(absl::StrCat("%res:3 = scf.for %j = %c0 to %nend step %c1 iter_args(%acc = %acc0, %m = %ninf_m, %l = %zero_m) -> (",
                      tens({BM, Dp}, "f32"), ", ", tens({BM}, "f32"), ", ", tens({BM}, "f32"), ")  : i32 {"));
  w.Line(absl::StrCat("%cBNj = arith.constant ", BN, " : i32"));
  w.Line("%n0 = arith.muli %j, %cBNj : i32");
  w.Line(absl::StrCat("%n0s0 = tt.splat %n0 : i32 -> ", tens({1, BN}, "i32")));
  w.Line(absl::StrCat("%cols0 = arith.addi %n0s0, %rne0 : ", tens({1, BN}, "i32")));
  w.Line(absl::StrCat("%n0s1 = tt.splat %n0 : i32 -> ", tens({BN, 1}, "i32")));
  w.Line(absl::StrCat("%cols1 = arith.addi %n0s1, %rne1 : ", tens({BN, 1}, "i32")));
  w.Line(absl::StrCat("%kcolD = arith.muli %cols0, %cD_n0 : ", tens({1, BN}, "i32")));
  w.Line(absl::StrCat("%kcolDb = tt.broadcast %kcolD : ", tens({1, BN}, "i32"), " -> ", tens({Dp, BN}, "i32")));
  w.Line(absl::StrCat("%koffs = arith.addi %rdb_k, %kcolDb : ", tens({Dp, BN}, "i32")));
  w.Line(absl::StrCat("%kp = tt.addptr %kbs, %koffs : ", ptrs({Dp, BN}), ", ", tens({Dp, BN}, "i32")));
  w.Line(absl::StrCat("%kin = arith.cmpi slt, %cols0, %cSk_n0 : ", tens({1, BN}, "i32")));
  w.Line(absl::StrCat("%kinb = tt.broadcast %kin : ", tens({1, BN}, "i1"), " -> ", tens({Dp, BN}, "i1")));
  w.Line(absl::StrCat("%kmask = arith.andi %mcolb_k, %kinb : ", tens({Dp, BN}, "i1")));
  w.Line(absl::StrCat("%kt = tt.load %kp, %kmask, %zk : ", ptrs({Dp, BN})));
  w.Line(absl::StrCat("%s32 = tt.dot ", q_tile, ", %kt, %zs, inputPrecision = tf32 : ",
                      tens({BM, Dp}, T), " * ", tens({Dp, BN}, T), " -> ", tens({BM, BN}, "f32")));
  // The first dot's result type, then the score chain, in f32 at its end.
  std::string s = "%s32";
  PrimitiveType s_type = F32;
  if (spec.score_type != F32) {
    w.Line(absl::StrCat("%s16 = arith.truncf %s32 : ", tens({BM, BN}, "f32"),
                        " to ", tens({BM, BN}, TypeName(spec.score_type))));
    s = "%s16";
    s_type = spec.score_type;
  }
  s = ApplyOps(w, spec.score_ops, s, s_type, {BM, BN});
  // The mask (kept where col <= row + shift), then the key bound of the tile.
  w.Line(absl::StrCat("%colsb = tt.broadcast %cols0 : ", tens({1, BN}, "i32"), " -> ", tens({BM, BN}, "i32")));
  if (spec.mask.has_value()) {
    w.Line(absl::StrCat("%keep = arith.cmpi sle, %colsb, %rlimb : ", tens({BM, BN}, "i32")));
    w.Line(absl::StrCat("%sk = arith.select %keep, ", s, ", %cmv : ", tens({BM, BN}, "i1"), ", ", tens({BM, BN}, "f32")));
    s = "%sk";
  }
  w.Line(absl::StrCat("%inb = arith.cmpi slt, %colsb, %cSk_mn : ", tens({BM, BN}, "i32")));
  w.Line(absl::StrCat("%sm = arith.select %inb, ", s, ", %ninf : ", tens({BM, BN}, "i1"), ", ", tens({BM, BN}, "f32")));
  // Online softmax: running max m (NaN-propagating, as HLO maximum), running
  // sum l, rescaled accumulator; a row with no kept entry yet uses 0 as its
  // reference so that exp(-inf - 0) = 0 instead of NaN.
  const std::string mn = tens({BM, BN}, "f32"), mv = tens({BM}, "f32"),
                    md = tens({BM, Dp}, "f32");
  w.Line(absl::StrCat("%rmax = \"tt.reduce\"(%sm) <{axis = 1 : i32}> ({"));
  w.Line("^bb0(%x0: f32, %x1: f32):");
  w.Line("  %mx = arith.maximumf %x0, %x1 : f32");
  w.Line("  tt.reduce.return %mx : f32");
  w.Line(absl::StrCat("}) : (", mn, ") -> ", mv));
  w.Line(absl::StrCat("%mnew = arith.maximumf %m, %rmax : ", mv));
  w.Line(absl::StrCat("%isninf = arith.cmpf oeq, %mnew, %ninf_m : ", mv));
  w.Line(absl::StrCat("%msafe = arith.select %isninf, %zero_m, %mnew : ", tens({BM}, "i1"), ", ", mv));
  w.Line(absl::StrCat("%dm = arith.subf %m, %msafe : ", mv));
  w.Line(absl::StrCat("%alpha = math.exp %dm : ", mv));
  w.Line(absl::StrCat("%mse = tt.expand_dims %msafe {axis = 1 : i32} : ", mv, " -> ", tens({BM, 1}, "f32")));
  w.Line(absl::StrCat("%msb = tt.broadcast %mse : ", tens({BM, 1}, "f32"), " -> ", mn));
  w.Line(absl::StrCat("%sd = arith.subf %sm, %msb : ", mn));
  w.Line(absl::StrCat("%p = math.exp %sd : ", mn));
  w.Line(absl::StrCat("%rsum = \"tt.reduce\"(%p) <{axis = 1 : i32}> ({"));
  w.Line("^bb0(%y0: f32, %y1: f32):");
  w.Line("  %ad = arith.addf %y0, %y1 : f32");
  w.Line("  tt.reduce.return %ad : f32");
  w.Line(absl::StrCat("}) : (", mn, ") -> ", mv));
  w.Line(absl::StrCat("%la = arith.mulf %l, %alpha : ", mv));
  w.Line(absl::StrCat("%lnew = arith.addf %la, %rsum : ", mv));
  w.Line(absl::StrCat("%ale = tt.expand_dims %alpha {axis = 1 : i32} : ", mv, " -> ", tens({BM, 1}, "f32")));
  w.Line(absl::StrCat("%alb = tt.broadcast %ale : ", tens({BM, 1}, "f32"), " -> ", md));
  w.Line(absl::StrCat("%accs = arith.mulf %acc, %alb : ", md));
  w.Line(absl::StrCat("%p16 = arith.truncf %p : ", mn, " to ", tens({BM, BN}, T)));
  w.Line(absl::StrCat("%vrowD = arith.muli %cols1, %cD_n1 : ", tens({BN, 1}, "i32")));
  w.Line(absl::StrCat("%vrowDb = tt.broadcast %vrowD : ", tens({BN, 1}, "i32"), " -> ", tens({BN, Dp}, "i32")));
  w.Line(absl::StrCat("%voffs = arith.addi %vrowDb, %rdb_v : ", tens({BN, Dp}, "i32")));
  w.Line(absl::StrCat("%vp = tt.addptr %vbs, %voffs : ", ptrs({BN, Dp}), ", ", tens({BN, Dp}, "i32")));
  w.Line(absl::StrCat("%vin = arith.cmpi slt, %cols1, %cSk_n1 : ", tens({BN, 1}, "i32")));
  w.Line(absl::StrCat("%vinb = tt.broadcast %vin : ", tens({BN, 1}, "i1"), " -> ", tens({BN, Dp}, "i1")));
  w.Line(absl::StrCat("%vmask = arith.andi %vinb, %mcolb_v : ", tens({BN, Dp}, "i1")));
  w.Line(absl::StrCat("%vt = tt.load %vp, %vmask, %zv : ", ptrs({BN, Dp})));
  w.Line(absl::StrCat("%accn = tt.dot %p16, %vt, %accs, inputPrecision = tf32 : ", tens({BM, BN}, T), " * ",
                      tens({BN, Dp}, T), " -> ", md));
  w.Line(absl::StrCat("scf.yield %accn, %mnew, %lnew : ", md, ", ", mv, ", ", mv));
  w.Line("}");
  // Normalize, round to the output type, store the kept rows and columns.
  w.Line(absl::StrCat("%lfe = tt.expand_dims %res#2 {axis = 1 : i32} : ", mv, " -> ", tens({BM, 1}, "f32")));
  w.Line(absl::StrCat("%lfb = tt.broadcast %lfe : ", tens({BM, 1}, "f32"), " -> ", md));
  w.Line(absl::StrCat("%outf = arith.divf %res#0, %lfb : ", md));
  w.Line(absl::StrCat("%out = arith.truncf %outf : ", md, " to ", tens({BM, Dp}, T)));
  w.Line(absl::StrCat("%obs = tt.splat %ob : ", ptr, " -> ", ptrs({BM, Dp})));
  w.Line(absl::StrCat("%op = tt.addptr %obs, %qo_off : ", ptrs({BM, Dp}), ", ", tens({BM, Dp}, "i32")));
  w.Line(absl::StrCat("tt.store %op, %out, %qmask : ", ptrs({BM, Dp})));
  w.Line("tt.return");
  absl::StrAppend(&out, w.ir_, "  }\n}\n");
  return out;
}

}  // namespace xla::gpu
