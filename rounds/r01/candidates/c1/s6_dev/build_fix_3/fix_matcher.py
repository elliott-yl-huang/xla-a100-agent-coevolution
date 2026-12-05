"""Build-fix attempt 3 of r01/c1 (the last one allowed), part 2, applied to the branch r01/c1-triton-fused-attention
(run in the XLA tree root), with part 1 (fix_presence.py, commit 838c9dd) in the same build.

Failed step: the GPU development check of attempt 2 (node step 087_r01_c1_s6_check_attempt2). Attention without grouped
queries (bf16 4x32x32x2048x32, f16 4x32x32x2048x64, f16 16x12x12x1024x64) and the grouped f16 1x32x8x1000x64 were not
fused. The rewriter's log (deviceless hlo-opt, s6_dev/deviceless_attempt2/*.log) gives "dot contracting dimensions" for
all four, and the HLO at the pass (s6_dev/deviceless_attempt2/dump_*) shows why:
  - the first dot reads K transposed, [b..., head_dim, kv_len], and contracts dimension rank - 2: the frontend's K^T is
    still a transpose of the last two dimensions (of K itself, or below the grouped-query broadcast);
  - with batch 1 the grouped-query broadcast also re-inserts the size-1 batch dimension ([8,...] -> [1,8,4,...]).
Change: K may be read either way; KvSource walks through bitcasts, at most one grouped-query broadcast and, for a K read
transposed, exactly one transpose of the last two dimensions, in either order; the broadcast may insert dimensions of
size 1 anywhere before the last two dimensions and at most one dimension of any size (the group) right before them, so
that query head bh still reads KV head bh / group. The ranks of the two dots must be equal. The kernel and its IR are
unchanged: they read the source of K, which is [b..., kv_len, head_dim] row-major in every accepted form.
Tests (fused_attention_rewriter_test): the two forms from the dumps are fused (group 1 and group 4) and the emitter's
re-match recovers them; a broadcast that repeats the KV heads group-major is left alone.
"""
import sys

CC = "xla/backends/gpu/codegen/triton/fused_attention.cc"
TEST = "xla/backends/gpu/transforms/fused_attention_rewriter_test.cc"

BITCAST_OLD = """bool IsBitcastLike(const HloInstruction* instr) {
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
"""

# The design's layout contract (c1_design.md section 2): every instruction on the paths of q, k and v has the default
# layout. A bitcast between row-major shapes is a reshape; one that changes the layout can permute the logical
# dimensions, so it is no longer looked through (none occurs in the modules of the round: s6_dev/deviceless_attempt2).
BITCAST_NEW = """bool HasDefaultLayout(const Shape& shape) {
  return shape.IsArray() && !shape.is_dynamic() &&
         (!shape.has_layout() ||
          LayoutUtil::IsMonotonicWithDim0Major(shape.layout()));
}

// A bitcast between row-major shapes, or a reshape that is a bitcast, keeps
// the row-major order of the elements. A bitcast that changes the layout can
// permute the logical dimensions; it is not looked through.
bool IsBitcastLike(const HloInstruction* instr) {
  if (instr->opcode() == HloOpcode::kBitcast) {
    return HasDefaultLayout(instr->shape()) &&
           HasDefaultLayout(instr->operand(0)->shape());
  }
  return instr->opcode() == HloOpcode::kReshape &&
         ShapeUtil::ReshapeIsBitcast(instr->operand(0)->shape(),
                                     instr->shape());
}

HloInstruction* SkipBitcasts(HloInstruction* instr) {
  while (IsBitcastLike(instr)) {
    instr = instr->mutable_operand(0);
  }
  return instr;
}
"""

KV_OLD = """// The source of a K or V operand of the dots: through bitcasts and at most one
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
"""

KV_NEW = """// The number of query heads per KV head of a broadcast that repeats each KV
// head for consecutive query heads: it keeps the operand's dimensions in
// order, its last two dimensions last, and inserts dimensions of size 1
// anywhere before them and at most one dimension of any size, the group, right
// before them (so that query head bh reads KV head bh / group).
std::optional<int64_t> KvGroupOfBroadcast(const HloInstruction* broadcast) {
  int64_t rank = Rank(broadcast);
  absl::Span<const int64_t> kept = broadcast->dimensions();
  int64_t kept_rank = static_cast<int64_t>(kept.size());
  if (rank < 3 || kept_rank < 2 || !HasDefaultLayout(broadcast->shape())) {
    return std::nullopt;
  }
  for (int64_t i = 1; i < kept_rank; ++i) {
    if (kept[i] <= kept[i - 1]) return std::nullopt;
  }
  if (kept[kept_rank - 2] != rank - 2 || kept[kept_rank - 1] != rank - 1) {
    return std::nullopt;
  }
  int64_t group = 1;
  for (int64_t i = 0; i < rank - 2; ++i) {
    if (absl::c_linear_search(kept, i)) continue;
    if (i == rank - 3) {
      group = Dim(broadcast, i);
    } else if (Dim(broadcast, i) != 1) {
      return std::nullopt;
    }
  }
  return group;
}

// Whether `instr` is a transpose of its last two dimensions.
bool TransposesLastTwo(const HloInstruction* instr) {
  if (instr->opcode() != HloOpcode::kTranspose) return false;
  int64_t rank = Rank(instr);
  if (rank < 2) return false;
  for (int64_t i = 0; i < rank - 2; ++i) {
    if (instr->dimensions(i) != i) return false;
  }
  return instr->dimensions(rank - 2) == rank - 1 &&
         instr->dimensions(rank - 1) == rank - 2;
}

// The source of a K or V operand of the dots, [b..., kv_len, head_dim]
// row-major: through bitcasts, at most one broadcast that repeats each KV head
// for its query heads (sets `group`) and, for an operand that the dot reads
// transposed ([b..., head_dim, kv_len]), exactly one transpose of the last two
// dimensions, in either order.
absl::StatusOr<HloInstruction*> KvSource(HloInstruction* operand,
                                         bool transposed, int64_t& group) {
  HloInstruction* instr = SkipBitcasts(operand);
  group = 1;
  bool broadcast_seen = false;
  bool transpose_needed = transposed;
  while (true) {
    if (instr->opcode() == HloOpcode::kBroadcast && !broadcast_seen) {
      std::optional<int64_t> g = KvGroupOfBroadcast(instr);
      if (!g.has_value()) {
        return Reject("K/V broadcast is not a repeat of KV heads");
      }
      group = *g;
      broadcast_seen = true;
      instr = SkipBitcasts(instr->mutable_operand(0));
      continue;
    }
    if (transpose_needed && TransposesLastTwo(instr)) {
      if (!HasDefaultLayout(instr->shape())) {
        return Reject("K transpose layout");
      }
      transpose_needed = false;
      instr = SkipBitcasts(instr->mutable_operand(0));
      continue;
    }
    break;
  }
  if (transpose_needed) {
    return Reject("K is read transposed without a transpose");
  }
  if (!HasDefaultLayout(instr->shape())) return Reject("K/V layout");
  return instr;
}
"""

DOT1_OLD = """  // First dot: q [b..., q, d] x K [b..., kv, d] -> [b..., q, kv].
  ABSL_RETURN_IF_ERROR(CheckBatchedDot(dot1, /*rhs_contracting=*/rank - 1));
"""

DOT1_NEW = """  // First dot: q [b..., q, d] x K -> [b..., q, kv], K read as [b..., kv, d]
  // (contracting its last dimension) or transposed, as [b..., d, kv]
  // (contracting dimension rank - 2), where the frontend's K^T is still there.
  if (Rank(dot1) != rank) return Reject("dot ranks differ");
  const DotDimensionNumbers& dnums1 = dot1->dot_dimension_numbers();
  const bool k_transposed = dnums1.rhs_contracting_dimensions_size() == 1 &&
                            dnums1.rhs_contracting_dimensions(0) == rank - 2;
  ABSL_RETURN_IF_ERROR(CheckBatchedDot(
      dot1, /*rhs_contracting=*/k_transposed ? rank - 2 : rank - 1));
"""

SRC_OLD = """  ABSL_ASSIGN_OR_RETURN(match.k, KvSource(dot1->mutable_operand(1), k_group));
  ABSL_ASSIGN_OR_RETURN(match.v, KvSource(dot->mutable_operand(1), v_group));
"""

SRC_NEW = """  ABSL_ASSIGN_OR_RETURN(
      match.k,
      KvSource(dot1->mutable_operand(1), /*transposed=*/k_transposed, k_group));
  ABSL_ASSIGN_OR_RETURN(
      match.v,
      KvSource(dot->mutable_operand(1), /*transposed=*/false, v_group));
"""

# The two forms of the dumps at the pass (s6_dev/deviceless_attempt2/dump_*), and a group-major repeat.
TEST_ANCHOR = """// The option that turns the pass off defaults to the proto default: a"""

TEST_NEW = r'''// Builds a variant of kAttention; every replaced text must occur once.
std::string AttentionVariant(
    std::initializer_list<std::pair<absl::string_view, absl::string_view>>
        replacements) {
  std::string text(kAttention);
  for (const auto& [from, to] : replacements) {
    if (absl::StrReplaceAll({{from, to}}, &text) != 1) {
      ADD_FAILURE() << "not replaced exactly once: " << from;
    }
  }
  return text;
}

constexpr absl::string_view kGroupedKv = R"(
  k = f16[2,8,1024,64]{3,2,1,0} parameter(1)
  k.b = f16[2,8,4,1024,64]{4,3,2,1,0} broadcast(k), dimensions={0,1,3,4}
  k.r = f16[64,1024,64]{2,1,0} bitcast(k.b)
  s = f16[64,1024,1024]{2,1,0} dot(qs.r, k.r), lhs_batch_dims={0}, lhs_contracting_dims={2}, rhs_batch_dims={0}, rhs_contracting_dims={2})";

constexpr absl::string_view kGroupedV = R"(
  v = f16[2,8,1024,64]{3,2,1,0} parameter(2)
  v.b = f16[2,8,4,1024,64]{4,3,2,1,0} broadcast(v), dimensions={0,1,3,4}
  v.r = f16[64,1024,64]{2,1,0} bitcast(v.b))";

// Without grouped queries the frontend's K^T stays a transpose of K's last two
// dimensions and the first dot contracts dimension 1 (f16 4x32x32x2048x64 at
// the pass).
TEST_F(FusedAttentionRewriterTest, FusesAttentionWithoutGroupedQueries) {
  std::string text = AttentionVariant(
      {{kGroupedKv, R"(
  k = f16[2,32,1024,64]{3,2,1,0} parameter(1)
  k.t = f16[2,32,64,1024]{3,2,1,0} transpose(k), dimensions={0,1,3,2}
  k.r = f16[64,64,1024]{2,1,0} bitcast(k.t)
  s = f16[64,1024,1024]{2,1,0} dot(qs.r, k.r), lhs_batch_dims={0}, lhs_contracting_dims={2}, rhs_batch_dims={0}, rhs_contracting_dims={1})"},
       {kGroupedV, R"(
  v = f16[2,32,1024,64]{3,2,1,0} parameter(2)
  v.r = f16[64,1024,64]{2,1,0} bitcast(v))"}});
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(text));
  FusedAttentionRewriter pass(TestGpuDeviceInfo::A100SXMDeviceInfo());
  ASSERT_THAT(pass.Run(module.get()), IsOkAndHolds(true));
  const HloInstruction* fusion =
      module->entry_computation()->root_instruction()->operand(0);
  ASSERT_EQ(fusion->opcode(), HloOpcode::kFusion);
  EXPECT_EQ(fusion->operand(1)->name(), "k");
  ASSERT_OK_AND_ASSIGN(
      FusedAttentionMatch match,
      MatchFusedAttention(
          Cast<HloFusionInstruction>(fusion)->fused_expression_root()));
  EXPECT_EQ(match.spec.group, 1);
  EXPECT_EQ(match.spec.batch_heads, 64);
  EXPECT_EQ(match.k->opcode(), HloOpcode::kParameter);
}

// With batch 1 the transpose of K stays below the grouped-query broadcast,
// which also re-inserts the batch dimension (f16 1x32x8x1000x64 at the pass).
TEST_F(FusedAttentionRewriterTest, FusesGroupedQueriesWithKTransposedFirst) {
  std::string text = AttentionVariant(
      {{"masked.b = pred[64,1024,1024]", "masked.b = pred[32,1024,1024]"},
       {"ninf.b = f32[64,1024,1024]", "ninf.b = f32[32,1024,1024]"},
       {"q = f16[2,32,1024,64]{3,2,1,0} parameter(0)",
        "q = f16[1,32,1024,64]{3,2,1,0} parameter(0)"},
       {"scale.b = f16[2,32,1024,64]", "scale.b = f16[1,32,1024,64]"},
       {"qs = f16[2,32,1024,64]", "qs = f16[1,32,1024,64]"},
       {"qs.r = f16[64,1024,64]", "qs.r = f16[32,1024,64]"},
       {kGroupedKv, R"(
  k = f16[1,8,1024,64]{3,2,1,0} parameter(1)
  k.r3 = f16[8,1024,64]{2,1,0} bitcast(k)
  k.t = f16[8,64,1024]{2,1,0} transpose(k.r3), dimensions={0,2,1}
  k.b = f16[1,8,4,64,1024]{4,3,2,1,0} broadcast(k.t), dimensions={1,3,4}
  k.r = f16[32,64,1024]{2,1,0} bitcast(k.b)
  s = f16[32,1024,1024]{2,1,0} dot(qs.r, k.r), lhs_batch_dims={0}, lhs_contracting_dims={2}, rhs_batch_dims={0}, rhs_contracting_dims={1})"},
       {"s.f = f32[64,1024,1024]", "s.f = f32[32,1024,1024]"},
       {"s.m = f32[64,1024,1024]", "s.m = f32[32,1024,1024]"},
       {"s.m4 = f32[2,32,1024,1024]", "s.m4 = f32[1,32,1024,1024]"},
       {"mx = f32[64,1024]", "mx = f32[32,1024]"},
       {"mx.r = f32[2,32,1024]", "mx.r = f32[1,32,1024]"},
       {"mx.b = f32[2,32,1024,1024]", "mx.b = f32[1,32,1024,1024]"},
       {"d = f32[2,32,1024,1024]", "d = f32[1,32,1024,1024]"},
       {"ex = f32[2,32,1024,1024]", "ex = f32[1,32,1024,1024]"},
       {"sm = f32[2,32,1024]", "sm = f32[1,32,1024]"},
       {"sm.b = f32[2,32,1024,1024]", "sm.b = f32[1,32,1024,1024]"},
       {"p = f32[2,32,1024,1024]", "p = f32[1,32,1024,1024]"},
       {"p.h = f16[2,32,1024,1024]", "p.h = f16[1,32,1024,1024]"},
       {"p.r = f16[64,1024,1024]", "p.r = f16[32,1024,1024]"},
       {kGroupedV, R"(
  v = f16[1,8,1024,64]{3,2,1,0} parameter(2)
  v.r3 = f16[8,1024,64]{2,1,0} bitcast(v)
  v.b = f16[1,8,4,1024,64]{4,3,2,1,0} broadcast(v.r3), dimensions={1,3,4}
  v.r = f16[32,1024,64]{2,1,0} bitcast(v.b))"},
       {"o = f16[64,1024,64]", "o = f16[32,1024,64]"},
       {"ROOT o.r = f16[2,32,1024,64]", "ROOT o.r = f16[1,32,1024,64]"}});
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(text));
  FusedAttentionRewriter pass(TestGpuDeviceInfo::A100SXMDeviceInfo());
  ASSERT_THAT(pass.Run(module.get()), IsOkAndHolds(true));
  const HloInstruction* fusion =
      module->entry_computation()->root_instruction()->operand(0);
  ASSERT_EQ(fusion->opcode(), HloOpcode::kFusion);
  ASSERT_OK_AND_ASSIGN(
      FusedAttentionMatch match,
      MatchFusedAttention(
          Cast<HloFusionInstruction>(fusion)->fused_expression_root()));
  EXPECT_EQ(match.spec.group, 4);
  EXPECT_EQ(match.spec.batch_heads, 32);
}

// A broadcast that repeats the KV heads group-major (query head bh reads KV
// head bh % 8, not bh / 4) is not the grouped-query form the kernel reads.
TEST_F(FusedAttentionRewriterTest, LeavesKvHeadsRepeatedGroupMajor) {
  std::string text = AttentionVariant(
      {{"k.b = f16[2,8,4,1024,64]{4,3,2,1,0} broadcast(k), dimensions={0,1,3,4}",
        "k.b = f16[2,4,8,1024,64]{4,3,2,1,0} broadcast(k), dimensions={0,2,3,4}"},
       {"v.b = f16[2,8,4,1024,64]{4,3,2,1,0} broadcast(v), dimensions={0,1,3,4}",
        "v.b = f16[2,4,8,1024,64]{4,3,2,1,0} broadcast(v), dimensions={0,2,3,4}"}});
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(text));
  FusedAttentionRewriter pass(TestGpuDeviceInfo::A100SXMDeviceInfo());
  EXPECT_THAT(pass.Run(module.get()), IsOkAndHolds(false));
}

// The option that turns the pass off defaults to the proto default: a'''

INC_OLD = '#include <string>\n\n#include <gmock/gmock.h>'
INC_NEW = '#include <initializer_list>\n#include <string>\n#include <utility>\n\n#include <gmock/gmock.h>'

CC_INC_OLD = '#include "absl/status/statusor.h"\n'
CC_INC_NEW = '#include "absl/status/statusor.h"\n#include "absl/types/span.h"\n'


def edited(path, pairs):
    """The new text of `path`; exits before anything is written if an old text does not occur exactly once."""
    with open(path) as f:
        text = f.read()
    for old, new in pairs:
        n = text.count(old)
        if n != 1:
            sys.exit(f"{path}: expected once, found {n} times (nothing written):\n{old[:300]}")
        text = text.replace(old, new)
    return text


def main():
    with open(CC) as f:
        cc = f.read()
    pairs = [(BITCAST_OLD, BITCAST_NEW), (KV_OLD, KV_NEW), (DOT1_OLD, DOT1_NEW), (SRC_OLD, SRC_NEW)]
    if '#include "absl/types/span.h"' not in cc:
        pairs.append((CC_INC_OLD, CC_INC_NEW))
    if "absl/algorithm/container.h" not in cc:
        sys.exit(f"{CC}: absl/algorithm/container.h is not included (absl::c_linear_search); nothing written")
    new = {CC: edited(CC, pairs), TEST: edited(TEST, [(TEST_ANCHOR, TEST_NEW), (INC_OLD, INC_NEW)])}
    for path, text in new.items():
        with open(path, "w") as f:
            f.write(text)
        print("edited:", path)


if __name__ == "__main__":
    main()
