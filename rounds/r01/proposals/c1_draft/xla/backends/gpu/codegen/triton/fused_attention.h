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

#ifndef XLA_BACKENDS_GPU_CODEGEN_TRITON_FUSED_ATTENTION_H_
#define XLA_BACKENDS_GPU_CODEGEN_TRITON_FUSED_ATTENTION_H_

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/stream_executor/device_description.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {

// Fused attention: one Triton kernel for
//
//   o = convert(softmax(mask(f(dot(g(q), k)))), T) . v
//
// as the frontend writes it (dot -> elementwise -> softmax over the key
// dimension -> convert -> dot), in the FlashAttention-2 algorithm: each
// program owns a tile of query rows of one (batch, head), streams K/V tiles,
// keeps the score tile in registers and normalizes with an online softmax, so
// the [q_len, kv_len] score and probability matrices are never written to
// memory. Grouped-query attention (a K/V broadcast over the query heads of a
// KV head) is read in place.
//
// Semantics kept from the unfused program: g (the elementwise ops on q) and f
// (the ops between the first dot and the mask) are applied op by op with the
// program's element types, the score tile is rounded to the first dot's result
// type, the mask and the softmax are computed in f32, and the probabilities
// are rounded to T before the second dot, which accumulates in f32. Changed:
// the softmax is normalized at the end (online softmax), so the probabilities
// are rounded before, not after, their division by the row sum; the reduction
// orders differ, as in any fusion.

// One elementwise op of the query chain or of the score chain.
struct FusedAttentionElementwiseOp {
  enum class Kind { kConvert, kMultiply, kDivide, kAdd, kSubtract, kTanh };
  Kind kind;
  // Result element type of the op.
  PrimitiveType type;
  // Bits of the scalar constant operand of a binary op, in `type`.
  uint64_t constant_bits = 0;
  // True for `c op x` (matters for subtract and divide).
  bool constant_is_lhs = false;
};

// A mask that keeps (row, col) where col <= row + shift, as a select between
// the scores and a scalar constant.
struct FusedAttentionMask {
  int64_t shift = 0;
  // Element type of the select (the scores at that point).
  PrimitiveType type = F32;
  // Bits of the masked value, in `type`.
  uint64_t masked_value_bits = 0;
  // True when the masked value is -inf: masked entries then contribute
  // exactly nothing, so programs can stop at the last tile that holds a kept
  // entry (a causal program stops at the diagonal).
  bool masked_value_is_neg_inf = false;
};

struct FusedAttentionSpec {
  // F16 or BF16: q, k, v and the output.
  PrimitiveType type = PRIMITIVE_TYPE_INVALID;
  // The first dot's result type: `type` (the score tile is rounded to it) or
  // F32.
  PrimitiveType score_type = PRIMITIVE_TYPE_INVALID;
  // Product of the batch dimensions of the dots (batch x query heads).
  int64_t batch_heads = 0;
  // Query heads per KV head: K and V hold batch_heads / group rows.
  int64_t group = 1;
  int64_t q_len = 0;
  int64_t kv_len = 0;
  int64_t head_dim = 0;
  std::vector<FusedAttentionElementwiseOp> q_ops;
  std::vector<FusedAttentionElementwiseOp> score_ops;
  std::optional<FusedAttentionMask> mask;

  std::string ToString() const;
};

struct FusedAttentionMatch {
  FusedAttentionSpec spec;
  // The operands of the fusion, in this order.
  HloInstruction* q = nullptr;
  HloInstruction* k = nullptr;
  HloInstruction* v = nullptr;
  // The second dot: the root of the fusion.
  HloInstruction* root = nullptr;
  // Every instruction between the operands and the root, root included, that
  // has a user outside the pattern only if it is the root.
  std::vector<HloInstruction*> instructions;
};

// Matches the attention whose second dot is `dot`. In a fused computation the
// operands found are its parameters. Returns an error saying why when `dot`
// is not the second dot of a supported attention.
absl::StatusOr<FusedAttentionMatch> MatchFusedAttention(HloInstruction* dot);

struct FusedAttentionTiling {
  // Smallest power of two >= head_dim (and >= 16).
  int64_t head_dim_padded = 0;
  // Query rows per program and key rows per loop iteration.
  int64_t block_q = 0;
  int64_t block_kv = 0;
  int64_t num_warps = 0;
  int64_t num_stages = 0;
};

// Key rows per loop iteration for a padded head size: a function of the padded
// head size only, so that the emitter recomputes the pass's choice.
int64_t FusedAttentionBlockKv(int64_t head_dim_padded);

// Chooses the tiling for `spec` on `device` (CUDA compute capability >= 8.0),
// or returns an error when no tiling fits the device's shared memory or the
// kernel would not have enough programs to fill the device.
absl::StatusOr<FusedAttentionTiling> ChooseFusedAttentionTiling(
    const FusedAttentionSpec& spec, const se::DeviceDescription& device);

// The tiling of an existing fusion, from its block-level parameters.
absl::StatusOr<FusedAttentionTiling> FusedAttentionTilingFromConfig(
    const FusedAttentionSpec& spec, int64_t block_q, int64_t num_warps,
    int64_t num_stages);

// Programs (thread blocks) of the kernel: batch_heads * ceil(q_len / block_q).
int64_t FusedAttentionNumPrograms(const FusedAttentionSpec& spec,
                                  const FusedAttentionTiling& tiling);

// Shared memory the kernel's tiles need with `tiling` (an upper estimate).
int64_t FusedAttentionSharedMemoryBytes(const FusedAttentionSpec& spec,
                                        const FusedAttentionTiling& tiling);

// The Triton IR (TTIR) of the kernel: a module with one tt.func `fn_name`
// whose arguments are pointers to q, k, v and the output, in this order (the
// operands of the fusion, then its result).
std::string FusedAttentionTritonIr(const FusedAttentionSpec& spec,
                                   const FusedAttentionTiling& tiling,
                                   absl::string_view fn_name);

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_CODEGEN_TRITON_FUSED_ATTENTION_H_
