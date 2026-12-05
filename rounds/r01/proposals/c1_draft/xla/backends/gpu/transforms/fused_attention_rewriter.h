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

#ifndef XLA_BACKENDS_GPU_TRANSFORMS_FUSED_ATTENTION_REWRITER_H_
#define XLA_BACKENDS_GPU_TRANSFORMS_FUSED_ATTENTION_REWRITER_H_

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"
#include "xla/stream_executor/device_description.h"

namespace xla::gpu {

// Wraps every attention that MatchFusedAttention recognizes (a dot whose
// result, through a chain of elementwise ops with scalar constants and an
// optional row/column mask, feeds only a softmax over its key dimension whose
// result, converted to the 16-bit input type, is only the left operand of a
// second dot over that dimension) in one kCustom fusion of kind
// kTritonFusedAttentionFusionKind, when ChooseFusedAttentionTiling finds a
// tiling for the device. The fusion's computation is the original attention;
// its block-level fusion config holds the tiling (output tile
// [1, ..., block_q, padded head size], warps, stages). The Triton fusion
// emitter generates one FlashAttention-style kernel for it, so the score and
// probability matrices are never materialized.
//
// Runs after layout assignment (the kernel addresses q, k, v and the output
// in their row-major layouts) and before GemmFusion and the GEMM rewriters,
// which would otherwise claim the two dots.
class FusedAttentionRewriter : public HloModulePass {
 public:
  explicit FusedAttentionRewriter(const se::DeviceDescription& device_info)
      : device_info_(device_info) {}

  absl::string_view name() const override {
    return "fused-attention-rewriter";
  }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  se::DeviceDescription device_info_;
};

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_TRANSFORMS_FUSED_ATTENTION_REWRITER_H_
