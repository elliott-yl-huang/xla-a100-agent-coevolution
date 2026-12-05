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

#include <cstdint>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/codegen/triton/fused_attention.h"
#include "xla/codegen/xtile/block_level_parameters.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/service/gpu/backend_configs.pb.h"
#include "xla/service/gpu/ir_emission_utils.h"

namespace xla::gpu {
namespace {

absl::Status Fuse(const FusedAttentionMatch& match,
                  const FusedAttentionTiling& tiling) {
  HloComputation* parent = match.root->parent();
  HloModule* module = parent->parent();
  HloComputation::Builder builder("fused_attention_computation");
  absl::flat_hash_map<const HloInstruction*, HloInstruction*> old_to_new;
  std::vector<HloInstruction*> operands = {match.q, match.k, match.v};
  const char* names[] = {"q", "k", "v"};
  for (int64_t i = 0; i < 3; ++i) {
    old_to_new[operands[i]] = builder.AddInstruction(
        HloInstruction::CreateParameter(i, operands[i]->shape(), names[i]));
  }
  // `instructions` is a post order of the pattern ending at the root.
  for (HloInstruction* instr : match.instructions) {
    std::vector<HloInstruction*> new_operands;
    new_operands.reserve(instr->operand_count());
    for (const HloInstruction* operand : instr->operands()) {
      new_operands.push_back(old_to_new.at(operand));
    }
    old_to_new[instr] = builder.AddInstruction(
        instr->CloneWithNewOperands(instr->shape(), new_operands));
  }
  HloComputation* computation = module->AddComputationAndUnifyNamesAndIds(
      builder.Build(old_to_new.at(match.root)), /*is_entry=*/false);
  HloInstruction* fusion = parent->AddInstruction(HloInstruction::CreateFusion(
      match.root->shape(), HloInstruction::FusionKind::kCustom, operands,
      computation));
  module->SetAndUniquifyInstrName(fusion, "fused_attention");

  BlockLevelParameters params;
  std::vector<int64_t> tile(match.root->shape().dimensions().size() - 2, 1);
  tile.push_back(tiling.block_q);
  tile.push_back(tiling.head_dim_padded);
  params.output_tile_sizes = {tile};
  params.num_warps = tiling.num_warps;
  params.num_ctas = 1;
  params.num_stages = tiling.num_stages;
  ABSL_ASSIGN_OR_RETURN(GpuBackendConfig gpu_config,
                        fusion->backend_config<GpuBackendConfig>());
  FusionBackendConfig& fusion_config =
      *gpu_config.mutable_fusion_backend_config();
  fusion_config.set_kind(kTritonFusedAttentionFusionKind);
  *fusion_config.mutable_block_level_fusion_config() =
      params.ToBlockLevelFusionConfig();
  ABSL_RETURN_IF_ERROR(fusion->set_backend_config(gpu_config));
  return parent->ReplaceInstruction(match.root, fusion);
}

}  // namespace

absl::StatusOr<bool> FusedAttentionRewriter::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;
  for (HloComputation* computation :
       module->MakeNonfusionComputations(execution_threads)) {
    // A rewrite removes only instructions that come before its root in this
    // post order, so the dots not visited yet stay valid.
    std::vector<HloInstruction*> dots;
    for (HloInstruction* instr : computation->MakeInstructionPostOrder()) {
      if (instr->opcode() == HloOpcode::kDot) dots.push_back(instr);
    }
    absl::flat_hash_set<const HloInstruction*> removed;
    for (HloInstruction* dot : dots) {
      if (removed.contains(dot)) continue;
      absl::StatusOr<FusedAttentionMatch> match = MatchFusedAttention(dot);
      if (!match.ok()) {
        VLOG(5) << dot->name() << ": " << match.status().message();
        continue;
      }
      absl::StatusOr<FusedAttentionTiling> tiling =
          ChooseFusedAttentionTiling(match->spec, device_info_);
      if (!tiling.ok()) {
        VLOG(3) << dot->name() << " (" << match->spec.ToString()
                << "): not fused: " << tiling.status().message();
        continue;
      }
      VLOG(2) << dot->name() << ": fused attention " << match->spec.ToString()
              << " block_q=" << tiling->block_q
              << " block_kv=" << tiling->block_kv
              << " warps=" << tiling->num_warps
              << " stages=" << tiling->num_stages;
      for (const HloInstruction* instr : match->instructions) {
        removed.insert(instr);
      }
      ABSL_RETURN_IF_ERROR(Fuse(*match, *tiling));
      changed = true;
    }
  }
  return changed;
}

}  // namespace xla::gpu
