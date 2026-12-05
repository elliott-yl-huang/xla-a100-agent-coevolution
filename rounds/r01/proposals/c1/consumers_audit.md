# Proposal c1: who consumes a generic Triton fusion with two outputs

Design-time audit, 2026-11-25, of the XLA v1 tree (`openxla/xla@97b8433b`). "Read" means I read the code at the cited lines; it does not mean the path has run. What has not been read is listed at the end and is covered by the test plan (`test_plan.md`).

| Consumer | What it does with a multi-output generic Triton fusion | State at v1 | Source read |
|---|---|---|---|
| HLO verifier | A fusion with a tuple root and `get-tuple-element` users is ordinary HLO (every multi-output loop fusion is one) | No change needed | multi-output fusions built by `HloInstruction::MergeFusionInstructionIntoMultiOutput`, `xla/hlo/ir/hlo_instructions.cc:3050-3160` |
| `multi_output_fusion`, existing paths | `IsFusibleAsMultiOutputFusionRoot` keeps refusing custom fusions, so the merged fusion is not merged again by the loop-fusion paths, and a custom producer is still never fused into its consumer | Unchanged | `xla/service/gpu/gpu_fusible.cc:920-937`; existing tests `SiblingFusionOfTritonGemmConsumers`, `NoProducerConsumerFusionOfCustomFusion` |
| Triton support check | `IsTritonSupportedComputation` accepts a `tuple` at the fusion root | No change needed | `xla/backends/gpu/codegen/triton/support.cc:1185-1211` |
| Tiling space | `TilingSpace::Create` refuses several roots unless the fusion is index-wise variadic, or the roots have one shape **and** the experimental flag is set; with one shape it gives all roots the first root's dimensions | **Changed:** same-shape roots of a generic Triton fusion (backend kind `__triton`) are admitted without the flag; every other fusion kind as at v1 | `xla/codegen/tiling/tiling_space.cc:605-634, 655-666` |
| Tile sizes from the block-level configuration | `GetParallelTileSizes` returns "Only single-result fusions are supported" for several outputs unless its caller passes the flag's value; then it requires identical tile sizes for all outputs | **Changed:** a tiling space with several roots and no per-output tiles shares one tiling whatever the caller passes | `xla/codegen/xtile/tiling_from_block_parameters.cc:47-101` |
| Cost model | `EstimateRunTimeForTiledHloComputationImpl` counts each operand tile read once and sums the written bytes over all roots | No change needed | `xla/service/gpu/model/gpu_indexing_performance_model.cc:786-960` (`bytes_written` at 905-909) |
| Tiling search | `TryFindBestTilingForFusionAsync` builds the tiling space, evaluates candidate tilings, rejects those over the register limit or against Triton's constraints; returns one `output_tile_sizes` entry per root | No change needed beyond the tiling-space gate | same file, 1265-1345, 1633-1705; `BlockLevelParametersForTiling` 1046-1086 |
| Launch configuration | `TritonFusion::GetLaunchConfig` requires one output tile entry per fusion root (`CHECK_EQ`) and the same number of tiles for every root | Satisfied by construction: the configuration is written from the search on the merged fusion, never copied from a single-output fusion. Nothing asks for the launch configuration between the merge and the new configuration | `xla/backends/gpu/codegen/triton/fusion.cc:368-399` |
| Emitter | `EmitTiledComputation` returns one value per root and the caller stores each into its own output buffer (`InsertTileOp` per root) | No change needed | `xla/codegen/xtile/codegen/fusion_emitter.cc:3122-3145` |
| Configuration assigner (autotuner) | Leaves generic Triton fusions with their cost-model configuration when `xla_gpu_fusion_autotune_top_k_configs` is 1 (the default); with more, `BlockLevelEmitterBackend` searches the top-k tilings of the fusion, which goes through the tiling space above | No change needed | `xla/backends/gpu/transforms/config_assigner_pass.cc:193-211`; `xla/backends/gpu/autotuner/block_level_emitter.cc:140-190, 262-292` |
| CSE after the pass | `ConfigAwareCSE` rebuilds the tiling space of generic Triton fusions that carry more than one sequential tile size, before and after CSE | Works through the tiling-space gate. The pass deduplicates the merged body itself before the configuration is computed, so this CSE finds nothing left in it | `xla/backends/gpu/transforms/config_aware_cse.cc:43-120`; `xla/service/gpu/fusion_pipeline.cc:96-118` |
| Buffer assignment | `GpuAliasInfo::MayAlias` → `FusionCanShareBufferHint`: an operand may share a buffer with an output only if every instruction between them is elementwise on that operand; for multi-output fusions the other roots reached from the operand must be elementwise too | Existing multi-output rules apply. In the fam20 fusions each operand reaches the outputs through a reduction, so no buffer is shared | `xla/service/gpu/alias_info.cc:180-335` |
| Priority fusion | Runs before this pass; never sees the merged fusion | Not affected | `xla/service/gpu/fusion_pipeline.cc:96-118` |
| Serialized executable | The kernel is emitted through the existing Triton fusion path and launched by the existing kernel thunk | No proto change | `xla/backends/gpu/codegen/triton/fusion.cc:300-355` |
| Other construction sites of the pass | Only `fusion_pipeline.cc:113`; tests construct it with three arguments, which still compiles and behaves as at v1 (no MLIR context, no Triton sibling fusion) | Checked by grep over the tree | — |

## Paths that use the experimental flag's value and what the change means for them

`xla_gpu_experimental_enable_same_shape_multi_output_fusion` stays false by default and keeps all its meanings (it still sends same-shape multi-output **loop** fusions to the block-level emitter, `block_level_emitter.cc:274-292`, `gpu_default_backend_policy.cc:139-146`). The change makes two of the places that read it independent of it for generic Triton fusions only. A loop or input fusion with several roots, and a custom fusion of another kind (v1's tests hold sort, dynamic-slice, tensor-IR and phased-block-cluster fusions with several same-shape roots), is treated by the tiling space exactly as at v1.

`xla_gpu_unsupported_enable_triton_multi_output_fusion` (default false): its producer-consumer fusions are generic Triton fusions with several roots, so with that flag on, and outputs of one shape, they would now be tiled where v1 reports "TilingSpace does not support fusions with multiple roots". Default behaviour is not affected.

## Not read at design time

- The lowering below `InsertTileOp` (Triton IR → LLVM → PTX) for two stores per tile.
- Kernel-argument and thunk emission for a Triton fusion with two outputs.
- `TritonFusionNumericsVerifier` (only with `xla_gpu_verify_triton_fusion_numerics`), `GpuCostModelStatsCollection` (only with `xla_gpu_collect_cost_model_stats`).

The first two are exercised by the deviceless compile to PTX and by the oracle checks on the A100 in `test_plan.md`.
