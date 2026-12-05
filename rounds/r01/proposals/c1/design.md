# Proposal c1: sibling multi-output fusion of generic Triton fusions

Round r01, gap `r01-g1` (`rounds/r01/diagnosis.md`). Written for the design review (S5). XLA v1 = `openxla/xla@97b8433b`; source paths are relative to that tree.

## 1. The rule

Two generic Triton fusions (fusion kind `kCustom`, backend kind `__triton`) that
1. are users of the same instruction (a common operand that is not an effective scalar),
2. each have one output, and the two outputs have the same shape and layout (element types may differ),
3. are not connected (neither reaches the other), contain no scan, and together stay inside the kernel parameter limit,

become **one Triton fusion with two outputs**, if
4. the cost model finds a tiling for the two-output fusion, and
5. its estimated run time is not above the sum of the two fusions' estimates.

The common operand is then read once, and the instructions the two fusions have in common are computed once (a CSE on the merged body removes the copies that priority fusion made).

This is the rule `multi_output_fusion` already applies to loop and input fusions ("Fusion of sibling ops reduces memory bandwidth requirements, because common input parameters have to be read only once", `xla/backends/gpu/transforms/multi_output_fusion.h:73-74`), extended to the fusion kind the softmax and other normalization patterns end up in.

## 2. Necessity: what exists and why it does not do this

| Existing construct | What it does on fam20 | Evidence |
|---|---|---|
| `multi_output_fusion`, sibling fusion | Skips both fusions: `IsFusibleAsMultiOutputFusionRoot` refuses custom fusions (`xla/service/gpu/gpu_fusible.cc:920-937`) | `inspect/fam20/xla.md` §3 |
| `xla_gpu_unsupported_enable_triton_multi_output_fusion` | Producer-consumer fallback inside priority fusion, reached only when a producer cannot be fused into all users (`priority_fusion.cc:786-808`). Here it can, so the softmax is copied instead | deviceless run `v1_s*_mof_flags`: program identical to the default, all four shapes (`inspect/experiments/deviceless_v1/`) |
| `xla_gpu_experimental_enable_same_shape_multi_output_fusion` | Lets the block-level emitter tile and emit a fusion with several outputs of one shape, and sends same-shape multi-output **loop** fusions to it. No pass builds such a fusion from Triton fusions | same run; `xla/codegen/tiling/tiling_space.cc:605-634, 655-666` |
| Switching `triton-softmax-rewriter` off | 8 kernels instead of 7; the logits are read four times | deviceless run `v1_s*_no_softmax_rewriter`; timing in `diagnosis.md` §5 |
| Priority fusion not copying the softmax (optimization barrier in the module) | Computes the softmax once but writes p as an f32 S x S tensor: 0.925, 0.975, 1.022, 0.867 x against v1 at S = 139, 199, 571, 2048 | experiment `p_once_barrier`, `diagnosis.md` §5 |
| `xla_gpu_fusion_autotune_top_k_configs=8` | Measures the tile shapes of the two fusions: 1.03 to 1.27 x. A different decision (tuning opportunity T1); the fusions stay two and the logits are still read twice | experiment `topk8`, `tuning_opportunities.md` |

No new opcode, fusion kind, `backend_config` field or debug option is added. The change widens one predicate at the existing decision point (sibling fusion in `multi_output_fusion`) and lets the existing same-shape tiling apply to the fusions that this pass builds.

## 3. The change

| File | Change | Lines added (draft patch, 546 added and 15 removed in 8 files) |
|---|---|---|
| `xla/backends/gpu/transforms/multi_output_fusion.{h,cc}` | New step `FuseTritonSiblings` after `FuseSiblings`; the pass takes the MLIR context (and context pool) it needs for the tiling search; without one it behaves as before | 299 |
| `xla/service/gpu/fusion_pipeline.cc` | Passes the MLIR context to the pass | 3 |
| `xla/codegen/tiling/tiling_space.cc`, `xla/codegen/tiling/BUILD` | `TilingSpace::Create` admits several same-shape roots when they are the roots of a generic Triton fusion (backend kind `__triton`), not only under the experimental flag. Other custom fusions with several roots (sort, dynamic-slice, phased-block-cluster fusions) are treated as at v1 | 37 + 1 |
| `xla/codegen/xtile/tiling_from_block_parameters.cc` | A tiling space with several roots and no per-output tiles shares one tiling, whatever the caller's flag value | 7 |
| `xla/backends/gpu/transforms/multi_output_fusion_test.cc`, `BUILD` | Five unit tests, dependencies | 198 + 16 |

How the pass decides, for a pair of candidates under one parent:
1. Legality (rule items 1 to 3), from the HLO alone.
2. Copies of the two fusions are fused in a scratch module, the merged body is deduplicated (`HloCSE::RunOnComputation`), and the cost model searches its best tiling (`GpuPerformanceModelWithIndexingAnalysis::TryFindBestTilingForFusionAsync`, the search priority fusion and the softmax rewriter use). The real module is untouched until this has succeeded.
3. The estimate of that tiling is compared with the two fusions' own estimates (`EstimateRunTimeForTriton`). Any failure to tile or to estimate means "do not fuse", never a failed compilation.
4. Only then the real fusions are merged (`MergeFusionInstructionIntoMultiOutput`, the routine the pass already uses), deduplicated and given the block-level configuration of the same search.

The decision is visible in the optimized HLO: one `fusion` with a tuple shape, kind `__triton`, two `output_tiles` entries, and `get-tuple-element` users.

## 4. Semantic contract

- **Values:** unchanged. The merged fusion holds exactly the instructions of the two fusions; identical subexpressions are merged, which does not change any value. Each output keeps its element type and its conversion (`ds` and `ph` are both converted from the same f32 softmax, as in the module XLA receives).
- **Order of floating-point operations:** inside one fusion the Triton emitter decides the order of a row reduction from the tile shape. The merged fusion may get another tile shape than either fusion had, so a reduction's association order may change. That is the freedom XLA already uses for every Triton fusion and every tile choice; results stay within the reductions' usual rounding differences and are checked against the float64 oracle.
- **Effects and aliasing:** none added. The outputs are two buffers; whether an operand buffer may be shared with an output is still decided by `GpuAliasInfo::MayAlias` → `FusionCanShareBufferHint` (`xla/service/gpu/alias_info.cc`), whose multi-output rules already exist. For the fam20 fusions every path from an operand to an output passes a reduction, so nothing is shared.
- **Shapes:** static shapes only (as for every Triton fusion). Outputs must be equal in dimensions and layout; scalars and zero-element arrays are not treated specially because the tiling search decides whether a tiling exists.
- **Failure behaviour:** not tilable, not estimable or estimated slower → the two fusions stay as they are (the v1 program). A compile error can only come from the invariant check after the real merge (the tiling found on the copies must be found again on the identical real fusion).
- **Determinism:** candidates are taken in the order of the parent's user list; the scratch module's hash map is only looked up, never iterated.

## 5. Target and lowering

- No device gate is added and none is needed: the change only merges fusions that already are generic Triton fusions, which XLA creates only for devices its Triton emitter supports (`CheckAtLeastAmpere` in `xla/backends/gpu/codegen/triton/xtile_compiler.cc`). The A100 (compute capability 8.0) is one.
- Consumers of a multi-output generic Triton fusion, and their state at v1:
  see `consumers_audit.md`.
- **Serialized artifacts:** no change to `GpuExecutableProto`, `ThunkProto`, custom-call targets or runtime-read `DebugOptions`. The kernel is launched by the existing kernel thunk with one more output argument.
- **Autotuning:** not changed. No backend, table, search space or cost-model constant is touched; the merged fusion gets the cost model's first tiling, as every generic Triton fusion does at v1. Its fingerprint differs from the two it replaces, but generic Triton fusions are not autotuned at the default `xla_gpu_fusion_autotune_top_k_configs=1`, so no cache entry is involved. `changes_autotuning` is false.

## 6. Predicted reach

- Changes: every fam20 workload (training shapes S = 139, 199, 571, 2048 and the scaled kind; the 6 round-evaluation shapes are of the same family and are expected to change): the two `__triton` fusions become one, 7 kernels become 6.
- Must not change: every fam01 workload (a GEMM alone; no generic Triton fusion). Checked by program identity.
- Counterexample inside the rule: the smallest shape (1x8x139x139), where XLA already beats the expert and each kernel takes 8 to 11 µs. The rule fires; the predicted gain is one kernel launch less. It must not be slower.
- Outside this round: any module in which fusion leaves two Triton fusions on one operand with outputs of one shape, for example a softmax whose result feeds two consumers, or a normalization read by two branches. Which later families or models contain this is not known; the gate's cumulative and model suites will show (program identity per workload).
- M3: one family, so the reach bar has to be met through 5 of fam20's 6 round-evaluation shapes.

## 7. What it costs

- About 345 lines of compiler source in 5 files and about 200 lines of tests (draft patch: 546 lines added, 15 removed, 8 files); the pass now links the indexing performance model, which priority fusion already links.
- Compile time: for each pair of sibling Triton fusions that passes the legality checks, two tiling searches (on the copies, then on the real fusion) and two estimates. No extra kernels are compiled or run on the device.
- Other GPUs: same behaviour wherever generic Triton fusions exist (NVIDIA Ampere and later, and the other targets of the block-level emitter). The tiling search and the cost model are the device-specific parts and are unchanged.

## 8. Risks

0. **The merged fusion's tile.** It is the cost model's first choice, and for these memory-bound fusions the model gives every candidate the same time (gap r01-g2), so the tile is a tie-break. At default options the merged kernel can therefore be well or badly tiled, as v1's two kernels are. S6 measures the candidate at default options (what the gate judges) and also with `xla_gpu_fusion_autotune_top_k_configs=8` against v1 with the same option, which shows the fusion's own effect.

1. The same-shape multi-output path of the block-level emitter is experimental upstream. The change makes it the default for the fusions this pass builds. Mitigation: unit tests of the pass; the deviceless compile of all fam20 shapes to PTX before any GPU time; oracle checks on every training workload, normal and scaled; the cumulative and model suites in the gate.
2. The cost model may prefer a merged tiling that is slower on the device than two separately tiled kernels. The guard compares estimates, not measurements. Mitigation: the gate measures every changed workload; M5 flags a slowdown per workload.
3. The merged kernel needs more registers per thread (two outputs, one more input). The tiling search already rejects tilings beyond the register limit; a smaller tile may be chosen.
