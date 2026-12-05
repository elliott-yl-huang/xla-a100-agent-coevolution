# C1 consumer audit: `__triton_fused_attention` (principle P7, "all consumers updated")

Source audited: `$WORK/xla_a100_v2/src/xla` on Lonestar6, commit 97b8433b (read-only; nothing in XLA was changed).
Paths below are relative to the XLA repo root. Target: A100 (sm_80), default flags unless a row names a flag.

Construct under review: `HloFusionInstruction`, `FusionKind::kCustom`, `fusion_backend_config.kind = "__triton_fused_attention"`,
`block_level_fusion_config` = {1 output tile for the single root, num_warps, num_ctas=1, num_stages}; body = dot -> elementwise ->
softmax (reduce-max, subtract, exp, reduce-sum, divide) -> convert -> dot, plus bitcasts/broadcasts of q, k, v.
Created in `gpu_compiler.cc` "hlo normalization" between `AlgorithmChecker` (line 2097) and the `IsTritonGemmEnabled` block (2099-2105).

Method: grep for every kind constant (`ir_emission_utils.h:112-149`, which in this fork also has `__tensorir`,
`__thread_block_specialized`, `__phased_block_cluster`), literal `"__..."` kinds, `EmitterFusionKind::` uses,
`IsGenericTritonFusion` / `IsTritonFusedComputation` / `IsTritonGemm` / `IsCustomFusion` callers, every `TilingSpace` /
`TiledHloComputation::Tile` / `EstimateRunTimeForTriton` caller, then read each site and the pipeline order
(`gpu_compiler.cc`, `fusion_pipeline.cc`, `nvptx_compiler.cc`). No code compares kinds by prefix (no `StartsWith(kind, "__triton")`),
so the new string matches nothing by accident.

## Consumer table

### A. Dispatch and code generation

| file:line | what the code does with fusion kinds | effect on a `__triton_fused_attention` fusion | action needed |
|---|---|---|---|
| `xla/service/gpu/hlo_fusion_analysis.cc:169-197` (`GetEmitterFusionKind`), fallthrough `:199-257` | Exact compares: `__custom_fusion`->kCustomFusion; `__triton`, `__triton_gemm`, `__triton_nested_gemm_fusion`, `__triton_collective`->kTriton (`:179-183`); cuDNN, TensorIR, TBS. Unknown kinds fall through to hero heuristics. | Unmapped: the root is a dot (the reduces are not roots), so no reduction hero and no transpose -> **kLoop**. The MLIR elemental emitter supports dot (`xla/codegen/emitters/elemental_hlo_to_mlir.cc:530 EmitDotLoop`), so, by code reading (not run), it would **silently compile a per-element loop kernel** that recomputes the softmax row and both dots for every output element. The results would be correct but the kernel very slow, with no error. | **add the kind** to the kTriton list at `:179-183` |
| `xla/backends/gpu/codegen/fusions.cc:107-108` | kTriton -> `TritonFusion(analysis)` | Reached after the mapping above | none |
| `xla/backends/gpu/codegen/triton/fusion.cc:166-195` (`GenerateTritonKernelAndWrapper`) | Requires `block_level_fusion_config` (`:171-175`), then `CreateTritonModule` (`:180-183`), which tiles the body with `TileAndEmitXTileModule`. Forwards the PDL attribute (`:186-189`), then `CompileTritonToLlvm(..., is_xla_fusion=true)` (`:190-194`) | Without a branch it would reach `CreateTritonModule`, which rejects the kind (`xtile_compiler.cc:375`) | **add the planned template branch** before `:180`. Keep the config check, the PDL forwarding and the same `CompileTritonToLlvm(is_xla_fusion=true)` call, so `TritonWrapperResult` (shmem, nvvm annotations, thread_dims, tma) is filled as usual |
| `triton/fusion.cc:197-224` (`Emit`), `:204`, `:232` | `__triton_collective` gets collective thunks and unmanaged args; every other kind gets `CustomKernelThunk` (`:217`) | Ours: a `CustomKernelThunk` with args from `KernelArguments::Create` (`:238`), in the order operands by parameter number, then output | none (risk: the template signature must match, see the `:313-321` row) |
| `triton/fusion.cc:246-248` | Kernel-reuse fingerprint = `"TritonFusion"` + args + fused-computation text; the backend config (kind, tiles, warps) is **not** part of the key | Two attention fusions with identical bodies but different block configs share the first kernel and its launch dims | risk to test (or use a distinct discriminator in the new branch) |
| `triton/fusion.cc:284-292` (`kSupportedFusionKinds` in `EmitKernel`) | Returns `Internal("Unsupported fusion kind: %s")` for anything but `__triton`, nested-gemm, collective | **Compile error** for ours after the kernel was already generated | **add the kind** |
| `triton/fusion.cc:299-310` | With `xla_gpu_experimental_enable_triton_warp_specialization`, launch threads come from `triton_wrapper_result.thread_dims` | The template branch must fill `thread_dims` | risk to test (flag off by default, `debug_options_flags.cc:573`) |
| `triton/fusion.cc:313-321` | `RemoveUnusedTritonAbiArguments(..., "<name>_impl", keep_scratch=false)`, `AnnotateAttrsIfUnset`, `PopulateNvvmAnnotations` | Assume the Triton XLA-fusion ABI: one pointer per `KernelArguments` entry, impl function named `<kernel>_impl`, Triton scratch args last | risk to test |
| `triton/fusion.cc:368-424` (`GetLaunchConfig`), `:358-366` (`GetNumberOfTiles`) | `CHECK_EQ(fusion_root_count, output_tile_sizes.size())` at `:379`. The grid is `prod(ceil(root_dim / tile))` / num_tiles_per_pid over a **1-D grid** (`:382`, `:415`); threads = num_warps x 32. `llvm::zip` at `:361` stops at the shorter of dims and tile sizes. | **CHECK-fail (crash)** unless exactly 1 output tile. A tile shorter than the root rank silently under-launches. The template must decode a 1-D program id. | must ensure + test |
| `xla/backends/gpu/codegen/triton/xtile_compiler.cc:333-376` (`CreateTritonModule`) | `CheckAtLeastAmpere` (`:338-339`); legacy `__triton_gemm` -> Internal (`:360-364`); `kSupportedFusionKinds` -> `Internal("Unsupported fusion kind")` (`:368-376`) | Reached only by direct callers: the TBS nested path (next row) and the dev tool `triton/tools/fusion_to_triton.cc:58-89`. Gives a clean error. | **do not add** the kind here: it would send the attention body into `TileAndEmitXTileModule`. Repeat the Ampere check in the template branch. |
| `xla/backends/gpu/codegen/thread_block_specialized.cc:318-326`, `:340-345`, `:653-667` | Nested kTriton leaf: `GetLaunchConfig` + `CHECK(has_value)` (`:322`), then **`CreateTritonModule` called directly** (`:661`). Unknown nested kinds hit `LOG(FATAL)` (`:345`). | If HorizontalFusion wraps ours, codegen **bypasses the template branch** and fails with `Internal` at `xtile_compiler.cc:375`. `LOG(FATAL)` is not reachable for ours once it maps to kTriton. | exclude in HorizontalFusion (next row), or route `:653-667` through the template |
| `xla/backends/gpu/transforms/horizontal_fusion.cc:107-123`, `:311-333`; gated by `gpu_compiler.cc:3236-3242` | Post-scheduling. A kTriton fusion is a candidate whenever `GetLaunchConfig` succeeds and the config has no TMA/WS. Candidates are cloned into a `__thread_block_specialized` kCustom fusion. | After the mapping, ours becomes a candidate and the TBS row above follows: **compile failure**. Only with `--xla_gpu_experimental_enable_horizontal_fusion` (proto3 default false) | **exclude explicitly** (return `nullopt` for the kind) |

### B. Fusion passes and the passes around the fusion

| file:line | what the code does with fusion kinds | effect on a `__triton_fused_attention` fusion | action needed |
|---|---|---|---|
| `xla/service/gpu/gpu_fusible.cc:1014-1023` (`IsGenericTritonFusion`) | kCustom and kind `== "__triton"` exactly | false for ours. PriorityFusion, ConfigAwareCSE, CombinedGpuPerformanceModel, the native-emitter autotuner and the default-backend policy all treat it as an opaque non-Triton kCustom fusion. | **do not add**. Adding it would make PriorityFusion try producer/consumer fusion through the tiling cost model, make ConfigAwareCSE build a `TilingSpace`, and make the cost model call `EstimateRunTimeForTriton` |
| `xla/backends/gpu/transforms/priority_fusion.cc:199-220` (`IsFusible`), `:976-982`, `:1069-1075`, `:397-407`, `:481-487`, `:506-508` | A kFusion is fusible iff it is a generic Triton fusion or not kCustom | Ours is never fusible. `CanFuseAsync` and `CanFuseTritonAsync` forbid both directions. Its priority is -inf and it is never queued. Bitcast producers drop it as a consumer. It gets no cost-model call. **Opaque.** Side effect: a producer shared by the attention and another consumer is not fused into that other consumer either. | none |
| `priority_fusion.cc:1586-1594` (`CanFuseConstant`) | Triton users get a support check; others need `IsFusible` | Small constants (scale, -inf, 0) are **not sunk** into ours | none (the creating pass must keep constants inside the body) |
| `priority_fusion.cc:1755-1765` (`ChooseKind`), `:1674-1680`, `:247-249` | kTriton -> kCustom; priority-fusion Triton outputs get kind `__triton` | Never reached for ours | none |
| `xla/backends/gpu/transforms/multi_output_fusion.cc:222`, `:265`, `:297-301`; `gpu_fusible.cc:660-662`, `:932` | Custom fusions are excluded as MOF producer, MOF root and sibling | Opaque | none |
| `xla/backends/gpu/transforms/config_aware_cse.cc:75-79`, `:102-108`; run at `fusion_pipeline.cc:111`, `:117` | Sequential-tile bookkeeping only for `IsGenericTritonFusion`; then `HloCSE` restricted to **fusion computations** | Bookkeeping skipped, but CSE runs **inside our body** and can merge duplicate broadcasts and constants | risk to test |
| `xla/backends/gpu/transforms/rename_fusions.cc:80-86` | Skips kCustom | The name from the creating pass is kept | none |
| `xla/backends/gpu/transforms/fusion_wrapper.cc:24-105` | Wraps only the listed non-fusion opcodes | Ignored | none |
| `xla/backends/gpu/transforms/copy_fusion.cc:77`, `scalar_constant_sinker.cc:45` | Skip custom fusions | Opaque | none |
| `xla/backends/gpu/transforms/gemm_fusion.cc:114-123` (`AllowedInGemmFusion`), `:1522-1534` | Rejects instructions with called computations (kFusion). Iterates `GetFusibleComputations` (`gpu_fusible.cc:1067-1095` drops fusion computations). | A neighbouring dot's `__triton_gemm` fusion will not absorb ours, and the inner dots are never seen | none |
| `xla/backends/gpu/transforms/gemm_rewriter.cc:3143-3153` | `GetFusibleComputations` only | **Inner dots are never turned into cuBLAS calls.** Dots around the fusion (QKV, output projection) are rewritten as usual. | none |
| DotDimensionNormalizer `xla/hlo/transforms/dot_dimension_normalizer.cc:180` (via `dfs_hlo_visitor_with_default.h:339-340`, non-fusion); `splitk_rewriter.cc:457`; `scaled_dot_rewriter.cc:213`; `dot_algorithm_rewriter.cc:324`; `cublas_pad_for_gemms.cc:200`; `gemm_broadcast_folding_rewriter.cc:117`; `gemm_fusion_swap_operands.cc:203-204` (`IsTritonFusedComputation` = `__triton_gemm` only) | Non-fusion computations only | Inner dots are **never normalized, algorithm-rewritten, padded or swapped**. The template sees the dot dimension numbers, `precision_config` and `algorithm` exactly as the creating pass wrote them. | risk to test (the creating pass should reject non-default `algorithm`) |
| `xla/service/layout_normalization.cc:150-171` (`DefaultAction`), `:964-966`; reduction passes (`reduction_layout_normalizer.cc:191`, `reduction_degenerate_dim_remover.cc:127`, `reduction_dimension_grouper.cc:119`, `reduction_splitter.cc:141`, `tree_reduction_rewriter.cc:381`, all `DfsHloRewriteVisitor`) | Never enter fusion bodies. A kFusion only gets normalize/un-normalize bitcasts on its output. | q/k/v keep their **post-layout-assignment layouts** (possibly not row-major) and the body is never layout-normalized. The two reductions are never split or regrouped (good for the template). | risk to test |
| `xla/backends/gpu/transforms/softmax_rewriter_triton.cc:104-150` (`IsTriviallyFusible`), `:618` | A kFusion is never trivially fusible; diamonds are matched only in non-fusion computations | The softmax inside ours is invisible to it; ours can only be the external producer of some later diamond | none |
| GpuAlgebraicSimplifier `xla/backends/gpu/transforms/algebraic_simplifier.cc:759`; `hlo_constant_folding.cc:696`; OpExpanderPass (`op_expander_pass.cc:38`: ScatterSimplifier, BitcastDtypesExpander, ScanExpander); `broadcast_canonicalizer.cc:46`; `reduce_window_rewriter.cc:836`, `:871` | Non-fusion computations only | The body is never simplified or canonicalized after creation (for example, unsorted broadcast dims are never fixed) | see the verifier row in C |
| `gpu_compiler.cc:1756-1759` (DynamicSliceFusionRewriterV2 predicate) | Only cuBLASLt and FFI custom calls become heroes | Never wrapped in a dynamic-slice fusion | none |
| `xla/backends/gpu/transforms/multi_phase_fusion.cc:72-88` | kLoop only, Hopper+ only | n/a on A100 | none |

### C. Passes that do enter fusion bodies after the insertion point

| file:line | what the code does with fusion kinds | effect on a `__triton_fused_attention` fusion | action needed |
|---|---|---|---|
| FloatNormalization `xla/hlo/transforms/simplifiers/float_normalization.cc:659` (`MakeComputationPostOrder`, includes fusion bodies); skip hook `xla/service/float_support.h:94` (`ShouldSkipComputationsOf`, **not overridden** by GpuFloatSupport); rules in `xla/service/gpu/gpu_float_support.cc:83-108` (kDot exemption only via `IsTritonFusedComputation` = `__triton_gemm`; bf16 dot is kept because `LowPrecisionType()==BF16`), `:194-203` (bf16 add/sub/mul only on Hopper+), `:206-212` (reduce follows its reducer), `:221` (divide: default false); run twice at `gpu_compiler.cc:2212`, `:2238` | Rewrites every instruction the target cannot do in low precision | **bf16 attention on A100**: any subtract, scale multiply, divide or reduce-sum (add reducer) that the body computes in bf16 is upcast to f32, with converts **inserted into our body**. A softmax already in f32 is untouched. reduce-max, exp and the bf16 dots stay. f16 bodies are untouched (no F16 FloatSupport registered). An f8 dot would be converted to f16. | decide: override `GpuFloatSupport::ShouldSkipComputationsOf` for the kind, **or** make the template matcher accept the normalized form (then test) |
| SimplifyFPConversions `simplify_fp_conversions.cc:92` (all computations); `gpu_compiler.cc:2065`, `:2253` (when `xla_allow_excess_precision`, default on) | Removes f32->bf16->f32 convert pairs | Changes our body after FloatNormalization | risk to test |
| HloCSE `xla/service/hlo_cse.cc:456` (`module->computations`); `gpu_compiler.cc:2143`, `:2272` (plus ConfigAwareCSE above) | CSE and constant combining in every computation | Merges identical sub-expressions inside our body | risk to test |
| HloDCE `hlo_dce.cc:451`; MOF-output cleanup skips custom fusions at `:126` | Removes dead instructions | Harmless | none |
| SubByteNormalization `sub_byte_normalization.cc:103`; TupleSimplifier `tuple_simplifier.cc:78`; HostOffloader `host_offloader.cc:140` | All computations; layout bit-width annotations, tuples, host memory | Harmless for f16/bf16 | none |
| HloVerifier `xla/service/hlo_verifier.cc:4761-4765` (broadcast dims must be sorted, **also inside fusions**), `:4963` (reshape-is-bitcast is waived for fused instructions); run at `gpu_compiler.cc:2280-2289` (non-debug builds too) and `:2199-2206` (debug) | Verifies the body | A broadcast with unsorted `dimensions` in our body fails compilation, because BroadcastCanonicalizer never runs inside fusions | must ensure + test |

### D. Autotuning

| file:line | what the code does with fusion kinds | effect on a `__triton_fused_attention` fusion | action needed |
|---|---|---|---|
| `xla/backends/gpu/transforms/config_assigner_pass.cc:241-276` (filter), `:260-264` (GEMM kinds -> `ShouldAssignConfigToGemmFusion` `:159-189`), `:267-272` (`__triton` -> block-level only), `:274` -> `ShouldAssignConfigToGenericFusion` `:213-221` | Unknown kCustom kinds -> `Forbid("Custom fusions are not supported for generic fusion autotuning")` (`:220`) | **Skipped silently.** Never autotuned; the creating pass's config is final. This filter is the **only guard** that keeps the cuDNN and fission backends (next rows) away from ours. | none. **Do not add** the kind to `:260-262` or `:267` |
| `config_assigner_pass.cc:106-118` (`AllowRegSpillsForGpuInstruction`) | Kind list for spill policy | Not reached | none |
| `xla/backends/gpu/autotuner/cudnn.cc:403-407` -> `:120-205` (`IsSupportedCudnnFusion`), `:380` | **No kind check.** The first dot is the hero; on Ampere with `xla_gpu_cudnn_gemm_fusion_level>1` it returns true. ApplyConfig sets kind `__cudnn$fusion`. | Would turn ours into a cuDNN fusion if it were ever offered. Unreachable because of the filter above. | covered by the filter; test the config is unchanged |
| `xla/backends/gpu/autotuner/fission_backend.cc:360-372` | Any kFusion without a scaled dot is "supported" (CUBLASLT_FISSION rewrites dots to cuBLAS) | Same as the cuDNN row | covered by the filter |
| `xla/backends/gpu/autotuner/triton.cc:365-379` | Only `__triton_gemm`, `__cudnn$fusion`, `__custom_fusion` | Ignored | none |
| `xla/backends/gpu/autotuner/block_level_emitter.cc:123-130`, `:260-271`, `:250-256` | `IsTritonFusion` = `__triton`; `IsSupported` is false for any fusion containing kDot; ApplyConfig would overwrite the kind with `__triton` | Not supported, so ignored | none |
| `xla/backends/gpu/autotuner/native_emitter.cc:84-90`, `:126-129`, `:155-158` | `IsSupported` is false for kCustom | Ignored | none |
| `xla/backends/gpu/autotuner/cublaslt.cc:218-220` (`:119` only builds a synthetic `__triton_gemm`) | cuBLASLt custom calls only | Ignored | none |
| `xla/service/gpu/autotuning/gpu_default_backend_policy.cc:124-136` | kCustom non-generic -> no default backend; dot fusions -> none | Ignored | none |
| `xla/backends/gpu/transforms/convert_triton_gemm_config.cc:69-80`, `:103-112` (after autotuning, `gpu_compiler.cc:3384`) | Rewrites **any fusion that has `triton_gemm_config`** (keyed on the field, not the kind) | Ignored only while ours carries no `triton_gemm_config` | must ensure + test |

### E. Cost models

| file:line | what the code does with fusion kinds | effect on a `__triton_fused_attention` fusion | action needed |
|---|---|---|---|
| `xla/service/gpu/model/combined_gpu_performance_model.cc:63-83` | Generic Triton -> indexing model; others -> GpuPerformanceModel | Only reached for fusible instructions in PriorityFusion, so never for ours | none |
| `xla/service/gpu/model/gpu_performance_model_base.cc:155-187` (`EstimateFusionLaunchDimensions`) | kTriton -> `TritonFusion::GetLaunchConfig` (grid from output tiles); otherwise a fallback of 128 threads per block | Grid from our tile, so the CHECK at `fusion.cc:379` applies | none (test) |
| `xla/service/gpu/model/gpu_performance_model.cc:55-104`; `xla/service/hlo_cost_analysis.cc:1338-1362` (custom fusions: gather/scatter special case, else the subcomputation is walked) | flops from HloCostAnalysis (both dots + softmax), reads via operand utilization, heuristic coalescing (`coalescing_analysis.cc:63-110`) | A rough estimate. Used only by AnalyticalLatencyEstimator (flag), SolLatencyEstimator (Hopper/Blackwell only, `sol_latency_estimator.cc:466-489`) and the stats pass below | none |
| `xla/service/gpu/model/gpu_indexing_performance_model.cc:1577-1591` -> `:1551-1574`; `xla/codegen/tiling/tiling_space.cc:159-225`; `xla/codegen/xtile/tiling_from_block_parameters.cc:103-187` | `EstimateRunTimeForTriton(instr, block_params)` **tiles the body from the backend config**: both dots' contracting dims and both reductions become sequential dims; with no `sequential_tile_sizes` each is tiled at full size (`:178-180`) | Does not CHECK: returns either a Status error or a meaningless estimate (full S_kv and D tiles) | none if the stats row below is excluded |
| `xla/backends/gpu/transforms/gpu_cost_model_stats_collection.cc:117-136` (`:49-63` is nested-gemm only); errors VLOG'd at `:180-197`; wired at `gpu_compiler.cc:3070-3080` | **Every kCustom fusion with a block-level config** is costed with the call above. A successful result is written into the fusion's `reification_cost`. | With `--xla_gpu_collect_cost_model_stats` (default false), ours may get a bogus reification cost, which `gpu_latency_hiding_scheduler.cc:294-313` then uses to classify memory- vs compute-bound | **exclude explicitly** (recommended) or test |

### F. Scheduling

| file:line | what the code does with fusion kinds | effect on a `__triton_fused_attention` fusion | action needed |
|---|---|---|---|
| `xla/service/gpu/gpu_hlo_schedule.cc:593-607` | Scheduling-group sync annotations are kept only for `__triton_gemm` fusions (and cuBLAS / mosaic) | Ours is not treated as an overlap "compute op" in annotated groups | none (optional: add) |
| `gpu_hlo_schedule.cc:901-911` | `convert_collective_fusion` only for `__triton_collective` | Not made async | none |
| `gpu_hlo_schedule.cc:478-571`; `xla/service/gpu/gpu_latency_hiding_scheduler.cc:933-955` | On A100 the default is GpuLatencyEstimator (approximate costs). Sol is Hopper/Blackwell only; Analytical needs a flag. | Generic node cost | none |
| `gpu_latency_hiding_scheduler.cc:318-337` (`IsMemoryBoundKernel`) | A fusion that contains kDot counts as compute-bound unless it has a reification cost | Correct classification | none |
| `gpu_compiler.cc:1713-1724` (AsyncWrapper, `xla_gpu_async_dot`) | cuBLASLt plus `IsTritonFusedComputation` (`__triton_gemm`) only | Not async-wrapped | none |
| `xla/backends/gpu/transforms/pdl_launch_annotation.cc:62-77`, `:95`; enabled only on Hopper+ (`ir_emission_utils.h:99-109`) | Predecessor must be `IsTritonGemm`; the successor can be any next fusion | n/a on A100. On Hopper, ours could be marked as a PDL successor of a Triton GEMM. | none on A100 |

### G. Emission and runtime

| file:line | what the code does with fusion kinds | effect on a `__triton_fused_attention` fusion | action needed |
|---|---|---|---|
| `xla/service/gpu/thunk_emitter.cc:1875-1910` | Static/dynamic slice-copy detection (skips kCustom: `dynamic_slice_copy.cc:135-137`, `:249-251`); kCustomFusion dynamic-slice interception keyed on the `custom_fusion_config` name (`ir_emission_utils.cc:526-543`); then `GetFusionEmitter` | `TritonFusion::Emit` -> `CustomKernelThunk` | none (must not set `custom_fusion_config`) |
| `xla/service/gpu/alias_info.cc:41-279`, `:285-333` | The output may reuse an operand buffer only if every path param -> root is elementwise or bitcast | The q/k/v -> dot path is not, so **no in-place aliasing** | none |
| `xla/backends/gpu/runtime/command_buffer_conversion_pass.cc:188-207`, `:401-432`; FUSION is on by default (`debug_options_flags.cc:304`) | `kCustomKernel` thunk -> FUSION command | Our launch is captured into CUDA graphs with its neighbours | risk to test |
| `xla/backends/gpu/transforms/triton_fusion_numerics_verifier.cc:74-89`; `gpu_compiler.cc:1670-1676` (flag) | Verifies only `__triton` and nested-gemm fusions | Ours is not verified | none. Adding it would only be valid if the reference compile also disabled the attention pass |
| `xla/backends/gpu/transforms/cudnn_fusion_compiler.cc:1674-1681`; `conv_fp8_fallback.cc:82` | cuDNN kind only | Ignored | none |
| `xla/backends/gpu/codegen/triton/support.cc:913-924`, `:1003-1009`; `:1214-1231` | `IsWithinGemmFusion` (pads allowed only in GEMM kinds); `IsTritonFusedComputation` and `IsTritonGemm` = GEMM kinds only (callers: gpu_float_support, AsyncWrapper, PDL, matmul_interpolator `:203-218`, `sol_gpu_cost_model_stats_collection.cc:123-131`) | All false for ours. If the creating pass validates the body with `IsTritonSupportedInstruction`, a pad is rejected. | none |
| `xla/codegen/xtile/codegen/fusion_emitter.cc:2905-2920` | Reads `group_size` only for ragged dot | n/a | none |

## Answers to the three specific questions

1. **kTriton plus a tiling computed from the backend config.** Only four paths, and none tiles our body on the default A100 path except
   the codegen call the new branch replaces:
   - `triton/fusion.cc:180-183` -> `CreateTritonModule` -> `TileAndEmitXTileModule`. The new branch replaces this call.
   - `thread_block_specialized.cc:653-667` calls `CreateTritonModule` directly, so it bypasses the branch. It is reached only through HorizontalFusion (flag).
   - `gpu_indexing_performance_model.cc:1577-1591` via `gpu_cost_model_stats_collection.cc:117-136`. This one is keyed on kCustom plus a block config, not on the emitter kind; it is flag-gated and errors are only logged.

   The `GetLaunchConfig` consumers compute only the grid from the output tiles: `gpu_performance_model_base.cc:166-171`,
   `horizontal_fusion.cc:110-123`, `thread_block_specialized.cc:318-326` and `gpu_indexing_performance_model.cc:1587`.
2. **Unknown-kind failures.** No pass scans all kCustom fusions and requires a known kind. The ones that read kinds skip unknown
   kinds silently: `config_assigner_pass.cc:220`, `cudnn_fusion_compiler.cc:1679`, `triton_fusion_numerics_verifier.cc:85`,
   `gpu_cost_model_stats_collection.cc:62`. The hard failures are:
   - `triton/fusion.cc:291`: `Internal` error.
   - `xtile_compiler.cc:375`: `Internal` error.
   - `triton/fusion.cc:379`: `CHECK_EQ` on the output-tile count.
   - `thread_block_specialized.cc:322`: `CHECK` on a missing block config.
   - `thread_block_specialized.cc:345`: `LOG(FATAL)` for an unknown nested kind. Not reachable once the kind maps to kTriton; unmapped, it is kLoop and still not fatal.

   The most dangerous failure is the silent one: `hlo_fusion_analysis.cc` without the mapping gives a working but very slow loop kernel.
3. **Passes after the insertion point that touch the dots.** None rewrites, re-fuses or splits the dots inside the fusion. GemmRewriter and GemmFusion use
   `GetFusibleComputations`, which excludes fusion computations (`gpu_fusible.cc:1088-1092`). DotDimensionNormalizer, SplitK,
   ScaledDot, DotAlgorithm, CublasPad, GemmBroadcastFolding, LayoutNormalization, the reduction passes, the algebraic simplifier and
   constant folding all walk only non-fusion computations. The passes that do enter the body are FloatNormalization (x2),
   SimplifyFPConversions, HloCSE (x2), ConfigAwareCSE (x2, fusion bodies only), HloDCE, SubByteNormalization, TupleSimplifier,
   HostOffloader and HloVerifier. Of these, FloatNormalization, SimplifyFPConversions and the CSE passes change the body's structure.

   Around the fusion, nothing fuses into it or out of it: PriorityFusion, MOF, GemmFusion, SoftmaxRewriterTriton, CopyFusion and
   ScalarConstantSinker all exclude it. Only the experimental HorizontalFusion would wrap it. HloRematerialization and
   DoubleBufferLoopUnrolling may clone it, and a clone keeps the backend config.

## Must change

1. `xla/service/gpu/ir_emission_utils.h:112-149`: add the constant `kTritonFusedAttentionFusionKind = "__triton_fused_attention"`.
2. `xla/service/gpu/hlo_fusion_analysis.cc:179-183`: map the kind to `EmitterFusionKind::kTriton`. Without this, the fusion silently becomes kLoop and gets a slow elemental kernel.
3. `xla/backends/gpu/codegen/triton/fusion.cc:166-195`: add the template branch before `CreateTritonModule` (`:180`).
   - Keep the block-config check (`:171-175`), the PDL forwarding (`:186-189`) and `CompileTritonToLlvm(..., is_xla_fusion=true)` (`:190-194`).
   - Add a compute-capability check, because the one in `xtile_compiler.cc:338-339` is bypassed.
   - Fill `thread_dims`.
4. `xla/backends/gpu/codegen/triton/fusion.cc:284-292`: add the kind to `kSupportedFusionKinds` in `EmitKernel`. Without it, every attention fusion fails with `Internal("Unsupported fusion kind")`.
5. `xla/backends/gpu/transforms/horizontal_fusion.cc:110-123`: return `nullopt` for the kind. Otherwise `thread_block_specialized.cc:661` calls `CreateTritonModule` and compilation fails (with `--xla_gpu_experimental_enable_horizontal_fusion`). The alternative is to route `thread_block_specialized.cc:653-667` through the template.
6. Recommended: `xla/backends/gpu/transforms/gpu_cost_model_stats_collection.cc:117-136`: skip the kind, so it never gets a tiled-model reification cost from a nonsense tiling (with `--xla_gpu_collect_cost_model_stats`).
7. Decide: `xla/service/gpu/gpu_float_support.h` (hook at `xla/service/float_support.h:94`) can override `ShouldSkipComputationsOf` for the kind. Do this if the template's matcher should not see FloatNormalization's bf16 -> f32 upcasts on A100 (`gpu_float_support.cc:194-221`). Otherwise the matcher must accept them.

**Leave unchanged on purpose.** Each of these exclusions is what keeps the fusion opaque or away from wrong backends:
- `IsGenericTritonFusion` (`gpu_fusible.cc:1014-1023`).
- `config_assigner_pass.cc:260-262` and `:267`.
- xtile `kSupportedFusionKinds` (`xtile_compiler.cc:368-372`).
- `AsTritonFusion` in the numerics verifier.
- `IsTritonFusedComputation` and `IsTritonGemm`.
- `FusionKind` must stay `kCustom`. With kLoop or kInput, PriorityFusion and MOF would fuse into it.

## Must test

1. **Emitter kind is pinned.** `HloFusionAnalysis::Create(fusion).emitter_fusion_kind() == kTriton`, and the emitted thunk is one `CustomKernelThunk` per attention. This catches the silent kLoop fallback.
2. **The fusion survives the full pipeline unchanged.** The optimized HLO has exactly one kCustom `__triton_fused_attention` fusion per attention, with no extra fused producers or consumers (PriorityFusion, MOF, GemmFusion, SoftmaxRewriterTriton). Its backend config is byte-identical before and after the "config-assigner" pipeline (dump `before_config_assignment`). Check this under:
   - default flags;
   - `--xla_gpu_autotune_level=0`;
   - `--xla_gpu_fusion_autotune_top_k_configs=4`;
   - `--xla_gpu_cudnn_gemm_fusion_level=2`, which would make the cuDNN backend accept it if the filter ever let it through.
3. **Config shape.**
   - Exactly one output tile, with rank equal to the root rank (`fusion.cc:379` CHECK; `:361` zip truncation).
   - No `triton_gemm_config` (`convert_triton_gemm_config.cc:75`), no `custom_fusion_config` (`ir_emission_utils.cc:538`), no `cudnn_fusion_config`.
   - Grid = prod(ceil(root_dim / tile)) as a 1-D grid, and it matches the template's program-id decode.
   - A root that is a bitcast of the dot.
4. **Body robustness.** The emitter must accept:
   - the bf16 body after FloatNormalization and SimplifyFPConversions on A100 (converts around subtract, scale multiply, divide and reduce-sum);
   - bodies after CSE (shared broadcasts and constants);
   - an unchanged f16 body.

   Numerics vs a reference for f16 and bf16.
5. **HloVerifier passes in a non-debug build.** Broadcast dims in the body must be sorted (`hlo_verifier.cc:4761-4765`), and fused parameter layouts must equal the operand layouts.
6. **Layouts and operands.**
   - Non-row-major q/k/v and output layouts from layout assignment. LayoutNormalization never normalizes the body or its operands.
   - Deduplicated operands (q==k or k==v as the same HLO gives 2 parameters). Kernel argument order follows parameter_number, then the output.
7. **Dot variants.** Default, `HIGHEST` and an explicit `algorithm=`. No DotAlgorithmRewriter or DotDimensionNormalizer runs inside the body, so each variant is either supported or rejected by the creating pass.
8. **Runtime.** Command buffers on (default FUSION) vs `--xla_gpu_enable_command_buffer=` give identical results. Attention inside a while loop: double buffering and rematerialization clones keep the config.
9. **Flag-gated paths compile and run.**
   - `--xla_gpu_experimental_enable_horizontal_fusion=true`: no `Unsupported fusion kind`.
   - `--xla_gpu_collect_cost_model_stats=true`: no crash and no bogus reification cost.
   - `--xla_gpu_verify_triton_fusion_numerics=true`: the fusion is skipped.
   - `--xla_gpu_enable_analytical_latency_estimator=true`: exercises `GetLaunchConfig` through the cost model.
   - `--xla_gpu_experimental_enable_triton_warp_specialization=true`: exercises the thread_dims override.
   - `--xla_gpu_async_dot=true`.
10. **Kernel cache.** Two attention fusions with identical bodies but different block configs share one kernel (`fusion.cc:246-248`). Either assert that configs are a pure function of the body, or add a discriminator.
