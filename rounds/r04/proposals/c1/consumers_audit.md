# r04-c1: consumers of the emitted form (read at v4 = f3d13caa018f)

The pass emits only ordinary HLO: broadcast, a dot with one batch dimension, slice, reshape and concatenate. It emits them before the simplification pipeline, where the frontend's own ops sit.

Design experiment H2 (job 3629905) wrote exactly this form as a StableHLO module and compiled it through the same v4 snapshot on all 5 fam14 training workloads:
- every compile passed the float64 oracle;
- the program at 752x400x2x459 is two kernels (`inspect/experiments/programs/30b46cfb…/program/optimized_hlo.txt`).

So every consumer from the pass's position to the executable has run on this form. What the pass adds is only the decision of **when** the form appears.

**Read at v4:**

| Consumer | Location | What it requires | How the pass meets it |
|---|---|---|---|
| Input at the position (revision 1) | per-pass dump, job 3631553 (`rounds/r04/candidates/c1/s6_dev/passdump/` on the cluster) | the pre-SPMD algebraic simplifier turns a one-row dot into `reshape[1, N](dot[N](reshape[K](slice), rhs))` | the matcher accepts that form (design §1.3); the cost model estimates it as the rank-2 dot (design §4) |
| Pipeline position | `gpu_compiler.cc:1002-1021` (`StableSortExpander`, then the `simplification` fixed point, whose first passes include `DotStrengthReduction`) | the dots must still be dots | the pass runs between the two; per-group one-row dots are replaced before strength reduction can turn them into reduces |
| Cost model | `gpu_dot_fusion_cost_model.cc:679-729` (`IsSupported`), `744-842` (`EstimateRunTimeForDotOpWithBlockParameters`) | one non-contracting and one contracting dimension per operand; any number of batch dimensions (b is their product, `DotProblemInfo`, lines 292-318); no downstream transpose (it walks every transitive user); a block_k and one output tile | per-group dots are [M_i, K]·[K, N]; F is batch G, [S, K]·[K, N]; all are estimated on scratch copies with no users (design §4) |
| Default configurations | `triton_configs.h` (`GetDefaultTritonConfigs`), `default_configs/a100.txtpb` | a compute capability | the device's own |
| Matrix-unit rate | `gpu_performance_model_base.cc:365-389` (`CalculatePeakMatrixOpsPerNs`), `cuda_core_info_table.cc:108` | `matrix_unit_description()` with an F16/BF16 rate | live CUDA devices fill it (`cuda_executor.cc:2117`, `FillExecutionUnitDesc`); the 0.5x copy scales `clock_rate_ghz` and that rate's clock only (`device_description.h:576`, `ExecutionUnitDescription::SetRateInfo`) |
| Ragged-dot expander | `ragged_dot_rewriter.cc:526-583` | — | not involved: the pass emits no `ragged-dot` |
| `DotMerger` | `dot_merger.cc` | merges dots sharing an operand | after the rewrite only F is left; nothing to merge |
| BUILD visibility | `xla/service/gpu/model/BUILD` (`default_visibility = internal_visibility([":friends"])`), `xla/backends/gpu/autotuner/triton/BUILD` (`[":friends"]`) | `//xla:friends` | the pass lives under `//xla/backends/gpu/transforms` |

**Not read line by line; covered by H2 end to end:**

| Consumer | Why H2 covers it | Residual difference |
|---|---|---|
| Algebraic simplifier, reshape mover, CSE, DCE (simplification fixed point) | H2's module went through them. The result keeps one batched dot; no rule pushed the slices back into per-group dots | the pass's HLO carries the frontend's metadata, which H2's module had too |
| `DotDecomposer`, dimension sorting, GEMM fusion, Triton support checks | H2's dot became one Triton batched GEMM fusion with the broadcast fused into its lhs | none |
| Layout assignment | H2's B [G, K, N] was used in place, with no transpose kernel | B with groups not outermost is not matched (design §1.5) |
| Priority fusion | the G slices, reshapes and the concatenate became one concatenate fusion | none |
| Autotuner | H2's GEMM was autotuned (fresh compile), including split-K at 528x2000 | a new fusion fingerprint, like any program |
| Buffer assignment | F is a temporary of G·S·N elements | design §10, memory |
| Executable serialization | H2's `m.xla` was serialized and loaded for every check and timing | none |
| HLO verifier | runs after every pass; H2's module verified | the unit tests run the verifier after every positive case (test plan T1) |
| hlo-opt pass registry | not registered; hlo-opt runs the full pipeline | `--passes=grouped-dot-rewriter` alone is not available |

**No other construct changes.** The fusibility predicates, the Triton support checks, the cost models and the autotuner fingerprint all see existing ops, and nothing introduces a new opcode, fusion kind, attribute or proto field.
