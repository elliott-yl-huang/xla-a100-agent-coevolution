# Proposal c1: test plan

Design stage (S5), 2026-11-25. Nothing below has run for the candidate yet. Each item says what runs, on what, and what counts as a failure. Records go under `rounds/r01/candidates/c1/`.

## T1. Unit tests of the pass (S6, CPU node, `bazel test`)

`//xla/backends/gpu/transforms:multi_output_fusion_test`, with five new tests next to the 63 existing ones:

| Test | Input | Passes when |
|---|---|---|
| `FusesSiblingsOfTheSameShape` | Two `__triton` fusions on one operand, each `x - max(row)` followed by a different elementwise root | One fusion remains; it is multi-output, still generic Triton, its root is `tuple(negate, exp)`, its body holds **one** reduce, and its configuration has two output tiles with equal sizes |
| `NeedsMlirContext` | The same module, pass built without an MLIR context | Module unchanged (the v1 behaviour) |
| `KeepsSiblingsOfDifferentShapes` | Outputs `[128,256]` and `[128,128]` | Module unchanged |
| `KeepsConnectedFusions` | The second fusion also reads the first one's output | Module unchanged |
| `KeepsTritonAndLoopFusionApart` | One `__triton` fusion and one loop fusion on one operand | Module unchanged |

Failure: any of these fails, or any of the 63 existing tests of the pass fails (among them `SiblingFusionOfTritonGemmConsumers` and `NoProducerConsumerFusionOfCustomFusion`, which fix the behaviour for custom fusions that must not change).

Also run, because the two tiling gates are shared code: `//xla/codegen/tiling:tiling_space_test`, `//xla/codegen/xtile:tiling_from_block_parameters_test`, `//xla/backends/gpu/transforms:priority_fusion_test`, `//xla/backends/gpu/transforms:softmax_rewriter_triton_test`, `//xla/backends/gpu/transforms:config_aware_cse_test`. Failure: any test that passes at v1 fails.

## T2. Deviceless compile of the round's modules (S6, CPU node, `tacc/hlo_opt_cpu.slurm`)

The candidate snapshot's `hlo-opt` with the A100's recorded device description, on the four fam20 training modules and the four fam01 modules, stages `hlo` and `ptx`, with `VMODULE=multi_output_fusion=3`.

- fam20: passes when the optimized module has 6 kernels, one of them a `__triton` fusion with a tuple shape and two equal output tiles, when the softmax's reductions appear once in its body, and when the PTX stage succeeds.
- fam01: passes when the optimized module is byte-identical to the v1 snapshot's.
- The pass's log lines give the cost model's estimate for the merged fusion and for the two fusions; they are recorded as the design's own prediction, to be compared with the measurement.

This is a structural check. Tuned GEMM configurations differ from the device compile (autotuning is off without a device).

## T3. Semantic preservation on the A100 (G2; S6 development check, then S7)

`tools/run_workload.py <wid> --side vr=<v1> --side cand=<c1> --steps check` on every training workload of fam20 and fam01, normal and scaled kinds (10 workloads): the candidate's output against the float64 oracle.

- Failure: any workload that passes with v1 fails with the candidate, or the worst ratio to the bound of any output rises above 1.
- Adverse shapes are in the set: S = 139, 199 and 571 are not multiples of any tile size (padded tiles and masked stores for both outputs), 2048 is the largest tile count, and `4x6x2048x2048x128/scaled` has logits scaled by 100, where the softmax is nearly one-hot.
- In S7 the same check runs on the opened round-evaluation set, the cumulative suite and the model suite (M2).

## T4. Type, effect and analysis coherence (G3; S6)

- From T2's and T3's compile records: the candidate's `*buffer-assignment*.txt` for the largest fam20 shape. Passes when the two outputs of the merged fusion have their own buffers, distinct from both operands' buffers. Failure: an output shares a buffer with an operand of the fusion (the design predicts none, `consumers_audit.md`).
- Negative unit tests of T1 (different shapes, connected fusions, loop fusion).
- The HLO verifier runs after every pass in the pipeline; a verifier error at any training workload is a failure.

## T5. Hardware safety (G6; S6 and S7)

- Thread mapping, read in the PTX of the merged kernel at the largest and the smallest fam20 shape: grid and block size against the configuration's tile (work per thread = tile elements x outputs / threads); loads per thread for the two inputs and stores per thread for the two outputs; every shared-memory write that a row reduction reads is followed by a `bar.sync` before the read. Expected: the same structure as v1's `fusion_12`, with one more group of stores. Failure: a shared-memory read not separated from its write by a barrier, or a store outside the thread's tile.
- Repeatability: the oracle check of T3 run three times on `fam20/4x6x2048x2048x128/normal` and on `fam20/1x8x139x139x128/normal`; the candidate's outputs must be bit-identical across the runs (a race shows as run-to-run differences). Failure: any difference.
- Shared memory and registers: the configuration's tile must be one the tiling search accepted (register limit, Triton constraints); the kernel must launch on the A100 (a launch failure is a failure).

## T6. Regression and reproducibility (G5; S7)

The merge gate M1 to M7 (`references/MERGE_GATE.md`): frozen candidate commit and snapshot hashes, the opened round-evaluation set, cumulative and model suites, cold ABBA timing at the base clock against v1, with the raw records kept. The candidate does not change autotuning, so runs are seeded from v_r's cache as the protocol prescribes; `autotune_tuned_here` must be 0 for workloads whose tuned instructions are unchanged.

## T7. The fusion's own effect (S6, informative, not a gate run)

`tools/run_workload.py <wid> --side v1=<v1> --side exp=<c1 snapshot> "--exp-flags=xla_gpu_fusion_autotune_top_k_configs=8"` on the four normal fam20 training shapes, to be read next to experiment `topk8` (v1 with the same option against v1): the ratio of the two speed-ups is what the fusion adds once both programs have measured tiles. Ratios inside one ABBA run are comparable across nodes to about 1%.

## What would send the design back

- T2 shows that the cost-model guard keeps the fam20 fusions apart: the rule as written does not reach its motivating workloads. That is a design defect (one revision allowed), not a build fix.
- T3 or T5 fails in the multi-output emitter path itself: the candidate is rejected or needs a fix outside this proposal's scope.
