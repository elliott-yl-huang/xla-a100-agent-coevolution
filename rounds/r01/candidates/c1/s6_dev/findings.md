# Candidate r01/c1: what S6 found (development evidence, before the freeze)

Candidate: branch `r01/c1-triton-sibling-mof`, commit `8f93b5c96f37dfb6d25420ac135a62341be777fd`, cut from v1 (`openxla/xla@97b8433b`). Patch `../c1.patch`, sha256 `5e45be82890309b14d54759bec0c2313dfd26832dfb0d543e3bee624db2113c6`, 8 files, +546/-15. Development snapshot `r01-c1`. Build-fix attempts: 0. Design revisions: 0.

Everything here is on **training** workloads (fam20 and fam01). The round-evaluation set is sealed. Nothing here is a gate result. The test-plan items are those of `../../../proposals/c1/test_plan.md`.

## Summary

| Test-plan item | What ran | Result | Record |
|---|---|---|---|
| T1 unit tests | `bazel test`, six targets, development queue (job 3613849) | pass, among them the 5 new tests; first build passed | `build_and_tests/summary.json` |
| T2 deviceless compile | `hlo-opt` of both snapshots with the A100's device description (job 3613849) | fam01: identical to v1. fam20: 7 kernels become 6 at all four shapes; the merged fusion holds the softmax once; PTX stage compiles | `deviceless/` |
| T3 oracle check on the A100 | 10 training workloads, v_r and candidate (job 3613896) | 10 of 10 pass on both sides, same largest error against the oracle on every output | `runs/` |
| T4 buffers | kernel arguments of the merged kernel from the device compile | the two operand slices and the two output slices are four disjoint ranges at every fam20 shape | `program_diff.jsonl` |
| T5 thread mapping | PTX of the merged kernel from the device compiles of job 3613896, all five fam20 workloads (`tacc/ptx_facts.py`) | in instruction order every group of shared-memory writes is followed by a barrier before the next reads, as in v_r's two kernels; grid and block match the tile (S = 2048: 49,152 CTAs of 128 threads = one row per CTA) | `ptx_facts.jsonl` |
| T5 repeatability | the candidate's compiled program of the five fam20 workloads, three fresh processes each (job 3613976) | all outputs bit-identical across the three runs in every workload | `repeat_runs.json` |
| Outputs against v_r's, element by element (added) | both compiled programs run once on the same inputs, five fam20 workloads (job 3614034) | third output bit-identical everywhere; the first two bit-identical at S = 571 and different in 0.03% to 0.98% of their elements elsewhere, by at most 0.17 of the oracle's bound; section 4 | `compare_vr_cand.json` |
| T7 timing on the training shapes | candidate against v1 in the same ABBA runs, with default options and with measured tiles (job 3613977) | 1.10, 1.16, 1.24, 1.31 x at S = 139, 199, 571, 2048 with default options; 1.12, 1.15, 1.38, 1.37 x with measured tiles; section 6 | `experiments/` |

## 1. What the candidate changes in the generated program

Read with `tacc/program_diff.py` from the compile records of job 3613896 (`program_diff.jsonl`):

- fam01, 5 workloads: the program is identical to v_r's.
- fam20, 5 workloads: v_r's two softmax kernels are replaced by one kernel with two outputs. Every other PTX kernel (4 or 5 GEMM kernels) has the same code as v_r's.
- `identity.json` lists GEMM kernels of fam20 as changed. That is the hash, not the code: the harness hashes each PTX module's header with its kernel, and the header holds the kernel's buffer slices, which buffer assignment moved. The candidate compiles reused v_r's autotune decisions (`autotune_tuned_here` 0 on all 10), so no GEMM configuration changed.

## 2. A cost the design did not predict: one more S x S buffer

v_r's second softmax kernel writes its output into the buffer of an operand that is dead by then, so at most three S x S buffers are live. The merged kernel has both operands and both outputs live: four. XLA's memory-usage report, total bytes of all buffers of the program:

| Workload | v_r | Candidate | Ratio | Difference |
|---|---|---|---|---|
| fam20/1x8x139x139x128 | 2,920,360 | 3,229,736 | 1.106 | +0.30 MiB |
| fam20/3x16x199x199x128 | 28,522,616 | 32,324,648 | 1.133 | +3.63 MiB |
| fam20/2x8x571x571x128 | 47,672,120 | 58,105,896 | 1.219 | +9.95 MiB |
| fam20/4x6x2048x2048x128 (normal and scaled) | 692,060,200 | 893,387,048 | 1.291 | +192.00 MiB |
| fam01, all 5 | unchanged | unchanged | 1.000 | 0 |

- The design's consumers audit says that no output shares a buffer with an operand of the merged fusion (true, and required for correctness). It did not say that v_r reuses a dead operand's buffer for the second output, which the merged kernel cannot do.
- The merge gate has no memory criterion. This goes to the user with the candidate as a cost.
- Consequence: a program whose three S x S buffers fit in the device's memory and whose four do not would run with v_r and fail with the candidate. With B x H = 24 on a 40 GiB A100 that is S between about 15,000 and 17,300 (48 S^2 bytes per buffer; the other buffers ignored); the largest S in the training set is 2048.

## 3. The oracle check cannot tell two correct fp16 programs apart

In job 3613896 v_r and the candidate show the same largest error against the float64 oracle, to every digit, on every output. The same holds for all five option experiments of the triage, including the one that replaces the Triton softmax kernels by four native kernels. For an fp16 output the largest error is the rounding of one element, and programs that differ in a few last-place digits elsewhere leave it unchanged. Each side did run its own compiled program (the check record holds the command and the program directory). So "same ratio to the bound" means both are correct; it does not mean the outputs are equal. Section 4 measures how close they are.

## 4. Outputs of the candidate against v_r's, element by element

Job 3614034, node v330-016, `tacc/compare_sides.py`: both compiled programs of each fam20 training workload run once on the same inputs; the three fp16 outputs compared as raw arrays.

| Workload | Output 1: elements that differ, largest difference ÷ oracle bound | Output 2 | Output 3 |
|---|---|---|---|
| 1x8x139x139x128 | 41 of 142,336 (0.03%), 0.086 | 42 (0.03%), 0.054 | identical |
| 3x16x199x199x128 | 918 of 1,222,656 (0.08%), 0.169 | 975 (0.08%), 0.083 | identical |
| 2x8x571x571x128 | identical | identical | identical |
| 4x6x2048x2048x128 | 18,754 of 6,291,456 (0.30%), 0.056 | 16,684 (0.27%), 0.103 | identical |
| 4x6x2048x2048x128, scaled inputs | 61,686 (0.98%), 0.003 | 51,634 (0.82%), 0.002 | identical |

- The candidate's outputs are not the same numbers as v_r's everywhere, and they are close: where they differ, most elements differ by one unit of the last place, and the largest absolute difference is 0.17 of the oracle's bound for that output, where the error of either side against the oracle is 0.65 of the bound.
- The pattern follows the tile, which is what reassociation predicts. The merged kernel has the tile of v_r's second softmax kernel, so the softmax itself is summed in the same order: the output that depends only on it is bit-identical in all five workloads. What v_r's first kernel computed is now summed with the other tile: in another order where that kernel's tile had a different width or warp count (S = 139, 199, 2048), in the same order at S = 571 (both tiles 1024 wide on 8 warps), where everything is bit-identical.
- A few elements differ by many units of the last place (up to 1313). They are elements near zero, results of a cancellation; their absolute differences are within the figures above.
- This is the kind of difference a different tile gives inside v1's own compiler. Nothing here points to a wrong element.

## 5. Repeatability (test plan T5)

Job 3613976, node v330-014, `tacc/repeat_runs.py`: the candidate's compiled program of each of the five fam20 training workloads (S = 139, 199, 571, 2048 normal, and 2048 with scaled inputs) run three times in fresh processes. The sha256 of every output file is the same across the three runs in every workload. A race in the merged kernel, or a read of shared memory before its write, would show as run-to-run differences; none was seen. The test plan named the largest and the smallest shape; the other three were added because they cost seconds.

## 6. Timing on the training shapes (test plan T7; informative, not a gate run)

Job 3613977, node v330-014, `tacc/knob_experiments.slurm` with `EXP_SNAP=r01-c1`: the candidate snapshot as the exp side against v1 in the same ABBA runs, cold, base clock, median of 20 calls. Every program passes the oracle. Speed-up = v1 time ÷ candidate time, with the two ABBA halves in brackets.

| Shape B x H x S x S x D | v1 µs | c1, default options: µs, speed-up | c1 with `xla_gpu_fusion_autotune_top_k_configs=8`: µs, speed-up | v1 with the same option (experiment `topk8`, job 3613627) |
|---|---|---|---|---|
| 1 x 8 x 139 x 139 x 128 | 66.7 | 60.6, 1.101 (1.103, 1.099) | 59.7, 1.117 (1.111, 1.120) | 1.034 |
| 3 x 16 x 199 x 199 x 128 | 163.3 | 140.4, 1.163 (1.161, 1.166) | 141.3, 1.154 (1.159, 1.152) | 1.052 |
| 2 x 8 x 571 x 571 x 128 | 328.2 | 264.0, 1.243 (1.246, 1.241) | 238.2, 1.378 (1.379, 1.377) | 1.273 |
| 4 x 6 x 2048 x 2048 x 128 | 2590.1 | 1978.8, 1.309 (1.311, 1.307) | 1895.5, 1.370 (1.368, 1.370) | 1.249 |
| Geometric mean | | 1.201 | 1.249 | 1.147 |

The softmax part alone, µs (per-kernel medians of the same runs; the `topk8` column is from another job and node):

| S | v1: two kernels | v1, measured tiles | c1: one kernel, cost model's tile | c1, measured tile |
|---|---|---|---|---|
| 139 | 16.6 | 15.0 | 10.2 | 8.1 |
| 199 | 45.6 | 36.8 | 22.4 | 22.6 |
| 571 | 132.1 | 61.3 | 66.8 | 41.3 |
| 2048 | 1283.1 | 768.0 | 664.8 | 581.6 |

What to read from it:

- **The gain is the merged kernel's.** The exp compiles are not seeded with v1's autotune cache, so a few tuned GEMMs differ from v1's (`experiments/<name>/program_diff.jsonl`): with default options one at S = 571 (35.3 → 35.7 µs), one at S = 199 (24.6 → 25.2) and, at S = 2048, a cuBLAS call (208.3) that became a Triton kernel (212.8); with the option one at S = 139 (11.6 → 13.4) and two at S = 199 (+0.4, +0.6). Every one of them goes against the candidate. In the gate the candidate is seeded and its GEMM kernels have v_r's code (section 1).
- **Part of the gain at default options is the tile, not the fusion.** The merged kernel gets the tile v1's second softmax kernel had; v1's first had a much worse one. With measured tiles on both sides the candidate's own effect is 1.08 to 1.10 x (the speed-up with the option divided by `topk8`'s: 1.081, 1.097, 1.083, 1.097). On other shapes the cost model's tile for the merged kernel may be better or worse than here; the round-evaluation shapes will say.
- **Expert comparison, training shapes, different sessions, indicative.** XLA ÷ FlashAttention-2 in the round's pairing: 0.69, 1.29, 1.43, 1.33. Divided by the candidate's speed-up: 0.63, 1.11, 1.15, 1.02 with default options; 0.62, 1.12, 1.04, 0.97 with measured tiles.
- **Compile time.** XLA's own compile time of the unseeded candidate compiles: 4.8, 5.1, 5.4 s at S = 139, 199, 571 (26.1 s at S = 2048, the first compile of the job on a cold node), against 4.5, 4.7, 5.2 s for v1's compiler in experiment `mof_flags` on a warm node. With the option: 5.1, 8.1, 5.4, 5.3 s.
- **The option composes with the candidate:** the autotuner measures tilings of the merged two-output fusion without error (6 instructions tuned in each compile: the five GEMMs and the fusion).
