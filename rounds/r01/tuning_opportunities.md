# Round r01: tuning opportunities

A tuning opportunity is a gap that an existing XLA option closes. It is recorded, not patched (`config/experiment.json` → `tuning_opportunities`: "record only, no patch"; `references/XLA_INTEGRATION.md` §7). XLA v1 = `openxla/xla@97b8433b`, A100, kernel times at the base clock, cold, median of 20 calls, each row from one ABBA run against v1 on one node.

## T1. Measured tile shapes for Triton fusions: `xla_gpu_fusion_autotune_top_k_configs=8`

**Option** (verified in `xla/xla.proto` at v1, field 476; default 1 in `xla/debug_options_flags.cc:224`): "Maximum number of candidate configs considered during autotuning non-gemm fusions". With the default, a generic Triton fusion keeps the tile shape the cost model ranked first (`xla/backends/gpu/transforms/config_assigner_pass.cc:193-211`). With 8, the autotuner compiles the cost model's 8 best tilings of each such fusion and keeps the one it measures fastest.

**Effect on fam20** (experiment `topk8`, job 3613627, node v330-007; every output passes the oracle with the same ratios to the bound as v1):

| Shape B x H x S x S x D | v1 µs | With the option µs | Speed-up (ABBA halves) | XLA ÷ FlashAttention-2, before → after | XLA compile time, default options → with the option |
|---|---|---|---|---|---|
| 1 x 8 x 139 x 139 x 128 | 67.2 | 65.0 | 1.034 (1.034, 1.035) | 0.69 → 0.67 | 4.5 → 4.7 s |
| 3 x 16 x 199 x 199 x 128 | 163.9 | 155.8 | 1.052 (1.054, 1.052) | 1.29 → 1.23 | 4.7 → 7.3 s |
| 2 x 8 x 571 x 571 x 128 | 329.9 | 259.2 | 1.273 (1.273, 1.275) | 1.43 → 1.13 | 5.2 → 5.5 s |
| 4 x 6 x 2048 x 2048 x 128 | 2616.7 | 2095.1 | 1.249 (1.250, 1.249) | 1.33 → 1.07 | not separable: 28.7 s as the first compile of its job (see below) |

- "XLA ÷ FlashAttention-2 after" is the pairing ratio divided by the speed-up; the expert was not in this run.
- Compile time is XLA's own (`xla_compile_wall_s` of the compile record), one compile each. "Default options" is experiment `mof_flags`, compiled in the same job on the same node after it had compiled before; neither side is seeded, so both tune the five GEMMs. The option adds 0.3 to 2.6 s for the two softmax fusions. At S = 2048 the compile with the option was the first of its job and took 28.7 s; first compiles of other jobs at that shape took 20.1 to 27.2 s without the option, so no cost is visible there either. Candidate c1 with the option compiled at S = 2048 in 5.3 s on a warm node (one fusion measured).
- **Correction (2026-11-25, after job 3613977).** This section first gave process wall times here (32.8 → 10.4, 10.9 → 12.9, 11.7 → 11.1, 33.9 → 113.4 s) and read the 113 s as the cost of timing 16 more kernels on 201 MB tensors. That was wrong. The first process of a job on a node takes 80 to 110 s longer to start, whatever it compiles (seen in six jobs; the Python environment and the plugin are read from the shared file system), and the largest shape is first in the jobs' lists. The 80 s were never the option's.
- The A/A deviation of this protocol is 0.42% overall and 0.64% per half (`versions/v1/timing_noise/timing_noise.json`); all four speed-ups are outside it in both halves.
- At S = 571 and S = 199 one tuned GEMM kernel also differs from v1's (`gemm_fusion_dot_5`, `gemm_fusion_dot_8`): an exp compile is never seeded with v1's autotune cache. Those kernels' times are equal on both sides within 1% (per-kernel table below), so the speed-up is the softmax fusions'.

Per kernel, the two softmax fusions only (the five GEMMs are unchanged within 1%):

| Shape | ds fusion: v1 tile, warps → µs | with the option | ph fusion: v1 tile, warps → µs | with the option |
|---|---|---|---|---|
| 139 | [2,1,256], 2 → 8.1 | [1,2,256], 2 → 8.1 | [1,8,256], 4 → 8.7 | [1,2,256], 2 → 6.9 |
| 199 | [1,2,8,256], 4 → 28.8 | [1,1,4,256], 2 → 20.2 | [1,1,4,256], 2 → 17.0 | same → 16.6 |
| 571 | [2,8,1,1024], 8 → 92.9 | [1,1,1,1024], 2 → 33.7 | [1,1,8,1024], 8 → 39.7 | [1,1,1,1024], 2 → 27.6 |
| 2048 | [1,1,8,2048], 8 → 737.9 | 2 rows, 4 warps → 445.5 | [1,1,1,2048], 4 → 550.3 | 2 rows, 4 warps → 322.5 |

(Tiles with the option are read from the kernels' grid and block sizes; at 2048 three tilings with 2 rows per CTA tie within 2% in the autotuner's log.)

**Why the first choice is poor: the cost model cannot tell the tilings apart.** Experiment `topk8_logs` (job 3613823, compile only) wrote the cost model's 8 best tilings with their predicted times (`inspect/experiments/topk8_logs/costmodel_<shape>.txt`) and the autotuner's measured times (`autotune_<shape>.txt`):

| Fusion | Cost model's prediction for the 8 tilings | Autotuner's measurement of the same 8 |
|---|---|---|
| 2048, ph | 264.3 µs for every one | 331 to 557 µs; fastest: 2 rows per CTA, 4 warps; the tiling v1 uses is the slowest |
| 2048, ds | 397.7 µs for every one | 464 to 741 µs; fastest: 2 rows, 4 warps; the tiling v1 uses (8 rows, 8 warps) is the slowest |
| 571, ph | 13.97 or 14.04 µs | 36.9 to 58.7 µs; fastest: 1 row, 2 warps |
| 571, ds | 21.08 or 21.17 µs | 44.7 to 103.8 µs; fastest: 1 row, 2 warps |
| 199, ph | 5.05 µs for every one | 23.9 to 63.8 µs; fastest: 4 rows, 2 warps; 8-warp tilings are 1.8 to 2.7 x slower |
| 199, ds | 7.61 µs for every one | 27.6 to 80.6 µs; fastest: 4 rows, 2 warps; 8-warp tilings are 2.0 to 2.9 x slower |
| 139, ph | 0.42 to 0.47 µs | 13.0 to 14.7 µs; fastest: 2 rows, 2 warps |
| 139, ds | 0.63 to 0.71 µs | 14.3 to 16.7 µs; fastest: 4 rows or 2 heads x 1 row, 2 warps |

The model charges each tiling the same read and write time (bytes over the device's nominal bandwidth) and a compute term that does not depend on the tile, so the candidates tie, or differ by a fraction of a percent, and the order of the search decides (`xla/service/gpu/model/gpu_indexing_performance_model.cc:786-960, 1208-1250`). On the device the tilings differ by 1.1 to 2.9 x. (The autotuner's times are its own profiling runs at free clocks and include launch overhead; only their ratios inside one fusion are used here. The model's absolute predictions are also low for the small shapes, under 1 µs at S = 139, where a kernel takes 7 to 9 µs under ncu.) Across these four shapes the fastest tilings hold 512 to 4096 elements per CTA on 2 or 4 warps (8 to 32 elements per thread), and tilings on 8 warps are always slower; four shapes are too few to state that as a rule.

**What this is not.** It is not a change to the compiler, and under this experiment's rules it is not a candidate: the option exists. Its numbers are on training shapes only; it has not been through the merge gate (no round-evaluation set, no cumulative or model suite, no fresh-autotune repeats).

**If it were made the default** (a decision for the user, because it changes a rule both stacks share): it would be a one-line policy change, or a rule such as "measure the cost model's best tilings when their predicted times tie". It changes autotuning, so every gate measurement would need `--fresh-autotune`, and every compile that holds a generic Triton fusion measures up to 7 more tilings of it (here 0.3 to 2.6 s for two fusions; a model with many such fusions pays this for each).

## T2. Options that do not help (recorded so that they are not tried again)

| Experiment | Option | Result on fam20 |
|---|---|---|
| `mof_flags` | `xla_gpu_experimental_enable_same_shape_multi_output_fusion=true xla_gpu_unsupported_enable_triton_multi_output_fusion=true` | No change to the softmax fusions (deviceless: identical program on all four shapes). On the device only a tuned GEMM differs, from the unseeded compile; speed-up 0.999 at S = 571 and 0.995 at S = 2048, inside or at the edge of the noise |
| `p_once_barrier` (edited module, not an option) | softmax computed once behind `stablehlo.optimization_barrier`, kept as an f32 S x S tensor | 8 kernels; speed-up 0.925, 0.975, 1.022, 0.867 at S = 139, 199, 571, 2048: slower where it matters |
| `no_softmax_rewriter` | `xla_disable_hlo_passes=triton-softmax-rewriter` | 9 kernels (the softmax part becomes three reduce fusions and one loop fusion of the native emitters); speed-up 0.901, 0.969, 1.123, 1.018: slower at the two small shapes, faster at the two large ones only because v1's Triton kernels run with poorly chosen tiles there. With measured tiles (T1) the Triton kernels are faster at every shape (`diagnosis.md` section 8) |

## T3. All GEMM tilings measured: `xla_gpu_exhaustive_tiling_search=true`

**Option** (verified in `xla/xla.proto` at v1, field 219; default false). By default the autotuner of GEMM fusions measures a list of default configurations for the device, restricted to the fusion's search space; with the option it measures every configuration of the search space (`xla/backends/gpu/autotuner/triton.cc:175-202`).

**Effect on fam20** (experiment `exhaustive_tiling`, job 3613627, node v330-007; every output passes the oracle with v1's ratios to the bound):

| Shape B x H x S x S x D | v1 µs | With the option µs | Speed-up (ABBA halves) | XLA compile time with the option |
|---|---|---|---|---|
| 1 x 8 x 139 x 139 x 128 | 67.2 | 57.9 | 1.161 (1.163, 1.160) | 84.1 s |
| 3 x 16 x 199 x 199 x 128 | 164.1 | 154.6 | 1.061 (1.063, 1.060) | 89.5 s |
| 2 x 8 x 571 x 571 x 128 | 330.4 | 329.7 | 1.002 (1.001, 1.006) | 74.3 s |
| 4 x 6 x 2048 x 2048 x 128 | 2616.0 | 2576.4 | 1.015 (1.016, 1.015) | 81.2 s |

With the default list the same compiles take 4.5 to 5.2 s of XLA's own time on a node that has compiled before (experiment `mof_flags`, same job); process wall times are about 5.6 s higher on both sides. The softmax kernels are untouched; all of the gain is in GEMM kernels whose chosen tile is not in the default list:

| S | GEMM | v1: output tile M x N, warps, stages → µs | With the option |
|---|---|---|---|
| 139 | three [8,139,128] (the outputs dq, dk, dv) | 16 x 32, 2, 3 → 10.4, 11.6, 11.7 | 32 x 64, 4 or 8, 1 → 8.4, 8.2, 8.5 |
| 139 | two [8,139,139] | 64 x 64, 4, 3 → 8.5, 8.4 | 32 x 32, 4, 4 or 1 → 8.1, 7.9 |
| 199 | three [48,199,128] | 64 x 64, 2, 1 (two) and 128 x 128, 8, 3 → 24.9, 24.9, 24.8 | 128 x 128, 4, 8 or 16, 1 → 22.9, 23.3, 21.9 |
| 199 | two [48,199,199] | 128 x 128, 4, 4 → 22.2, 21.5 | 128 x 128, 4, 2 and 256 x 64, 4, 3 → 20.4, 20.5 |
| 2048 | two [24,2048,2048] | 128 x 128, 4, 4 → 353.2, 348.9 | 64 x 128, 2, 3 → 327.7, 327.1 |

(Tiles from the fusions' `block_level_fusion_config` in the optimized HLO of each compile; times from the same ABBA runs. At S = 571 one GEMM changes its tile and no time changes. At S = 2048 one [24,2048,128] GEMM also moves from cuBLAS, 209.0 µs, to a Triton kernel, 211.7 µs.)

**Reading.** The default list has no good configuration for these GEMMs at the small shapes: 7% to 28% per kernel at S = 139 and 199, and 6% to 7% for the two S x S GEMMs at S = 2048. The winners are not one configuration: they differ by shape and by GEMM, so the four shapes do not support adding a particular entry to the default list. One autotune run is one sample (`references/MEASUREMENT.md` section 9): the per-kernel gains at S = 139 are far outside the 0.42% A/A deviation, but which configuration wins among near-equal ones can change between compiles.

**What this is not.** Not a compiler change and, under this experiment's rules, not a candidate. Numbers on training shapes only; not gated. It was not combined with T1 in one run; the two options act on different kernels (T1 on the two softmax fusions, T3 on the GEMMs), so their gains should add in time, which is not measured.

**If it were made the default**: every compile with a GEMM fusion would take about 16 x longer here (74 to 89 s of XLA compile time against 4.5 to 5.2 s, for five GEMMs). A cheaper form would be new entries in the A100's default list, `xla/backends/gpu/autotuner/triton/default_configs/a100.txtpb` (level L1 of `references/XLA_INTEGRATION.md` section 9, a target-gated table). The list has 30 entries with output tiles of 16, 64, 128 or 256 rows; none has 32 rows, which is what the search picks for all five GEMMs at S = 139 (list entries are clipped to the output's dimensions, which cannot produce 32 rows there). That is evidence from one shape of one family; fam01 (GEMM fp16, at parity) was not run with the option. Like T1, promoting this to a candidate is the user's decision.

## T1 and T3 together

Experiment `topk8_exh` (job 3614059, node v330-016): both options on v1, against v1 in the same ABBA runs; every output passes the oracle with v1's ratios to the bound.

| Shape B x H x S x S x D | v1 µs | Both options µs | Speed-up (ABBA halves) | Product of T1's and T3's speed-ups | XLA compile time |
|---|---|---|---|---|---|
| 1 x 8 x 139 x 139 x 128 | 66.5 | 55.4 | 1.200 (1.199, 1.200) | 1.200 | 82.1 s |
| 3 x 16 x 199 x 199 x 128 | 163.1 | 145.0 | 1.125 (1.124, 1.124) | 1.116 | 87.1 s |
| 2 x 8 x 571 x 571 x 128 | 326.9 | 256.6 | 1.274 (1.274, 1.274) | 1.276 | 74.2 s |
| 4 x 6 x 2048 x 2048 x 128 | 2570.0 | 2033.4 | 1.264 (1.264, 1.264) | 1.268 | 96.9 s |

The two options act on different kernels (T1 on the two softmax fusions, T3 on the GEMMs) and their gains multiply as expected. Geometric mean 1.214, against 1.147 for T1 alone and 1.058 for T3 alone. No source change; training shapes only; the compile time is T3's.


## T1 and T3 on top of candidate c1, and what it shows about T3

Experiment `c1_topk8_exh` (job 3614427, node v330-011, after the freeze of c1; `candidates/c1/post_freeze_experiments/`): the frozen candidate's snapshot with both options, against v1 in the same ABBA runs. Informative, training shapes only; every output passes the oracle.

| Shape B x H x S x S x D | v1 µs | c1 with both options µs | Speed-up (ABBA halves) | c1 alone | c1 with T1 | XLA compile time |
|---|---|---|---|---|---|---|
| 1 x 8 x 139 x 139 x 128 | 65.5 | 48.7 | 1.345 (1.350, 1.345) | 1.101 | 1.117 | 86.6 s |
| 3 x 16 x 199 x 199 x 128 | 161.4 | 129.4 | 1.247 (1.246, 1.248) | 1.163 | 1.154 | 90.3 s |
| 2 x 8 x 571 x 571 x 128 | 325.4 | 236.1 | 1.378 (1.378, 1.376) | 1.243 | 1.378 | 75.6 s |
| 4 x 6 x 2048 x 2048 x 128 | 2551.6 | 2183.5 | **1.169** (1.168, 1.168) | 1.309 | 1.370 | 105.5 s |
| Geometric mean | | | 1.282 | 1.201 | 1.249 | |

**At the largest shape the three together are slower than c1 alone.** The cause is one autotuning decision of this compile. The two S x S GEMMs (`gemm_fusion_dot_5` and `_7`, [24,2048,2048]) in the three compiles made with the exhaustive search so far:

| Compile | Blocks x threads chosen for the two GEMMs | Their times µs | v1's default in the same run (6144 x 128) |
|---|---|---|---|
| `exhaustive_tiling` (v1 + T3) | 12288 x 64 | 327.7, 327.1 | 353.2, 348.9 |
| `topk8_exh` (v1 + T1 + T3) | 12288 x 64 | 323.8, 322.4 | 337.7, 332.7 |
| `c1_topk8_exh` (c1 + T1 + T3) | 49152 x 64 | **498.1, 495.9** | 334.9, 327.9 |

**What the autotuner sees** (experiments `exh_logs_a` and `exh_logs_b`, job 3614917: two more compiles of this shape on v1 with the option and with `xla_dump_autotune_logs_to`; compile and oracle check only). The search times about 500 configurations for each S x S GEMM and about 860 for each of the other three. Each gets one warm-up run and the mean of 3 timed runs (`xla_gpu_autotune_num_timed_runs`, default 3, `xla/xla.proto` line 664 at v1; `xla/backends/gpu/autotuner/gpu_profiler.cc`). Its timings of three configurations of the S x S GEMMs, two compiles and two GEMMs of one shape, µs:

| Output tile M x N, block K, stages, warps | Blocks x threads | The autotuner's four timings | Rank among about 490 | The same kernel in the timed program |
|---|---|---|---|---|
| 32 x 64, 32, 3, 2 | 49152 x 64 | 290.8, 293.2, 289.8, 289.8 | 2, 1, 1, 1 | 496 to 507 |
| 64 x 128, 32, 3, 2 | 12288 x 64 | 287.7, 300.0, 297.0, 295.9 | 1, 2, 2, 2 | 322 to 328 |
| 128 x 128, 32, 4, 4 (v1's choice from the default list) | 6144 x 128 | 343.7, 336.9, 343.0, 333.8 | 17, 12, 17, 11 | 328 to 353 |

- **To the autotuner the first two tiles are equal** (within 1% to 3%, repeatably), so which one a compile keeps is a coin flip. Five compiles so far: the 64 x 128 tile for both GEMMs twice (`exhaustive_tiling`, `topk8_exh`), the 32 x 64 tile for both twice (`c1_topk8_exh`, `exh_logs_b`), one of each once (`exh_logs_a`).
- **In the program they are not equal.** The kernel with the 32 x 64 tile takes 1.5 times as long as the other. The autotuner's timing of that one configuration is about 210 µs lower than the kernel's time in the program, where its timings of the other two are within 0% to 10%.
- **The timing protocol is not what is wrong.** Job 3614939 (`tacc/wall_probe.py`, `inspect/experiments/wall_probe.json`) ran four compiled programs of this shape in a plain process without the profiler, 300 synchronised calls each, three rounds interleaved, and then profiled them with the clock left free and with the clock locked:

  | Program (tile of the two S x S GEMMs) | Host wall time per call, three rounds, µs | Sum of ncu's kernel times, clock free / locked, µs |
  |---|---|---|
  | v1 (6144 blocks, default list) | 3129, 3137, 3137 | 2571 / 2572 |
  | 64 x 128 for both (12288 blocks) | 3057, 3073, 3089 | 2547 / 2564 |
  | 32 x 64 for both (49152 blocks) | 3478, 3504, 3492 | 2904 / 2923 |
  | one of each | 3301, 3262, 3267 | 2728 / 2742 |

  The program with the small tile is 0.42 ms per call slower than the one with the larger tile in plain runs, and ncu's kernel times account for 0.36 ms of it; the mixed program lies halfway. The GPU's graphics clock was 765 MHz in every sample of every run, with and without ncu and with either clock setting, so on that node the locked clock is what a normal run gets.
- **Why the autotuner times that configuration so low is not established.** Its measurement runs the kernel alone in a module of its own; nothing here says which difference from the program matters.
- A smaller search is not immune in principle: T1 measures eight tilings of each softmax fusion in the same way, and v1's default list has 30 GEMM configurations. Where both timings exist they agree: v1's two softmax tiles and the two winners of T1 at S = 2048 within 4% (`topk8_logs` against the timed runs), and v1's GEMM tile above.

**Consequence.** With the option, a compile of this shape ends up 2% faster than v1 or 11% slower (plain-run wall time: 3073 or 3492 µs against 3137), at random. T3's gains in the tables above each come from one compile and are real only where the search's winner is also the faster kernel in the program, which the search cannot tell. The cheaper form, new entries in the A100's list, keeps the search small but meets the same question for every entry it adds: an entry belongs in the list only if it is faster in the program, not only in the autotuner's timing.
