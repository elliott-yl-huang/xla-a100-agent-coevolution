# Round r01: diagnosis (S2 to S4)

XLA v1 = `openxla/xla@97b8433b` (snapshot `v1`), NVIDIA A100-PCIE-40GB, Lonestar6. Training workloads only (`rounds/r01/manifest.json`): fam01 (GEMM fp16) and fam20 (attention forward + backward fp16). The round-evaluation set is sealed. All times are GPU kernel times at the A100's base clock (`ncu --clock-control base`, cold caches, median of 20 calls over both ABBA halves); they are not comparable with times taken at free clocks.

Status: complete for gaps r01-g1 to r01-g3 (2026-11-25). Three option experiments were still running when sections 1 to 7 were written (`exhaustive_tiling`, `no_softmax_rewriter`, `no_softmax_rewriter_mof`, and two shapes of `mof_flags`); their results are in section 8, appended the same day, and the cells of section 5 that said "running" now point there. None of them tests a claim that a gap or the proposal rests on; section 8 says what they add.

## 1. Evidence

| What | Where |
|---|---|
| Pairing, all sides in one ABBA session per shape | `rounds/r01/pairing/pairing_table.json`, `pairing/runs/` (job 3613526, node v330-024) |
| Expert mechanism with source citations | `rounds/r01/inspect/fam20/expert.md` |
| XLA v1's program, configurations, per-kernel times, PTX facts | `rounds/r01/inspect/fam20/xla.md`, `inspect/fam20/xla_v1/<shape>/` |
| What existing options do to the program, without a device | `rounds/r01/inspect/experiments/deviceless_v1/` (job 3613648) |
| Option and module experiments, timed against v1 | `rounds/r01/inspect/experiments/<name>/` (list: `experiments/knobs.tsv`) |
| Timing noise floor of this protocol | `versions/v1/timing_noise/timing_noise.json`: A/A runs deviate by at most 0.42% overall and 0.64% per half |
| Autotune noise floor | `versions/v1/autotune_noise.json`: 2 of 8 workloads compile differently from empty caches (`fam01/2048x2048x2048` in its cuBLASLt choice, `fam20/3x16x199x199x128` in three Triton GEMM kernels) |

Reproduction of the symptom: `sbatch -t 02:15:00 --export=ALL,FAMILIES="fam01 fam20",XLA_SNAP=v1,PAIR_OUT=$PWD/rounds/r01/pairing tacc/pair_families.slurm` (`tools/pair.py run <wid> --xla <v1 snapshot> --out rounds/r01/pairing` per workload).

## 2. fam01, GEMM fp16: no gap

| Shape M x N x K | XLA v1 µs | Best CUTLASS configuration µs | cuBLAS µs | XLA ÷ fastest | XLA's kernel |
|---|---|---|---|---|---|
| 43 x 2552 x 24 | 7.4 | 12.1 | 8.4 | 0.89 | Triton GEMM fusion |
| 3277 x 184 x 56 | 8.5 | 13.6 | 12.2 | 0.70 | Triton GEMM fusion |
| 2048 x 2048 x 2048 | 130.6 | 136.2 | 128.6 | 1.02 | cuBLASLt |
| 1775 x 4320 x 952 | 148.4 | 145.2 | 137.8 | 1.08 | cuBLASLt + one loop fusion |

Outcome `parity` (geomean 0.91 against the fastest reference, 0.78 against the best CUTLASS configuration). XLA's autotuner already picks between its Triton kernel and cuBLASLt per shape, and the open-source Ampere kernel is not faster than either. Nothing to explain; the family is a regression check for this round's candidates (its programs must stay identical or not get slower).

## 3. fam20, attention forward + backward fp16: the symptom

| Shape B x H x S x S x D | XLA v1 µs (kernels) | FlashAttention-2 µs (kernels) | cuDNN SDPA µs | XLA ÷ expert | Label |
|---|---|---|---|---|---|
| 1 x 8 x 139 x 139 x 128 | 66.1 (7) | 95.3 (5) | 88.3 | 0.69 | XLA fastest |
| 3 x 16 x 199 x 199 x 128 | 162.3 (7) | 125.8 (4) | 140.7 | 1.29 | gap, readable |
| 2 x 8 x 571 x 571 x 128 | 325.6 (7) | 227.0 (5) | 242.6 | 1.43 | gap, readable |
| 4 x 6 x 2048 x 2048 x 128 | 2551.2 (7) | 1917.7 (4) | 2512.0 | 1.33 | gap, readable |

Both ABBA halves agree on every ratio (pairing table, `r_fast_cold_halves`), and every ratio is far outside the 0.64% A/A deviation. The expert is the fastest side on the three gap shapes, so the gap is readable. Corpus units: K0141 to K0172 (FlashAttention backward instantiations for sm_80); the timed instantiation is the fp16 form of K0147's template (`inspect/fam20/expert.md` §1).

## 4. Mechanisms side by side

| | FlashAttention-2 (expert) | XLA v1 |
|---|---|---|
| Kernels | forward, `dot_do_o`, one backward kernel, `convert_dq` | 5 GEMMs and 2 softmax fusions, one kernel each |
| S, P, dP, dS | f32 registers and fp16 shared-memory tiles of 64 x 128; never in global memory (`flash_bwd_kernel.h:466-475, 536, 560-595`) | s, dp, ds and ph are four fp16 S x S tensors in global memory (201 MB each at 4x6x2048) |
| Softmax | once per tile, from the forward's stored log-sum-exp (`flash_bwd_kernel.h:536`); P then feeds dV and, through dS, dQ and dK | twice: once inside the ds fusion and once inside the ph fusion (`inspect/fam20/xla.md` §2) |
| Row sum of the softmax backward | Σ_d dO·O from a small S x D kernel (`flash_bwd_preprocess_kernel.h:36-49`) | Σ_j dp·p over the S x S product, inside the ds fusion |
| The three gradient products | in the same CTA, from tiles already in shared memory (`flash_bwd_kernel.h:635-636, 655-656, 689-690`) | three GEMM kernels; dq and dk each read ds from memory, dv reads ph |
| GEMM code | `mma.sync` 16x8x16 with `cp.async` staging | the same instructions in XLA's Triton GEMM kernels (64 `mma.sync`, 45 `cp.async` per kernel) |

Where XLA's time goes at 4x6x2048x2048: 1274 µs in the five GEMMs, 1276 µs in the two softmax fusions. The expert's backward kernel does the five products and the softmax arithmetic in 1350 µs, and its forward (which XLA's op-by-op program does not need) costs 494 µs.

At the smallest shape XLA is ahead because the expert's fixed costs dominate there (split-KV forward plus combine, `dot_do_o`, `convert_dq`: 48 of its 95 µs).

## 5. Experiments before any source change

Each row: the exp side (v1's compiler with the option or the edited module) against v1 in the same ABBA runs, with the oracle check (`tacc/knob_experiments.slurm`, jobs 3613627, 3613628 and 3613823; records under `rounds/r01/inspect/experiments/<name>/`). Speed-up = v1 time ÷ exp time, cold; the two ABBA halves differ by at most 0.003 in every row. The exp compile is never seeded with v1's autotune cache, so a tuned GEMM kernel can differ by autotune noise alone; "softmax kernels" below means the two `__triton` fusions.

| Experiment | What it changes | Program | S = 139 | 199 | 571 | 2048 |
|---|---|---|---|---|---|---|
| `topk8` | `xla_gpu_fusion_autotune_top_k_configs=8`: the 8 best tilings of each Triton fusion are measured | other tiles for the softmax kernels, 7 kernels | 1.034 | 1.052 | 1.273 | 1.249 |
| `p_once_barrier` | edited module: the softmax behind `stablehlo.optimization_barrier`, so it is computed once and kept as an f32 S x S tensor | 8 kernels (softmax; ph with Σ dp·p; ds) | 0.925 | 0.975 | 1.022 | 0.867 |
| `mof_flags` | both multi-output options on | softmax kernels unchanged (deviceless: identical program on all four shapes); a tuned GEMM differs on the device | §8 | §8 | 0.999 | 0.995 |
| `no_softmax_rewriter` | `xla_disable_hlo_passes=triton-softmax-rewriter` | 9 kernels (§8 corrects the count of 8 first written here), native emitters; s is read four times (deviceless) | §8 | §8 | §8 | §8 |
| `no_softmax_rewriter_mof` | the same plus same-shape multi-output | 9 kernels (deviceless; §8) | not run, §8 | not run | not run | not run |
| `exhaustive_tiling` | `xla_gpu_exhaustive_tiling_search=true` (GEMM tiles) | needs the device | §8 | §8 | §8 | §8 |

All exp programs pass the oracle with the ratios to the bound that v1 has (the largest is 0.909, dk at S = 199).

What the two finished experiments say:
- **`topk8`: the tile shape of the softmax kernels is the largest single cause.** With measured tilings the two kernels take 768 µs instead of 1288 µs at S = 2048 and 61 µs instead of 133 µs at S = 571; the GEMMs do not change. The cost model predicts the same time for all 8 tilings it offers, so its first choice is a tie-break (`tuning_opportunities.md` T1). An existing option closes this part: it is a tuning opportunity, not a patch.
- **`p_once_barrier`: the repeated softmax arithmetic is not what costs.** Computing the softmax once, at the price of an f32 S x S intermediate, is slower at three of four shapes and 13% slower at the largest. At S = 2048 the three kernels that replace v1's two take 1678 µs, against about 1280 µs for v1's two. The kernels are bound by the bytes they move, not by exponentials.

## 6. Gaps

### r01-g1: the softmax is emitted in two sibling kernels that both stream the S x S logits (graph/fusion, readable)

- **Symptom.** In every fam20 workload two `__triton` fusions hold the same softmax and read `gemm_fusion_dot.5` (`inspect/fam20/xla.md` §2): one produces ds, one produces ph. Together they take 25% (S = 139) to 50% (S = 2048) of the program's time. Reproduce: `tools/run_workload.py fam20/4x6x2048x2048x128/normal --side v1=<snapshots>/v1 --out <dir>`, then `optimized_hlo.txt` of the compile record.
- **Workloads.** `fam20/1x8x139x139x128`, `3x16x199x199x128`, `2x8x571x571x128`, `4x6x2048x2048x128` (normal), `4x6x2048x2048x128/scaled`. Corpus units K0141 to K0172.
- **Expert mechanism.** P is computed once per 64 x 128 tile and feeds both gradient paths from registers and shared memory (`flash_bwd_kernel.h:536, 583-595, 635-636`).
- **XLA mechanism.** The softmax fusion has two users; priority fusion fuses it into both (`priority_fusion.cc:756-783`), which is cheaper than keeping an f32 S x S tensor (experiment `p_once_barrier` confirms that choice). The two results are sibling fusions on one operand with outputs of one shape, the case `multi_output_fusion` exists for, but it skips them because they are custom fusions (`gpu_fusible.cc:920-937`).
- **First divergent phase and pass.** P3, `multi_output_fusion`. Priority fusion's copy is not the divergence: after it, a sibling fusion would give one kernel that computes the softmax once and reads s once.
- **Three explanations.**
  1. The two kernels are bound by memory traffic and one read of s is redundant: one kernel with two outputs would move 804 MB instead of 1005 MB at S = 2048. **Chosen**, with its size stated below.
  2. The repeated softmax arithmetic costs: then computing it once would win even with a larger intermediate. Rejected by `p_once_barrier` (0.867 at S = 2048).
  3. The kernels are slow because of their tile shapes. True, and larger than this gap (`topk8`), but it is a different decision (P4) with its own entry, r01-g2. It does not remove the redundant read: with measured tiles the two kernels still move 1005 MB.
- **Size.** The redundant read is 201 of the 1005 MB the two kernels move at S = 2048. At the rate the kernels reach with measured tiles (about 0.76 µs per MB) that is about 150 µs of 2095 µs (7%); at v1's tiles the two kernels run at about 1.2 to 1.4 µs per MB, and what a merged kernel gains depends on the tile the cost model gives it. This is an estimate from byte counts, not a measurement.
- **Counterexample.** fam01 (no generic Triton fusion): the rule must not fire and the program must stay identical. Inside the rule, `fam20/1x8x139x139x128`: the rule fires where XLA already beats the expert; the gain is predicted to be one kernel launch (about 7 µs of 66) and it must not be slower.
- **Proposed rung and rule.** L3 pass change with an L2 predicate change: two generic Triton fusions that are users of one operand, each with one output, the outputs of one shape, not connected, are fused into one multi-output Triton fusion when the cost model finds a tiling for it that is not estimated slower than the two. Rungs below do not reach it: no existing option merges them (`mof_flags`). Rungs above are not needed: the emitter already handles several same-shape outputs. Predicted reach: all fam20 workloads change (7 kernels become 6); fam01 unchanged; M3 through 5 of fam20's 6 round-evaluation shapes.
- **Discriminating experiment.** `p_once_barrier` (explanation 2 against 1), run on all four shapes including the largest tile count (2048) and the unaligned sizes (139, 199, 571); the scaled kind is in the candidate's development check. Work per thread in v1's kernels at S = 2048 (PTX, `inspect/fam20/xla.md` §6): ph fusion 16 elements on 128 threads per row; ds fusion 64 output elements on 256 threads per 8 rows; shared-memory writes of the row reductions are separated from their reads by `bar.sync` (7 and 11 barriers). The merged kernel's mapping is checked in the candidate's test plan (T5), because the experiment cannot build it.
- **Risks.** The same-shape multi-output path of the block-level emitter is experimental upstream. The merged fusion's tile comes from the cost model, whose ranking of such tilings is a tie-break (r01-g2), so its time at default options is not predictable from the design. The patch does not change autotuning.

### r01-g2: the tile shape of a Triton fusion is never measured, and the cost model cannot rank it (backend-selection/configuration)

- **Symptom.** v1's softmax kernels use tiles of 1 to 16 rows on 2 to 8 warps with no pattern across shapes; measured alternatives are 1.1 to 2.9 x faster (`tuning_opportunities.md` T1).
- **First divergent phase.** P4: the tiling search ranks candidates by a cost model that gives all of them the same time (`gpu_indexing_performance_model.cc:786-960, 1208-1250`), and at the default `xla_gpu_fusion_autotune_top_k_configs=1` the configuration assigner does not measure generic Triton fusions (`config_assigner_pass.cc:193-211`).
- **Attribution.** An existing option closes it: 1.03, 1.05, 1.27 and 1.25 x on the four shapes, which is most of the family's gap at the two larger shapes (XLA ÷ expert 1.43 → 1.13 and 1.33 → 1.07). **Tuning opportunity T1: recorded, no patch.** Not derived from the expert's source: the expert has no standalone softmax kernel; its tile shapes are fixed per head dimension by its authors.
- **Alternative explanation, falsifiable.** The speed-up could come from the GEMM kernels that differ in the unseeded compile. Checked per kernel: the GEMMs are equal within 1% on both sides; the softmax kernels carry the whole difference.

### r01-g3: four S x S tensors go through global memory; the expert keeps them in registers and shared memory (graph/fusion and codegen/emitter, readable)

- **Symptom.** XLA's program is seven kernels that hand s, dp, ds and ph to each other through memory (201 MB each at S = 2048); the expert's backward is one kernel over 64 x 128 tiles (`inspect/fam20/expert.md` §6).
- **First divergent phase.** P3: a GEMM fusion holds one dot and elementwise neighbours; no fusion kind holds dot, row softmax and dot together, and a row softmax cannot be the epilogue of a tiled GEMM without the expert's online softmax (running maximum and sum, or the stored log-sum-exp).
- **Attribution.** Rung L4 or L5: an emitter or fusion-kind extension for attention-shaped subgraphs. **No proposal this round**: it is a new kernel abstraction with evidence from one family so far (CLAUDE.md stop condition), and r01-g1 and T1 together are estimated to bring the largest shape to about the expert's time without it (v1 2617 µs → about 1940 µs against 1918 µs; estimate, not measured). It stays open for a later round if attention families show the same structure.
- **What it would be worth.** Not established. At S = 199 and 571 the estimate after r01-g1 and T1 leaves XLA 8 to 18% behind the expert.

### fam01: no gap (section 2).

## 7. Proposed interventions

| Gap | Intervention | Status |
|---|---|---|
| r01-g1 | Candidate c1: sibling multi-output fusion of generic Triton fusions (`proposals/c1.json`, `proposals/c1/`) | goes to design review (S5) |
| r01-g2 | None: tuning opportunity T1 (`tuning_opportunities.md`). Making it a default is a rule change for the user to decide | recorded |
| r01-g3 | None this round | recorded |

To separate c1's own effect from the tile lottery of r01-g2, the candidate is also measured with `xla_gpu_fusion_autotune_top_k_configs=8` on both sides on the training shapes (informative, not a gate run).

## 8. Results that arrived after this was written

Appended 2026-11-25 (jobs 3613627, completed after 1:04:45 on node v330-007, and 3613628, 46:03 on v330-021). Same method as section 5; every exp program passes the oracle with v1's ratios to the bound. Speed-up = v1 time ÷ exp time, cold, with the two ABBA halves in brackets.

| Experiment | S = 139 | 199 | 571 | 2048 |
|---|---|---|---|---|
| `mof_flags` | identical program, not timed | 0.994 (0.993, 0.996) | 0.999 (0.998, 1.000) | 0.995 (0.994, 0.996) |
| `no_softmax_rewriter` | 0.901 (0.902, 0.900) | 0.969 (0.969, 0.972) | 1.123 (1.122, 1.123) | 1.018 (1.019, 1.017) |
| `exhaustive_tiling` | 1.161 (1.163, 1.160) | 1.061 (1.063, 1.060) | 1.002 (1.001, 1.006) | 1.015 (1.016, 1.015) |
| `no_softmax_rewriter_mof` | not run | not run | not run | not run |

**`mof_flags`: no effect on the softmax kernels, as the deviceless compile said.** The only kernels that differ from v1's are tuned GEMMs (the exp compile is not seeded), and the differences of 0.1% to 0.6% are at the edge of the A/A deviation (0.42%). The two existing multi-output options do not merge the two `__triton` fusions: `multi_output_fusion` skips custom fusions whatever the options say. This is the behaviour candidate c1 changes.

**`no_softmax_rewriter`: the native emitters are no better overall, and they show the same thing as `topk8` from the other side.** Without the rewriter the softmax part is four kernels (three reduce fusions and one loop fusion; 9 kernels per call with the five GEMMs), and the logits are read four times. Section 5 said 8 kernels: the listing I read the deviceless compile with missed the fusion with a tuple shape; the deviceless module has the same 9 fusions as the device compile. The softmax part alone, µs (the first two columns are from this experiment's own runs; the third is from experiment `topk8`, another job on another node, where the same program can differ by up to 1.8%):

| S | v1: two Triton kernels, cost model's tiles | Without the rewriter: four native kernels | `topk8`: two Triton kernels, measured tiles |
|---|---|---|---|
| 139 | 16.7 | 24.7 | 15.0 |
| 199 | 45.6 | 50.9 | 36.8 |
| 571 | 132.5 | 96.9 | 61.3 |
| 2048 | 1283.4 | 1239.8 | 768.0 |

At the two large shapes four native kernels that read the logits four times are faster than v1's two Triton kernels that read them twice. That is not what the number of passes over the data predicts; it is what a poor tile predicts (r01-g2). With measured tiles the two Triton kernels are the fastest of the three at every shape. So turning the rewriter off is not a fix, and r01-g2 stays the larger effect; neither changes r01-g1's statement.

**`no_softmax_rewriter_mof` was not run on the device.** I cancelled job 3613628 after `no_softmax_rewriter` so that the node could take the development check of candidate c1. Its deviceless program is identical to `no_softmax_rewriter`'s at S = 199, 571 and 2048; at S = 139 one same-shape multi-output loop fusion goes to the block-level emitter instead. It would not have tested anything the gaps rest on.

**`exhaustive_tiling`: a second tuning opportunity, in the GEMMs, at the small shapes** (`tuning_opportunities.md` T3). By default the GEMM autotuner measures a fixed list of configurations; with the option it measures the whole search space (`xla/backends/gpu/autotuner/triton.cc:175-202`). The softmax kernels are unchanged; the gain is in GEMM tiles outside the default list:

| S | GEMM kernels that changed, µs v1 → option | Configuration v1 → option (tile M x N, warps) |
|---|---|---|
| 139 | three [8,139,128] GEMMs: 10.4, 11.6, 11.7 → 8.4, 8.2, 8.5; two [8,139,139] GEMMs: 8.5, 8.4 → 8.1, 7.9 | 16 x 32, 2 → 32 x 64, 4 or 8; 64 x 64, 4 → 32 x 32, 4 |
| 199 | three [48,199,128] GEMMs: 24.9, 24.9, 24.8 → 22.9, 23.3, 21.9; two [48,199,199]: 22.2, 21.5 → 20.4, 20.5 | 64 x 64, 2 → 128 x 128, 4 or 8 (one 128 x 128 from 8 to 16 warps); 128 x 128 kept with fewer stages, or 256 x 64 |
| 571 | one [16,571,571] GEMM: 35.7 → 35.1 | 64 x 128 → 64 x 64 |
| 2048 | two [24,2048,2048] GEMMs: 353.2, 348.9 → 327.7, 327.1; one [24,2048,128] GEMM moves from cuBLAS (209.0) to a Triton kernel (211.7) | 128 x 128, 4 warps, 4 stages → 64 x 128, 2 warps, 3 stages |

XLA's own compile time is 74 to 89 s with the option, against 4.5 to 5.2 s with the default list on a node that has compiled before (experiment `mof_flags`). This is an existing option, so it is recorded, not patched. It also bears on fam01's parity result: fam01's GEMMs were timed with the default list, and nothing here says whether the exhaustive search would move them (not measured; fam01 is at parity, so there is no gap to explain).

**What this adds to section 6.** Nothing changes in the three gaps. One more recorded tuning opportunity (T3). The smallest shape, where XLA is already ahead of FlashAttention-2 (0.69), is where the GEMM tiles matter most (1.16 x); at the two large shapes, where XLA is behind, the softmax tiles matter most (1.25 to 1.27 x).

## 9. What candidate c1's development timing adds

Appended 2026-11-25 after job 3613977 (candidate c1 against v1 on the four training shapes, with default options and with `xla_gpu_fusion_autotune_top_k_configs=8`; `candidates/c1/s6_dev/findings.md` section 6). Informative, training shapes only, not a gate result. The softmax part alone, µs:

| S | v1: two kernels, cost model's tiles | v1, measured tiles (`topk8`) | c1: one kernel, cost model's tile | c1, measured tile |
|---|---|---|---|---|
| 139 | 16.6 | 15.0 | 10.2 | 8.1 |
| 199 | 45.6 | 36.8 | 22.4 | 22.6 |
| 571 | 132.1 | 61.3 | 66.8 | 41.3 |
| 2048 | 1283.1 | 768.0 | 664.8 | 581.6 |

(Columns 1, 3 and 4 are from job 3613977; column 2 is from job 3613627 on another node, where the same program can differ by up to 1.8%.)

- **r01-g1's size estimate holds where it can be checked.** With measured tiles on both sides the merged kernel saves 186 µs at S = 2048; the estimate from byte counts in section 6 was about 150 µs. It moves its 805 MB at 0.72 µs per MB, the two kernels move their 1007 MB at 0.76. So explanation 1 stands: the redundant read of the logits is most of the gap, and the repeated arithmetic is little.
- **At smaller shapes the merged kernel saves more than the byte count says:** 46% of the softmax part at S = 139, 39% at 199, 33% at 571, 24% at 2048, against 20% from bytes. One kernel fewer is also one launch and one set of fixed per-kernel costs fewer. Section 6 predicted about 7 µs for S = 139; measured 6.4 to 6.9 µs.
- **At default options the candidate gains more than its own effect** (1.10, 1.16, 1.24, 1.31 x for the whole program at S = 139, 199, 571, 2048): the merged kernel is given the tile that v1's second kernel had, and v1's first kernel had a much worse one (92.6 µs at S = 571, 733.6 µs at S = 2048). That part is r01-g2's tile choice falling the candidate's way on these four shapes; section 6 said its time at default options was not predictable from the design. The fusion's own effect, with measured tiles on both sides, is 1.08 to 1.10 x for the whole program (the speed-up of `c1_topk8` divided by that of `topk8`, two jobs).
- **The two interventions overlap.** Whole program against v1: measured tiles alone 1.03, 1.05, 1.27, 1.25 x; the candidate alone 1.10, 1.16, 1.24, 1.31 x; both 1.12, 1.15, 1.38, 1.37 x.
- **The cost model's estimate for the merged fusion** (527.9 µs fused against 662.0 µs unfused at S = 2048, ratio 0.80) has the right sign and about the ratio of the byte counts. Its absolute values are low: 1.3 x for the merged kernel at the tile it chose (664.8 µs measured) and 1.9 x for the two kernels at theirs (1283.1 µs).

