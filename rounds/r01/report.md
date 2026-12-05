# Round r01 report

**Outcome: one candidate, accepted.** Candidate c1 passed the merge gate (`ELIGIBLE_FOR_HUMAN_REVIEW`). The owner of the XLA part approved it on 2026-11-26 (M7), and it is version **v2**: commit `5ece36e69fb9` on `evolve/main`, tag `v2`. Strategies B and E (the softmax tile) were weighed and not built; C was found unstable; D was not attempted. The round is closed.

Written by the agent that ran the round. Every number comes from a record in this directory or in `versions/`; section 10 says where. The full side-by-side account of the strategies is `strategies.md`; the hardware account is `hardware_view.md`.

## 1. The round

- **Corpus batch 1** of the A100 corpus (`inputs/batches.json`, entry r01; manifest `manifest.json`), two contract families:
  - **fam01, GEMM, fp16:** expert units from CUTLASS (`E1_cutlass47_cfg0` to `cfg3`); training shapes 43 x 2552 x 24, 1775 x 4320 x 952, 2048 x 2048 x 2048 (normal and scaled) and 3277 x 184 x 56.
  - **fam20, attention forward and backward, fp16:** expert unit FlashAttention-2 (`E1_fa2_fwdbwd`); training shapes B x H x S x S x D = 1 x 8 x 139 x 139 x 128, 3 x 16 x 199 x 199 x 128, 2 x 8 x 571 x 571 x 128 and 4 x 6 x 2048 x 2048 x 128 (normal and scaled).
  - Round evaluation set: seed 20262124, 6 shapes per family, opened once, for c1 (`eval_sets/seed20262124.json`).
- **v_r = v1** = `openxla/xla@97b8433b3ed8`, built from source with the jax release's CUDA 12 flags, on an NVIDIA A100-PCIE-40GB of Lonestar6. All times are GPU kernel times at the base clock (765 MHz), cold caches, ABBA, ratios formed inside one run.

## 2. Pairing (S1b)

`pairing/pairing_table.json`; r_fast = t_XLA / t_fastest reference, r_expert = t_XLA / t_expert (EXPERT_EVIDENCE §3).

| Family | Outcome | Geomean r_fast | Geomean r_expert | Per shape |
|---|---|---|---|---|
| fam01 GEMM | **parity** (a regression check, not training material) | 0.907 | 0.782 | XLA is faster than the CUTLASS units on average |
| fam20 attention | **gap, readable** | 1.165 | 1.143 | XLA v1 / FlashAttention-2 = 0.69, 1.29, 1.43, 1.33 at S = 139, 199, 571, 2048 |

## 3. Gaps and tuning opportunities (S2 to S4)

`diagnosis.md`, `gaps.json`, `tuning_opportunities.md`.

| Gap | Class | What | Route | Outcome |
|---|---|---|---|---|
| r01-g1 | graph/fusion, readable | the softmax runs as two sibling kernels that both read the S x S scores; the backward one recomputes the softmax | candidate c1 (a pass change) | **accepted as v2** |
| r01-g2 | backend-selection/configuration | the tile of these Triton fusions is never measured, and the cost model gives every whole-row tile the same estimate | tuning opportunity T1 (`xla_gpu_fusion_autotune_top_k_configs=8`): recorded, not patched | **not promoted** (the user's decision of 2026-11-26) |
| r01-g3 | graph/fusion | four S x S tensors go through device memory, where the expert keeps them on chip | a fused attention kernel (a new fusion kind or kernel) | **not attempted** |
| r01-g4 | backend-selection/configuration | XLA's cost model has no occupancy term for reduction fusions | strategy E: a tile rule in the cost model, designed and simulated (3.4% from the best tile on XLA's own candidate lists) | **not built** (the user's decision of 2026-11-26) |

Tuning opportunities: T1 above; T2, options that do not help (recorded so they are not tried again); **T3**, `xla_gpu_exhaustive_tiling_search=true`: 1.16, 1.06, 1.00, 1.02 on the training shapes at 15 to 20 times the compile time, and **unstable**: at S = 2048 the autotuner cannot tell two GEMM tiles apart, and in 2 of 5 compiles it keeps the one that is 11% slower than v1 in the program. Not promoted.

## 4. Candidate c1

- **Mechanism.** The two softmax kernels of the attention backward pass read the same scores and write outputs of one shape. XLA's multi-output fusion merges such siblings for loop and input fusions but skipped generic Triton fusions; c1 adds that case. The two become one kernel with two outputs: the scores are read once and the softmax is computed once. Gap r01-g1.
- **Diff.** Branch `r01/c1-triton-sibling-mof`, commit `8f93b5c96f37`, one commit on v1: 8 files, +546/-15 (348 lines of compiler code and build rules, 198 lines of tests: 5 new unit tests, 4 of them negative). Rung L3 (a pass change) with an L2 predicate change. No new option, opcode or fusion kind. Autotuning unchanged. Patch sha256 `5e45be82...2113c6`. 0 build-fix attempts, 0 design revisions; 1 of the round's 3 candidates.
- **Gate** (`candidates/c1/decision.md`, `gate.json`):

  | Condition | Result |
  |---|---|
  | M1 build and tests | pass: 13 gate steps |
  | M2 correctness | pass: 22 kernel workloads and 12 models, 0 new failures; 1 evaluation shape (S = 417) fails the oracle at v1 too, with a bit-identical output, and is excluded and reported |
  | M3 reach | pass: fam20, 6 evaluation shapes changed (5 needed) |
  | M4 gain | pass: geometric mean **1.127** over the 5 timed evaluation shapes, 95% interval 1.064 to 1.213; the capability condition fails, as expected (c1 adds no capability) |
  | M5 hard limit | pass: no workload slower; worst ratio candidate / v_r 0.967 (S = 1381), the same against v1 |
  | M6 kernel review | nothing to review: no model's program changed |
  | M7 approval | **approved** by the owner of the XLA part, 2026-11-26 (ledger `user_decision`) |

  Per evaluation shape: 1.099 (S = 129), 1.083 (130), 1.137 (1023 x 1024), 1.296 (1024), 1.035 (1381). Training shapes, re-timed in the gate: 1.099, 1.167, 1.247, 1.309.
- **Design score** at the final stage 3.25 of 4, below the 3.3 bar (`REVISE_DESIGN`); by the gate's rules it went to the user with the decision and did not change the verdict.
- **Costs.** One more S x S buffer is alive during the merged kernel: +10% to +29% buffer memory on the attention programs (no gate condition covers memory). Compile time x1.17 (median over the changed workloads, seeded compiles of about 1 s).

## 5. Why c1 is faster

The full argument is `hardware_view.md` section 7; in short:

- c1 removes the work v1 repeats: the second read of the S x S scores (201 MB at S = 2048) and the second softmax computation. The softmax kernels are limited by memory bandwidth (3 to 5 thread instructions per byte against at most about 7 the A100 issues per byte DRAM delivers at 765 MHz; 77% to 87% of DRAM's peak), so 20% fewer bytes take about 20% less time. At small shapes the gain is one kernel's fixed cost, paid once instead of twice.
- **Not luck:** both effects were predicted before c1 was timed (about 7 µs at S = 139, measured 6.4 to 6.9; about 150 µs at S = 2048, measured 186); with the tile held fixed the merged kernel is faster at every training shape (whole program 1.08 to 1.10 times); the saved share of the softmax time falls from 46% at S = 139 to 24% at S = 2048, as the two costs predict; the counters show 0.195 GB less traffic per call, about one S x S tensor.
- **Where luck enters:** the tile XLA's cost model gives the merged kernel. S = 1024's 1.296 is mostly v1's bad tile there; S = 1381's 1.035 is c1's. Over the evaluation shapes the draws nearly cancel (about 1.02 times, indicative), so **A's own gain is about 1.1 times**.

## 6. The other strategies (informative runs, not gates)

From `strategies.md` section 8, judged by the two conditions agreed with the IREE part (faster than v1 on the evaluation shapes; no regression on anything seen).

| Strategy | Evaluation shapes, geomean (95% interval) | No regression | Decision |
|---|---|---|---|
| A: c1 | 1.127 (1.064 to 1.213), its gate | yes | **merged as v2** |
| B: measure 8 softmax tiles (T1) | 1.052 (1.014 to 1.109) | yes (worst model 1.011) | recorded, not promoted |
| A + B | 1.151 (1.066 to 1.250) | not as measured: model L3_17 1.051, from a convolution re-picked by fresh autotuning, unconfirmed | not built |
| C: search all GEMM tiles (T3) | not run | **no:** 11% slower than v1 in 2 of 5 compiles | negative |
| D: fused attention kernel | not attempted | | left for a later round |
| E: occupancy rule in the cost model | not built; simulated only | | recorded design |

## 7. Version v2 (S9)

S9 integrated c1 unchanged: v2 is commit `5ece36e69fb9` on `evolve/main`, whose tree is identical to c1's `8f93b5c96f37`. It was built by job 3617329 in 2 min, and its binaries are bit-identical to c1's gate build. It is registered in `versions/v2/manifest.json`.

All 34 workloads the gate required (`suite.py required r01`) were rerun with v1 and v2 side by side. Jobs 3617330 to 3617332 wrote to `versions/v2/cumulative`, 2026-11-27.

- **Correctness:** 33 pass on both sides. `fam20/2x8x417x417x128` fails the oracle at v1 and v2 alike, with the same ratio 1.320 to the bound; it is v2's one known failure (`versions/v2/known_failures.json`).
- **What changed:** the 11 attention workloads. The 11 GEMM workloads and the 12 models compile to the same program as v1 (identical `program_sha256`), so they were not timed.
- **Timing, v1 / v2,** cold, base clock, both ABBA halves agreeing within 0.005:

  | Shape (B x H x S x S x D) | v1 (µs) | v2 (µs) | Speed-up |
  |---|---|---|---|
  | 1 x 8 x 129 x 129 x 128 | 67.5 | 61.8 | 1.095 |
  | 1 x 8 x 139 x 139 x 128 | 67.2 | 61.1 | 1.098 |
  | 2 x 8 x 130 x 130 x 128 | 73.2 | 67.4 | 1.086 |
  | 3 x 16 x 199 x 199 x 128 | 163.9 | 140.5 | 1.167 |
  | 2 x 8 x 571 x 571 x 128 | 330.2 | 265.1 | 1.246 |
  | 4 x 6 x 1023 x 1024 x 128 | 672.8 | 590.5 | 1.137 |
  | 4 x 6 x 1024 x 1024 x 128 | 710.0 | 547.3 | 1.300 |
  | 2 x 8 x 1381 x 1381 x 128 | 1086.0 | 1049.3 | 1.035 |
  | 4 x 6 x 2048 x 2048 x 128 | 2617.2 | 1999.7 | 1.309 |

  The geometric mean over all 9 timed shapes is **1.16**. Every ratio is within 0.005 of the gate's.

No kernel regression was reviewed or appended to `known_regressions.json`.

## 8. Worst per-workload ratio

The worst ratio is **1.035 (v2 is 3.5% faster)** at 2 x 8 x 1381 x 1381 x 128, which is the gate's worst shape (0.967 as candidate / v_r). No workload is slower than v1. The workloads whose program is unchanged have ratio 1 by identity.

## 9. Effort

Round r01, from 2026-11-25 to 2026-11-27 (`versions/usage/usage_ledger.jsonl`, checkpoint "S9 v2"):

- **Agent:**
  - Evolution: 354.5 M tokens. Of these, 5.6 M were uncached input or cache writes and 1.87 M were output, over 937 calls.
  - Framework: 109.5 M tokens. Review and questions: 49.5 M tokens.
  - Active time: 48.0 h.
- **Cluster (allocation ASC26098):**
  - development queue: 9 jobs, about 0.7 node-hours;
  - gpu-a100-small queue: 57 jobs, about 31.4 A100 node-hours, with about 30 h spent waiting in the queue.
- **The agent's delay:** the runs finished at 02:15 CST on 2026-11-27, and the agent did not notice until 12:44 CST (ledger `agent_delay`). The cause was a wait loop whose exact text match the TACC login banner broke. No measurement was affected.

## 10. What is not established

- **Reach beyond one family.** c1 changes the attention family only; no model of the suite contains the pattern it merges.
- **Transfer to families the experiment has not seen.** Only the held-out evaluation at the very end can show it.
- **Behaviour at a free-running clock.** Every time is at the base clock (765 MHz). A higher clock speeds up arithmetic but not device memory, so the instruction part of c1's gain would count for less there, and the gap to the compute-bound expert would likely be larger.
- **The tile c1's kernel gets on a new shape.** Nine timed shapes show 1.035 to 1.31 times and no loss; a shape where the cost model's tile is worse than at S = 1381 is not excluded.
- **Memory.** The +10% to +29% buffer cost is measured on single attention programs; its effect on a whole model with this pattern is not measured.
- **B, E and D** were not built, so none of their numbers is a gate result.

## 11. Integrity notes

- **Rule broken once** (2026-11-25 22:46 UTC, ledger `protocol_deviation`): the agent read the IREE part's round-1 reviews and part of a decision record, which PROTOCOL §2 puts off limits during the XLA run. Told to the user the same evening; nothing from it was used. Any later round or held-out evaluation involving fam15 must cite it and rest on XLA evidence only.
- **IREE results shown by the user** (2026-11-26, ledger `protocol_note`): screenshots containing two IREE round-3 speed-ups; not used.
- **Corrections** (ledger `correction`): condition 1 of B and A + B recomputed on every changed evaluation shape (the first version counted only the attention shapes: B 1.072 → 1.052, A + B 1.187 → 1.151; no verdict changed); the wording of c1's mechanism in `hardware_view.md` and `strategies.md` (the backward kernel re-reads the scores and recomputes p; it never read p back; no number changed).
- **Harness mistake** (ledger `harness_mistake`): two jobs timed B's model L3_45 at once into the same files; the record is intact and a clean re-measurement agrees.

## 12. Records

| What | Where |
|---|---|
| Inputs and pairing | `manifest.json`, `pairing/`, `eval_sets/seed20262124.json` |
| Triage | `inspect/`, `diagnosis.md`, `gaps.json`, `tuning_opportunities.md` |
| Proposal and review | `proposals/` and, in `candidates/c1/`, `proposal_final.json` and `proposal_final.review.json` |
| Candidate c1 | `candidates/c1/`: `c1.patch`, `freeze.json`, `build_and_tests/`, `correctness.json`, `workloads.json`, `timing/`, `gate.json`, `decision.md`, `integrity_final.md` |
| Strategy runs | `cohort_eval/`, `candidates/c1/post_freeze_experiments*`, `strategies.md`, `hardware_view.md` |
| Version v2 | `versions/v2/` (`manifest.json`, `SHA256SUMS`, `known_failures.json`, `cumulative/`), `versions/ledger.jsonl` |
| Cumulative suite | `suite/cumulative.json`, 22 workloads after this round |
| Ledger | `ledger.jsonl`, every stage, job, correction and decision |
