# Round r02 report

**Outcome: one candidate, accepted.** Candidate c1 (strategy A + L of `strategies.md`) passed the merge gate (`ELIGIBLE_FOR_HUMAN_REVIEW`). The owner of the XLA part approved it on 2026-11-29 at 02:40Z (M7), and it is version **v3**: commit `aea7e3a5cf6b` on `evolve/main`, tag `v3`. Strategy B (true fp16 tensor cores) was weighed and not built; C (a layout option alone) is a negative result. The round is closed.

Written by the agent that ran the round. Every number comes from a record in this directory or in `versions/`; section 12 says where. The gate's full account is `candidates/c1/decision.md`; the strategies side by side are `strategies.md`.

## 1. The round

- **Corpus batch 3** of the A100 corpus (`inputs/batches.json`, entry r02, corpus batch b03; manifest `manifest.json`), one contract family:
  - **fam17, Conv2d forward, fp16 inputs, f32 output:** expert units from CUTLASS example 16 (`ampere_tensorop_conv2dfprop`, corpus units K0282 to K0286 and K0289); training shapes N x H x W x C x K x R = 1 x 32 x 32 x 32 x 32 x 3 (normal and scaled), 1 x 131 x 131 x 24 x 56 x 3, 1 x 154 x 154 x 40 x 16 x 5, 30 x 11 x 11 x 120 x 168 x 5.
  - Round evaluation set: seed 20263124, 6 shapes, opened once, for c1 (`eval_sets/seed20263124.json`).
- **v_r = v2** = `5ece36e69fb9` (r01's c1 on v1), NVIDIA A100-PCIE-40GB of Lonestar6. All times are GPU kernel times at the base clock (765 MHz), cold caches, ABBA, ratios formed inside one run.

## 2. Pairing (S1b)

`pairing/pairing_table.json` (job 3618341). **fam17: gap, readable** on all 4 timed shapes; the CUTLASS expert is the fastest side everywhere. XLA v2 / CUTLASS = 1.55, 1.56, 3.01, 2.52 at 32², 131², 154² and 30 x 11²; geometric mean 2.07.

## 3. Gaps and tuning opportunities (S2 to S4)

`diagnosis.md`, `gaps.json`, `tuning_opportunities.md`.

| Gap | Class | What | Route | Outcome |
|---|---|---|---|---|
| r02-g1 | backend-selection/configuration, readable | XLA's GPU `OperandUpcaster` (`gpu_compiler.cc:850-879`) turns every fp16 convolution into f32 x f32; at `precision=HIGHEST` cuDNN may then use only FP32 SIMT kernels, while the expert runs fp16 tensor cores. The layout heuristic picks NCHW for f32 below Hopper, so cuDNN adds its own transposes | candidate c1 (strategy A + L: TF32 for convolutions whose operands are exact in TF32, and NHWC for those) | **accepted as v3** |

- Discriminating experiments (edited modules, `inspect/experiments/`): TF32 alone 1.34 x geometric mean on the training shapes (X4, reproduced by a fresh compile X4b), TF32 + NHWC 1.50 x (X5); fp16 operands alone change nothing, because XLA upcasts them again (X2, X3).
- Tuning opportunity T1, `xla_gpu_force_conv_nhwc=true`: **negative** (0.80 to 0.97), recorded so it is not tried again. No existing option permits TF32 under an explicit HIGHEST, so the gap had no tuning route.

## 4. Candidate c1

- **Mechanism.** On sm_80 and newer, an F32 convolution whose two operands are provably exact in TF32 (widening converts from F16 through value-preserving ops) is lowered from HIGHEST to HIGH, so cuDNN may use TF32 tensor cores; every fp16 value is exact in TF32, so the products are unchanged. Such convolutions also get NHWC. Gap r02-g1.
- **Diff.** Branch `r02/c1-conv-tf32-exact`, commit `b2ac9ff59786`, one commit on v2: 8 files, +599/-0. A new pass (`conv_tf32_exact_precision.{h,cc}`), one condition in `layout_assignment.cc` reading the same predicate, its registration in `nvptx_compiler.cc`, build rules, 13 new tests in two test files. Rungs L3 (analysis and pass) and L2 (a target-gated layout condition). No new option, opcode or fusion kind. **The patch changes autotuning** (it adds algorithms to cuDNN's list), so every gate side tuned afresh. Patch sha256 `be431b28…ca9803`. 0 build-fix attempts, 0 design revisions; 1 of the round's 3 candidates.
- **Design review.** S5 self-scored 3.0, READY_FOR_IMPLEMENTATION. Final stage S = 3.25, REVISE_DESIGN (below the 3.3 bar; every P4 to P8 at least 3; all hard gates pass). P2 and P6 rose to 4; P4, P5, P7 and P8 stayed at 3 (`candidates/c1/decision.md`, design re-score). By the gate's rules a score below the bar goes to the user and does not change the verdict.

## 5. The gate (S7, S8)

`candidates/c1/decision.md`; evaluation set opened after the freeze, three sides (v1, v2, c1), `--fresh-autotune`.

| Condition | Result |
|---|---|
| M1 build and tests | pass: build of the frozen commit and the 4 test targets, executed after the freeze |
| M2 correctness | pass: 45 workloads, 0 new failures; fam20/2x8x417x417x128 fails on all three sides (v2's known failure) |
| M3 reach | pass: 6 of 6 evaluation shapes changed; under rule 5 (MEASUREMENT §9) the confirmed reach is fam17 only |
| M4 gain | pass: G = **2.168** on the 6 evaluation shapes (1.175 to 3.833), bootstrap 95% interval 1.514 to 3.044 |
| M5 hard limit | pass: worst candidate ÷ v2 1.028 (fam01/8102x184x3000, an autotuner choice), worst ÷ v1 1.003 |
| M6 kernel review | pass after review: 4 items, all explained as autotuner choices (L3_29 by a controlled sweep of 5 fresh compiles per side) |
| M7 | approved by the user on 2026-11-29T02:40Z |

Training shapes, re-timed in the gate: 1.024, 1.251, 2.881, 1.393 (geometric mean 1.50, the emulation's 1.50 reproduced by the compiler change).

## 6. Why c1 is faster

- FP32 SIMT on the A100 peaks at 19.5 TFLOP/s; TF32 tensor cores at 156 TFLOP/s (dense, boost clock). Every changed shape now runs one TF32 tensor-core implicit-GEMM kernel (`candidates/c1/kernels_gate.json`).
- The gain follows the share of the call that is convolution arithmetic: 2.5 to 3.8 x where v2's FP32 kernel dominated (2 x 14², 7 x 51², 3 x 242²), 1.18 x where the channel product is small (6 x 197²: C x K = 1536), 1.02 x at 32², where launches and transposes dominate.
- NHWC removes cuDNN's own `nchwToNhwc` and `nhwcToNchw` kernels (6 to 12 µs each in X4's traces). NHWC alone hurts the FP32 kernels (T1), so the layout condition follows the TF32 eligibility.

## 7. Version v3 (S9)

S9 integrated c1 unchanged: v3 is commit `aea7e3a5cf6b` on `evolve/main` (the tree of `b2ac9ff59786` with parent v2), tag `v3`. It was built by job 3621136 (development queue, 114 s), and its binaries are bit-identical to c1's gate build (plugin `841663f8…`). Registered 2026-11-29T07:02:30Z (`versions/v3/manifest.json`, `SHA256SUMS`).

All 45 workloads of the cumulative suite and the model suite were rerun with v1 and v3 side by side (job 3621436, steps 2 and 3; `versions/v3/cumulative`).

- **Correctness:** 44 pass on both sides. `fam20/2x8x417x417x128` fails at v1 and v3 alike; it is v3's one known failure (`versions/v3/known_failures.json`).
- **Identity (MERGE_GATE §5):** v3's program equals v1's on the 11 GEMM workloads and the 12 models, and v2's on the 11 attention workloads (identical `program_sha256`). They were checked, not timed; the attention workloads keep v2's ratios against v1 (geometric mean 1.16, `rounds/r01/report.md` §7).
- **Timing, v1 / v3,** the 10 timed fam17 shapes, cold, both ABBA halves within 0.004 of each other:

  | Shape (N x H x W x C x K x R) | Source | v1 (µs) | v3 (µs) | Speed-up |
  |---|---|---|---|---|
  | 1 x 32 x 32 x 32 x 32 x 3 | train | 44.8 | 44.0 | 1.020 |
  | 1 x 131 x 131 x 24 x 56 x 3 | train | 76.7 | 62.6 | 1.226 |
  | 1 x 154 x 154 x 40 x 16 x 5 | train | 325.7 | 115.6 | 2.818 |
  | 30 x 11 x 11 x 120 x 168 x 5 | train | 223.4 | 159.6 | 1.400 |
  | 1 x 9 x 9 x 136 x 328 x 3 | eval | 88.7 | 67.6 | 1.313 |
  | 2 x 14 x 14 x 216 x 40 x 5 | eval | 299.9 | 78.3 | 3.832 |
  | 3 x 39 x 39 x 248 x 88 x 3 | eval | 238.0 | 111.8 | 2.129 |
  | 7 x 51 x 51 x 312 x 256 x 3 | eval | 1902.5 | 579.3 | 3.284 |
  | 6 x 197 x 197 x 96 x 16 x 3 | eval | 925.3 | 786.4 | 1.177 |
  | 3 x 242 x 242 x 120 x 104 x 3 | eval | 2971.3 | 1183.4 | 2.511 |

  Geometric mean **1.87** over the 10 (eval shapes alone 2.17, as at the gate). Every ratio is within 0.01 of the gate's.
- **Known regressions:** the three model kernels of M6 (L3_19, L3_10, L3_29) were appended to `known_regressions.json` with their ratios, `accepted_in` v3, so that a later version cannot make them more than 5% worse unnoticed. The fam01 warm item was not appended: it is not a kernel, and the evaluator would look it up as a kernel named "warm" (ledger `known_regressions_appended`; the agent's decision, told to the user).

## 8. Worst per-workload ratio

Against v_r (v2): **1.028** (fam01/8102x184x3000, cold, an autotuner choice; the candidate's program was v1's byte for byte). Against v1: **1.003** (L3_45). In the S9 rerun no workload's v3 program is slower than v1's: the smallest fam17 gain is 1.020, and everything else is byte-identical to v1 or v2.

## 9. Effort

Round r02, from 2026-11-27 18:50Z (checkpoint "S10 r01") to 2026-11-29 07:03Z (checkpoint "S9 v3"; `versions/usage/usage_ledger.jsonl`):

- **Agent:** evolution 104.9 M tokens (2.32 M uncached input or cache writes, 0.52 M output, 557 calls); active time 36.2 h. These include r03's intake, pairing and the first part of its triage, which overlapped S9 from 02:44Z.
- **Cluster (allocation ASC26098):**
  - gpu-a100-small: 22 jobs, about 13.5 A100 node-hours (12.38 before S9; S9's share of job 3621436 is 1.13 h, the other 0.93 h of it was r03's pairing);
  - development: 11 jobs, about 0.47 node-hours (the gate build, the v3 build, test steps);
  - 6 jobs cancelled while pending (2 on gpu-a100-dev), costing nothing.
- **Where the GPU time went:** the gate proper about 1.8 node-hours; confirming and timing autotuner noise outside fam17 under rule 5 about 7 more (two model-timing jobs ran out of time and were redone; `decision.md`, Costs).

## 10. What is not established

- **Reach outside fam17.** The rule fired on no workload outside fam17; the models' convolutions take f32 parameters or converts from f64. Whether real frameworks' mixed-precision graphs produce the matched form is not measured.
- **bf16 sources.** bf16 values are also exact in TF32; the pass accepts only f16 (a test checks bf16 is ignored).
- **Workspace.** The TF32 engines' cuDNN workspaces change total buffer bytes of the fam17 programs by 0.08 to 1.59 x (+85 MB at most); behaviour at device-memory limits was not checked.
- **L3_29's conv-bias-activation.14.** 4:1 against 1:4 over 5 fresh compiles per side is not significant; a small bias that follows the binary is not excluded.
- **Strategy B** (fp16 tensor cores, the expert's mechanism, twice TF32's math rate) was not built; what is left of the gap to CUTLASS after c1 (1.50, 1.23, 1.04, 1.79 on the training shapes) is its measure.
- **Other GPUs and a free-running clock.**

## 11. Integrity notes

Corrections (ledger `correction`), none changing a verdict:
- **Rule-5 confirmation redone** (records 40, 44, 45): job 3619832 reused the first compiles, so it was not an independent pair; the confirmation was redone with `--compile-repeat 2` (`runs_confirm2/`), and the hypothesis that GEMM choices follow the binary was withdrawn (v2's own fresh compiles differ from each other on 21 of 27 workloads).
- **Clock-typed utc fields** (record 60): the utc of several records between 13:50Z and 23:08Z on 2026-11-28 was typed by hand as an estimate. Since then every utc comes from the clock.
- **A redundant copy of gate.json** was removed (record 63); `gate.json` is the evaluation before the M6 review, `gate_m6_review.json` after it.
- **Six tool unit tests had errored** since `--compile-repeat` was added (record 72): the test stand-in lacked the new argument. Test code only; 105 tests pass; no record depended on them.
- **decision.md was still the draft at S8** (record 74): the finishing edit after the M6 sweep was not saved, and the P7 rationale update was never made, although records 65 and 66 say they were. Found at S9 and fixed; the user's M7 decision rested on the agent's report in the conversation, which gave the final evaluation. The S8 usage checkpoint was taken late, at S9, and is labelled so.

Harness fixes (ledger `harness_fix`): the build job's page-cache drop missed older Bazel cache files, which tripped the memory precheck of later test steps (`tacc/candidate_s6.slurm`); `tools/run_workload.py --compile-repeat N` was added for rule-5 repeats (keys of N = 1 unchanged).

## 12. Records

| What | Where |
|---|---|
| Inputs and pairing | `manifest.json`, `pairing/`, `eval_sets/seed20263124.json` |
| Triage | `inspect/` (`fam17/expert.md`, `experiments/`), `diagnosis.md`, `gaps.json`, `tuning_opportunities.md`, `strategies.md` |
| Proposal and review | `proposals/c1.json`, `c1.review.json`; `candidates/c1/proposal_final.json`, `proposal_final.review.json`, `integrity_final.md` |
| Candidate c1 | `candidates/c1/`: `c1.patch`, `freeze.json`, `build_and_tests/`, `correctness.json`, `workloads.json`, `timing/`, `gate.json`, `gate_m6_review.json`, `review.json`, `m6_sweep.json`, `decision.md` |
| Version v3 | `versions/v3/` (`manifest.json`, `SHA256SUMS`, `known_failures.json`, `cumulative/`), `versions/ledger.jsonl`, `known_regressions.json` |
| Cumulative suite | `suite/cumulative.json`, 33 workloads after this round (11 each of fam01, fam17, fam20) |
| Ledger | `ledger.jsonl`, every stage, job, correction and decision |
