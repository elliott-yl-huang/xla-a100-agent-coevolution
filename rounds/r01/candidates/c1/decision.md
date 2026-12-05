# Decision, r01/c1 (run v2, gate run 1)

```
Candidate: r01/c1  (v_r = v1 = openxla/xla@97b8433b3ed82b78b742f751d2c7f510e5d78d25, patch sha256 = c76c7e2a0ce4fa8fc6f3c792edb9b7ed05f732e97ef71cbeda53989a1a29c15a)
Mechanism: fused attention: the attention that XLA v1 compiles into three kernels (QK^T GEMM, softmax, PV GEMM, with the
           S x S scores in device memory) becomes one Triton kernel of a new fusion kind, __triton_fused_attention
           (128-row query tiles, online softmax over 64-key blocks), for f16/bf16 prefill and paged-prefill attention
           with head size <= 128, q_len >= 64 and at least as many programs as SMs; gap ids: r01-g1
M1 build/tests:   PASS   (build_and_tests/summary.json: 17 gate steps; build.log, test_*.log, test_*_executed.log)
M2 correctness:   PASS   (151 workloads: 67 training, 72 evaluation, 12 models; 0 new failures; excluded and reported:
                          2 that fail on all three sides with a program the candidate does not change)
M3 reach:         v2a_prefill_bf16, v2a_prefill_f16, v2a_paged_bf16, v2a_paged_f16 (4 families), 10 eval shapes  -> PASS
M4 gain:          speed G = 1.713 (95% CI 1.530-1.949, n = 10; reduced-protocol 0, lower-bound 0) vs v_r -> PASS;
                  capability 0 of 2 eval workloads newly pass -> FAIL;  M4 -> PASS
M5 hard limit:    worst vs v_r 0.766 (v2a_paged_bf16/7x16x4x128x12224x64x1x50x64/normal), worst vs v1 0.766 (the same
                  workload; v_r is v1), flags 0 -> reproduced 0
M6 review:        0 kernels reviewed (no model program changed); known regressions worsened: 0
Compile time:     candidate / v_r, median over the changed workloads: 1.14 (XLA's own compile: 0.41-0.81 s against
                  0.37-0.92 s; the whole compile step: 1.03)   (reported, not gated)
Autotuning:       decision reuse (the patch changes autotuning: no; classification of design revision 1, before the freeze)
Design re-score:  final stage S = 3.25, REVISE_DESIGN (below the 3.3 bar; every P4-P8 >= 3; all hard gates G0-G8 PASS)
Decision:         ELIGIBLE_FOR_HUMAN_REVIEW
Not established:  see the list at the end
```

This is not a merge. M7 (the user's approval) is open. The design re-score is below the 3.3 bar, and that is for the user to weigh (validation-gate skill, step 9).

Timing taken: 36 records, backend ncu, `ncu --clock-control base`, cold caches primary, warm also recorded. A/A noise floors at this setting:
- v1's setup (`versions/v1/timing_noise/timing_noise.json`, gpu-a100-small): 0 false M5 flags in 12 comparisons. The largest deviation of an overall ratio from 1 is 0.42%, and of one ABBA half 0.64%.
- The node this gate ran on (`versions/v1/timing_noise_v2node/timing_noise.json`, c317-013): 0 in 12, 0.13% and 0.31%. One of its three workloads is a prefill shape that c1 changes.

The smallest gain below, 30.5%, is 70 times the larger floor.

## The speed-up on the batch's expert-kernel workloads (the user's measure for run v2)

The user asked that the speed-up be measured on the batch's expert-kernel workloads (2026-11-26).
- **Workloads:** batch 1 has 50 expert units (`inputs/expert_corpus_a100/top250/round_workloads_v2.json`), with 55 training workloads, because 5 units carry two shapes.
- **Speed-up:** v_r time ÷ candidate time, from the gate's ABBA medians for the 8 workloads whose program changed. It is exactly 1 for the 47 whose program the identity check found identical to v_r's, since v_r's time carries over.
- **Gap:** XLA time ÷ expert time, from the round's pairing records (`../../pairing/records/`), where XLA and the expert were timed in the same session.
- **With c1:** the gap divided by the gate's speed-up. The two figures come from different sessions, so this is indicative. The same v1 program, timed in both sessions, agrees within 0.07% on every timed workload (`expert_report.json`, `drift_max_abs`).

Record: `expert_report.json`, written by `tacc/expert_report.py r01 rounds/r01/candidates/c1`, which reuses the evaluator's statistics: the same bootstrap, seed and resamples.

| | All 55 training workloads | The 8 that c1 changes |
|---|---|---|
| Speed-up over v_r, geomean (95% bootstrap CI) | **1.193** (1.073-1.355) | **3.374** (2.700-4.152) |
| XLA time ÷ the unit's own expert kernel, v1 → with c1 (geomean) | 2.23 → 1.86 (54 with an expert time) | 4.41 → 1.31 |
| XLA time ÷ the fastest expert, v1 → with c1 (geomean) | 2.37 → 1.98 | 4.82 → 1.43 |
| Units whose XLA time is below their own expert's | 10 → 11 | 0 → 1 (K0287) |

The 8 changed workloads, all in the gate session (cold, base clock, three sides in the same ABBA runs, node c317-013). Shapes are prefill [B, Hq, Hkv, S, D] and paged [B, Hq, Hkv, Sq, Sk, D], plus a mask (causal or none), a softcap and, for paged, a page size:

| Unit | Own expert kernel | Workload | v_r µs | c1 µs | Speed-up (ABBA halves) | Warm | Expert µs | XLA ÷ expert: v1 → c1 |
|---|---|---|---|---|---|---|---|---|
| K0333 | FA2 forward | prefill bf16 4×32×32×2048×32, causal | 4147.1 | 769.2 | 5.391 (5.388, 5.390) | 5.408 | 536.7 | 7.73 → 1.43 |
| K0328 | FA2 forward | prefill f16 4×32×32×2048×64, causal | 4420.8 | 978.9 | 4.516 (4.522, 4.510) | 4.539 | 793.6 | 5.57 → 1.23 |
| K0311 | FA3 forward | prefill f16 4×32×8×2048×64, causal | 4413.7 | 981.5 | 4.497 (4.484, 4.511) | 4.503 | 718.4 | 6.14 → 1.37 |
| K0312 | FA3 forward | prefill f16 4×32×8×2048×96, causal, softcap 50 | 5746.5 | 1867.9 | 3.077 (3.071, 3.081) | 3.072 | 1108.7 | 5.18 → 1.68 |
| K0331 | FA3 forward | prefill bf16 2×32×8×2048×128, causal | 2966.2 | 1001.1 | 2.963 (2.964, 2.976) | 2.945 | 620.8 | 4.78 → 1.61 |
| K0287 | CUTLASS 41 FMHA (fixed length) | prefill f16 16×12×12×1024×64 | 1852.6 | 627.1 | 2.954 (2.952, 2.956) | 2.963 | 1110.2 | 1.67 → **0.56** |
| K0307 | FA3 paged | paged bf16 4×32×8×512×4096×64, causal, page 64 | 2844.7 | 970.3 | 2.932 (2.929, 2.929) | 2.950 | 746.3 | 3.81 → 1.30 |
| K0308 | FA3 forward | prefill f16 4×32×8×2048×96 | 5978.6 | 3077.9 | 1.942 (1.944, 1.941) | 1.942 | 1730.5 | 3.45 → 1.78 |

The rest of the batch is unchanged by c1 (speed-up 1). XLA time ÷ the unit's own expert, geomean (range):

| Group | Workloads | XLA ÷ own expert | What it is |
|---|---|---|---|
| Decode over a slotted cache (q_len 1-4) | 23 | 2.57 (0.95-12.10) | gap r01-g2, outside c1's rule (q_len < 64) |
| Paged, q_len < 64 or head size > 128 | 7 | 1.93 (1.52-2.84) | outside the rule |
| Prefill with head size 192/256 | 6 | 2.27 (1.57-2.88) | outside the rule (X1c/X1d: no tiling beats v1 there) |
| Variable-length prefill | 1 | 1.84 (to the fastest expert 4.28) | not matched (padded batch) |
| SwiGLU, LayerNorm-GEMM, BMM with permuted output | 6 | 0.95-1.11 | XLA at the expert |
| Gather-GEMM-scatter | 2 | 10.35 (one shape; the expert fails the oracle on the other) | not addressed in r01 |
| GEMM-softmax (fam16, v1 contract) | 2 | 0.23 (0.17-0.31) | XLA faster than the expert |

## Records

- **Freeze:** `freeze.json`, 2026-11-26T19:15:43Z.
  - Candidate commit `e8d799673c3047aaa96a632d40eeaef1a9947d9c` on branch `r01/c1-triton-fused-attention`, cut from v1.
  - Patch `c1_frozen.patch`, 19 files, +2301/-2.
  - Build-fix attempts 3 (the maximum), design revisions 1.
- **Gate snapshot `r01-c1-gate`:** built from the frozen commit after the freeze (job 3616539). Its plugin has the sha256 of the development snapshot `r01-c1-attempt3` (`5ce79ea7...`).
- **Tests:** run after the freeze with `--nocache_test_results` (job 3616563).
- **Evaluation set:** `../../eval_sets/seed20262226.json`, seed offset 0, 72 workloads (6 per family, 12 families), sha256 `3719b7f0...0692`, opened at 19:16:09Z, after the freeze.
- **Gate runs on node job 3615866** (gpu-a100, c317-013), three sides (v1, v_r = v1, candidate) in every run:
  - step 090, 19:17-19:40Z: inputs of the 84 non-training workloads, v1 only, no timing;
  - step 091, 19:40-21:44Z: identity, then M2 on all 151, then timing of the 18 changed normal workloads;
  - step 092, 21:44Z: G6.
  - Step logs are copied to `gate_logs/step_091_r01_c1_gate.log` and `g6_gate/step_092_r01_c1_gate_g6.log`.
- **Gate evaluator:** `gate.json`, from `workloads.json`, `correctness.json` and `timing/`. Collector: 151 workloads, 0 missing.
- **Raw runs:** `runs/`, with `run.json`, `identity.json` and the ncu files of every timed call for each workload. Per-kernel layout: `gate_report_vr_cand.jsonl`.
- **Design:** `proposal_final.json`, `proposal_final.review.json`. Development evidence: `s6_dev/`.

## M1

17 gate steps, all with exit code 0 (`build_and_tests/summary.json`):
- the build of the frozen commit (8 targets, 113 s, most actions from Bazel's disk cache; the plugin is bit-identical to the development snapshot);
- the 8 test targets of the plan, twice.

The first time, Bazel reported all 8 from its cache. That shows the tests passed for this tree at some earlier point, not that they ran after the freeze. They were therefore run again with `--nocache_test_results` (job 3616563, 19:36:59-19:40:45Z), and each reports "Executed 1 out of 1 test: 1 test passes". The cached results stay recorded.

## M2 and the identity check

| Group | Workloads | Oracle on v1, v_r and candidate | Program against v_r |
|---|---|---|---|
| Prefill and paged, head size <= 128, q_len >= 64, >= 108 programs: training | 9 (8 normal, 1 scaled) | pass on all sides | changed in all 9 |
| The same rule, evaluation shapes | 10 | pass on all sides | changed in all 10 |
| Other training workloads (decode, head size 192/256, fusion families) | 58 | 57 pass; 1 fails on all sides (below) | identical in all 58 |
| Other evaluation shapes | 62 | 61 pass; 1 fails on all sides (below) | identical in all 62 |
| Model suite | 12 | pass on all sides | identical in all 12 |

- **Changed means what was designed.**
  - Each changed prefill program is v_r's three kernels replaced by one `fused_attention` kernel.
  - Each changed paged program keeps v_r's gather of the paged K/V and replaces the other kernels by one `fused_attention` kernel.
  - No compile of either side tuned an instruction itself (`autotune_tuned_here` 0 on every side of every workload), so no other kernel differs by an autotuning choice.
- **Two workloads fail the oracle on all three sides,** with a program the candidate leaves identical (identity check) and the same largest error to 16 digits. M2's rule excludes a failure that the v_r side shows in the same gate run and requires it to be reported. Neither is timed. Both are findings about v1, not the candidate:
  - **`v2_gather_gemm_f16/8192x4096x4096x2048/scaled`** (training, scaled adverse inputs): largest error 1.70 of the bound.
    - The vendor reference (torch) passes at 0.49.
    - The unit's own expert (CUTLASS 36) fails too, at 4.45 on this kind and at 2.49 on the normal kind (pairing records). That is why that shape has no expert time above.
  - **`v2a_dec_f16/11x16x4x8x14892x32x0x0x22/normal`** (evaluation, decode with q_len 8): 1.030 of the bound, a narrow miss by v1 on a shape outside c1's rule.
- **Accuracy of the changed outputs:** the candidate's largest error is below v_r's on 7 of the 19 changed workloads, the same on 11 and higher on 1. That one is paged bf16 7×16×4×128×12224×64, at 0.28 → 0.50 of the bound. The largest is 0.74, on paged f16 4×32×16×512×3520×96 (v_r's is the same). All 453 checked outputs are finite.
- **Models:** 12 models in 7 architecture groups (`inputs/model_suite.json`). None has an attention of the rule's form: SwinMLP has no softmax attention, and the convolutional vision transformer attends over 2 tokens. So none changes.

## M3

The program changes on 10 of the 24 prefill and paged evaluation shapes and on no other evaluation shape:
- prefill f16: 5 of 6;
- prefill bf16: 3 of 6;
- paged bf16: 1 of 6;
- paged f16: 1 of 6.

Each of the other 14 is outside one predicate of the rule:
- head size 192 or 256: 8;
- q_len below 64: 4;
- fewer than 108 programs: 2, with 24 and 48 programs.

That makes 4 families. The change is a different kernel structure, not a different autotuning choice.

## M4 and M5: evaluation shapes (cold, three sides in the same ABBA runs, node c317-013)

| Workload | v_r µs | Candidate µs | Speed-up (ABBA halves) | Warm | Kernels per call, v_r → candidate |
|---|---|---|---|---|---|
| prefill bf16 4×8×4×1363×128 | 905.9 | 597.0 | 1.517 (1.517, 1.517) | 1.522 | 3 → 1 |
| prefill bf16 4×8×1×507×128, causal | 181.3 | 112.5 | 1.612 (1.614, 1.610) | 1.627 | 3 → 1 |
| prefill bf16 4×32×8×342×128, softcap 50 | 348.0 | 228.9 | 1.520 (1.522, 1.521) | 1.536 | 3 → 1 |
| prefill f16 7×32×8×1202×96 | 4370.9 | 2719.6 | 1.607 (1.608, 1.606) | 1.601 | 3 → 1 |
| prefill f16 5×8×8×413×128, causal, softcap 50 | 209.8 | 134.1 | 1.565 (1.565, 1.564) | 1.654 | 3 → 1 |
| prefill f16 1×16×16×3266×96, causal, softcap 50 | 2508.6 | 1012.7 | 2.477 (2.449, 2.505) | 2.492 | 3 → 1 |
| prefill f16 7×8×4×950×128, causal, softcap 50 | 828.7 | 442.7 | 1.872 (1.868, 1.873) | 1.869 | 3 → 1 |
| prefill f16 1×32×32×662×64, softcap 50 | 258.9 | 106.6 | 2.429 (2.428, 2.428) | 2.517 | 3 → 1 |
| paged bf16 7×16×4×128×12224×64, causal, softcap 50, page 64 | 2828.0 | 2166.3 | 1.305 (1.306, 1.305) | 1.312 | 6 → 2 |
| paged f16 4×32×16×512×3520×96, causal, page 64 | 2940.0 | 1855.1 | 1.585 (1.583, 1.586) | 1.585 | 4 → 2 |

- **M4, speed condition:** geometric mean 1.713 over the 10 changed shapes. The bootstrap over workloads (10,000 resamples, seed 20261123) gives a 95% interval of 1.530 to 1.949. It needs at least 1.02 and an interval above 1.0, so it passes. No side used the reduced protocol or a lower bound.
- **M4, capability condition:** 0 workloads that fail at v_r pass with the candidate (2 needed). It fails, as expected: c1 adds no capability, and the one evaluation failure at v_r is a decode shape outside its rule. M4 passes through the speed condition.
- **M5:** no workload is slower. The worst ratio candidate ÷ v_r is 0.766 (paged bf16 7×16×4×128×12224×64). v_r is v1, so the ratio against v1 is the same. No flag, nothing to re-measure.
- **Against v1, G(v):** the same numbers (v_r = v1): 1.713 on the evaluation shapes.

The training shapes were timed in the same gate run and are in the first section. They were seen during design and do not count for M4.

## M6

No model's program changed, so there is no kernel inside a model to review. `known_regressions.json` has no entry.

## Raw-log review (step 9 of the gate)

- **Per-kernel times of every timed workload were read** (`tacc/gate_report.py runs vr cand --kernels .` → `gate_report_vr_cand.jsonl`).
  - In v_r the softmax kernel is the largest part. For example, on prefill f16 4×32×8×2048×96 it takes 2814 of 5977 µs, between GEMMs of 2057 and 1105 µs. The fused kernel replaces all three.
  - The paged gather (`loop_transpose_fusion`, 50-132 µs) has the same time on both sides.
- **Where the gain is smallest, and why.** On paged bf16 7×16×4×128×12224×64 the fused kernel runs 112 programs on 108 SMs (7 batches × 16 heads × one 128-row query tile). Each program walks the 12224 keys alone, in 191 blocks of 64. That costs 2034 µs, against 2697 µs for v_r's attention kernels.
  - The experts split the keys across programs for such shapes. c1 does not, and the rule keeps v1's program below 108 programs.
  - The non-causal head-96 shapes, which run with a head padded to 128, are the other weak case: 1.94× on training, 1.78× behind the expert after c1.
- **Raw calls:** the widest spread inside one ABBA half is the candidate on prefill f16 1×16×16×3266×96 causal softcap: 964 to 1060 µs, 8% to 12% (cold and warm).
  - High and low calls alternate in time order, and v_r stays within 1.5% in the same runs. This is the fused kernel's own variation on this shape (416 programs of unequal causal work on 108 SMs, 3.85 waves), not a clock step.
  - Its two halves' speed-ups are 2.449 and 2.505.
  - Every other half spreads by at most 6%, and the two halves' medians of a side agree within 1.1%.
- **G6 covered the kernel:** under each sanitizer run, the harness printed its output record. The gate's ncu files show `fused_attention` as the kernel those programs run (grids 448 and 128).
- **The evaluator's verdict was not taken from an incomplete collection:** 151 required workloads, 151 with a run record, 0 missing. The model-suite selection file exists.
- **Corrections recorded during this review** (ledger, kind `correction`):
  - the G2 text of `proposal_final.json` overstated the S6 check, which ran the oracle only on the changed training workloads (the gate's M2 checked all 151);
  - the X2b record said its second slice had run during the gate build, but it had not.

## Costs that the gate does not judge

- **Device memory: lower.** Total buffer bytes candidate ÷ v_r are 0.03 to 0.38 (median 0.10), because the S × S scores are never written. For example, f16 4×32×32×2048×64 drops from 2.28 GB to 134 MB.
- **Compile time:**
  - XLA's own compile takes 0.41-0.81 s against 0.37-0.92 s, a median ratio of 1.14.
  - The whole compile step takes 2.8-3.3 s, a median of 1.03.
  - Neither side tuned anything itself (decision reuse).
- **Code:** +2301/-2 lines in 19 files, of which 610 are tests in two new files. The patch adds:
  - a fusion kind;
  - a pass (`FusedAttentionRewriter`, after `AlgorithmChecker`);
  - a Triton emitter (`fused_attention.cc`);
  - exclusions in 4 consumers (fusion analysis, FloatNormalization, horizontal fusion, cost-model statistics);
  - one option.
- **Default on.** The option is `xla_gpu_experimental_disable_triton_fused_attention` (field 584, default false). With it, every compile on a CUDA GPU of compute capability 8.0 or later that meets the rule gets the kernel, not only the A100.

## Design re-score (`proposal_final.json`, `proposal_final.review.json`)

The final stage S is 3.25, which gives REVISE_DESIGN: below the 3.3 bar, with every P4 to P8 at least 3 and every hard gate passing. Under the gate's rules this goes to the user and does not change the gate's decision.

| Principle | S5 | Final | Why |
|---|---|---|---|
| P2 performance-transparent | 3 | 4 | the tiling config is visible in the HLO and asserted by a test; the lowering was read to PTX; the gate attributes the time per kernel on all 18 timed workloads |
| P6 test-gated | 3 | 4 | every item of the test plan ran (after the freeze where the plan says so) and its record is kept: pass and emitter tests, the touched files' suites, the corpus through the oracle on three sides, the sanitizer on 5 shapes |
| P4 statically type-checked | 3 | 3 | negative tests cover about 5 of the matcher's 43 rejection paths |
| P5 analysis-friendly | 3 | 3 | the buffer saving is measured, but the analyses kept away from the kind have no before/after test |
| P7 analysis-consistent | 3 | 3 | the consumer audit plus 132 unchanged workloads and 12 models are the differential regression; no test asserts the exclusions in horizontal fusion and cost-model statistics |
| P8 hardware-grounded | 3 | 3 | PTX and sanitizer on the A100 only; the CUDA >= 8.0 gate admits later GPUs without a run on them |
| P1, P3 | 3 | 3 | unchanged |

G2, G3, G5 and G6 were planned at S5 and are PASS, with the records named in the file. For G5, the plan's `--fresh-autotune` was superseded by design revision 1 before the freeze. A negative test per rejection class of the matcher would raise P4 to 4, and that alone would make S = 3.40. The scores are the agent's own: no independent review has taken place before M7.

## Expert comparison: training shapes only, reported, never gated

See the first section (same session for XLA v1 and the experts; the "with c1" figures are indicative). For the evaluation shapes: not established, because the gate does not run the experts.

## Not established

- **GPUs other than the A100.** The rule admits compute capability 8.0 and later, and only the A100 was run.
- **Head size 192 and 256,** which the rule excludes. The development sweeps found no tiling of the kernel that beats v1 there (best 0.86×).
- **Short queries over long keys near the program threshold.** c1 gives 1.31× at 112 programs, and below 108 programs it keeps v1's program. A split over the keys is not part of c1.
- **Any effect on whole models.** No model in the suite has an attention of the rule's form, so the suite shows that c1 leaves other programs alone, not that it helps models.
- **The exclusion paths in horizontal fusion and cost-model statistics.** No test asserts them, and no gate workload is shown to reach them.
- **Element-wise closeness to v_r's outputs.** Only the oracle's largest error per output was compared.
- **The cause of v1's two oracle failures** (gather-GEMM with scaled inputs, decode with q_len 8).
- **Timing at a free-running clock.** All times are at the A100's base clock, which the timing protocol locks.
- **Expert comparison on the evaluation shapes.**

## What M7 asks of the user

1. Whether c1 enters the evolving branch as the next compiler version, with the option on by default and a design score of 3.25. The tools name that version v2; this experiment copy is "run v2".
2. If yes: integration, a rerun of the full suite on the new version and the registration of the version follow (S9, S10).
3. If not as it is: what would raise the score is listed under P4, P5, P7 and P8 in `proposal_final.json`. A changed candidate is a new candidate with a new evaluation set.

The decode gap (r01-g2) is a separate strategy, presented in the round report, not part of this decision.


## M7 (added 2026-11-27T05:22:11Z)

Approved by the user: c1 is merged as version v2 (round ledger, user_decision). Strategy B is not taken up in this round.
