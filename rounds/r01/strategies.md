# Round r01: the strategies, side by side

**Status: 2026-11-25, about 17:05 CST. The gate of candidate c1 is complete: `ELIGIBLE_FOR_HUMAN_REVIEW`.** Nothing is merged; the version is v1. Three decisions are the user's; they are listed in section 7.

**Update: 2026-11-26, about 06:30 CST.** Section 8 judges every strategy by the two conditions agreed with the IREE part: faster on the evaluation shapes, and no regression on everything seen so far. B and A + B are now measured on the whole cohort of c1's gate. Section 8 also gives each strategy's reason on the hardware and adds strategy E. Where section 8 differs from sections 1 to 7, section 8 is newer. Still nothing is merged.

**Correction: 2026-11-26, about 20:00 CST.** Condition 1 of B and A + B now counts every evaluation shape whose program changed, GEMM shapes included, as the gate's M4 does: B 1.052 (was 1.072), A + B 1.151 (was 1.187); A is unchanged at 1.127. No verdict changes (8.1). Section 8.6 adds a reported-only figure: how much of the gap to FlashAttention-2 each strategy closes.

XLA v1 = `openxla/xla@97b8433b`, NVIDIA A100-PCIE-40GB (Lonestar6). All times are GPU kernel times with cold caches at the A100's base clock, median of 20 calls, each ratio from one ABBA run on one node. Shapes are B x H x S x S x D of the attention family and are named by S.

## 1. What the round found

- **fam01 (GEMM, fp16): no gap.** XLA v1 is at parity with the CUTLASS kernels written for the A100. It serves as the regression check.
- **fam20 (attention forward + backward, fp16): a gap at three of four shapes.** XLA v1 time ÷ FlashAttention-2 time: 0.69 at S = 139 (XLA is faster), 1.29 at 199, 1.43 at 571, 1.33 at 2048.
- XLA runs the workload as 7 kernels: 5 GEMMs and 2 softmax kernels. The two softmax kernels take 25% (S = 139) to 50% (S = 2048) of the time. Three causes were separated (`diagnosis.md`):
  1. the softmax is computed in two kernels that both read the S x S logits (gap r01-g1);
  2. the tile shape of those kernels is never measured, and XLA's cost model predicts the same time for all the shapes it considers (gap r01-g2);
  3. four S x S tensors go through global memory, where the expert keeps them in registers and shared memory (gap r01-g3).

## 2. The strategies

Speed-up against v1 on the four training shapes, S = 139, 199, 571, 2048:

| | Strategy | What it is | Speed-up | Geometric mean | Gated | Main cost |
|---|---|---|---|---|---|---|
| A | **Candidate c1: one softmax kernel instead of two** | compiler change, +546 lines | 1.10, 1.17, 1.25, 1.31 | 1.20 | **yes: 1.127 on 5 unseen shapes (1.035 to 1.296), nothing slower** | one more S x S buffer: +10% to +29% buffer memory |
| B | **Measure the softmax tiles** (tuning opportunity T1) | an existing XLA option; one changed default if promoted | 1.03, 1.05, 1.27, 1.25 | 1.15 | no | 0.3 to 2.6 s of compile time |
| C | **Search all GEMM tiles** (tuning opportunity T3) | an existing XLA option; new table entries if promoted | 1.16, 1.06, 1.00, 1.02 | 1.06 | no | compile time 74 to 105 s instead of 5; the result is not stable |
| A + B | c1 with measured tiles | | 1.12, 1.15, 1.38, 1.37 | 1.25 | no | A's and B's |
| B + C | both options on v1 | no source change | 1.20, 1.12, 1.27, 1.26 | 1.21 | no | B's and C's |
| A + B + C | c1 with both options | | 1.35, 1.25, 1.38, 1.17 | 1.28 | no | all three |
| D | A fused attention kernel (gap r01-g3) | new fusion kind or kernel | not attempted | | | |

- Only A is a candidate under the experiment's rules, and only A has numbers on shapes that were not seen during design. Every other number comes from one compile per shape on the four training shapes.
- B and C are closed by options XLA already has. The rules record such findings and do not patch them (`config/experiment.json` → `tuning_opportunities`). Promoting one to a candidate changes a rule that the IREE part shares; that is the user's decision.
- **Section 8 (2026-11-26) has B and A + B on the evaluation shapes and the models,** and strategy E. On the evaluation shapes: B 1.052, A + B 1.151 (A: 1.127), as corrected on 2026-11-26 in 8.1 (before the correction: B 1.072, A + B 1.187). Section 8.6 gives the share of the gap to FlashAttention-2 that each strategy closes on the training shapes.

### A. Candidate c1: one softmax kernel instead of two

- **Idea.** The two softmax kernels read the same logits and write outputs of the same shape. XLA already merges such sibling kernels for its ordinary fusions, but skips the kind the softmax becomes. The patch adds that case: the two become one kernel with two outputs, the softmax is computed once and the logits are read once. The attention workloads go from 7 kernels to 6.
- **Modification.** Branch `r01/c1-triton-sibling-mof`, one commit on v1, 8 files, +546/-15 lines: 348 lines of compiler code and build rules, 198 lines of tests (5 new unit tests, 4 of them negative). The pass `multi_output_fusion` gains one step; two places that refused a fusion with several same-shape outputs now accept it for this fusion kind only. Rung L3 (a pass change) with an L2 predicate change, of `references/XLA_INTEGRATION.md` section 9. No new option, opcode or fusion kind; autotuning is unchanged. Patch: `candidates/c1/c1.patch`. Made with 0 build-fix attempts and 0 design revisions.
- **Gate result** (`candidates/c1/decision.md`; frozen candidate, evaluation shapes opened after the freeze, three sides timed in the same runs):

  | Evaluation shape B x H x Sq x Sk x D | v1 µs | c1 µs | Speed-up (ABBA halves) | Softmax part, v1's two kernels → c1's one, µs |
  |---|---|---|---|---|
  | 1 x 8 x 129 x 129 x 128 | 67.9 | 61.7 | 1.099 (1.101, 1.098) | 8.1 + 8.6 → 10.2 |
  | 2 x 8 x 130 x 130 x 128 | 73.7 | 68.1 | 1.083 (1.083, 1.084) | 9.3 + 10.5 → 14.0 |
  | 2 x 8 x 417 x 417 x 128 | not timed | | v1 itself fails the oracle here (below) | |
  | 4 x 6 x 1023 x 1024 x 128 | 670.6 | 590.0 | 1.137 (1.139, 1.134) | 120.2 + 131.6 → 171.9 |
  | 4 x 6 x 1024 x 1024 x 128 | 709.1 | 547.2 | 1.296 (1.295, 1.296) | 204.5 + 129.4 → 171.8 |
  | 2 x 8 x 1381 x 1381 x 128 | 1086.3 | 1050.0 | 1.035 (1.035, 1.034) | 163.4 + 149.2 → 276.2 |

  - **M1 build and tests: pass.** 13 steps after the freeze: the build, and the six test targets twice (once reported from Bazel's cache, once executed).
  - **M2 correctness: pass.** 22 kernel workloads and 12 models: every workload that passes with v1 passes with c1. The GEMM family and all models have programs identical to v1's.
  - **M3 reach: pass.** The program changes on all 6 attention evaluation shapes (5 needed), in one family.
  - **M4 gain: pass.** Geometric mean 1.127 on the 5 timed evaluation shapes, bootstrap 95% interval 1.064 to 1.213 (needed: at least 1.02 and an interval above 1.0).
  - **M5 hard limit: pass.** No workload is slower; the smallest gain is 1.035 x. The A/A noise of this timing setup is 0.42%.
  - **M6 kernel review: nothing to review.** No model's program changed.
  - **M7: open.** It is the user's approval.
- **How much of the gain is the fusion itself: 1.08 to 1.10 x.** The merged kernel's tile comes from the cost model, which does not rank the tiles it considers (gap r01-g2). Where the merged kernel is given a good tile the gain is large (S = 1024: 1.30 x); at S = 1381 it is given an 8-warp tile, takes longer than either of v1's kernels alone, and the gain is 1.035 x. v1 is in the same lottery: its first softmax kernel takes 120 µs at Sq = 1023 and 205 µs at Sq = 1024. With measured tiles on both sides (that is, with B) the fusion adds 1.08 to 1.10 x on the training shapes.
- **Correctness beyond the oracle.**
  - Outputs against v1's, element by element, on all 11 attention workloads: the third output is bit-identical; the first two differ in at most 0.98% of their elements (in none at S = 571), by at most 0.17 of the oracle's tolerance, the pattern a different summation order gives.
  - Three fresh runs give bit-identical outputs.
  - XLA's own numerics verifier, which runs the kernel through a second code generator and compares, reports no difference for the merged kernel (run at two shapes).
- **v1 fails the oracle at one evaluation shape, S = 417,** on one output, at 1.32 of the tolerance. c1's output there is the same array bit for bit, so the failure is v1's and the gate's rule excludes it. It is a finding about v1: on the other ten attention workloads v1's worst output is at 0.62 to 0.97 of the tolerance, which is derived from FlashAttention's own fp16 error. The cause is not established.
- **Cost: memory.** The merged kernel keeps both inputs and both outputs alive, where v1 reuses a dead input's buffer for the second output. The program needs one more S x S buffer: total buffer bytes +10% (S = 129, 130), +11% (139), +13% (199), +19% (417), +22% (571), +26% (1024), +27% (1381), +29% (2048: +192 MiB on 660 MiB). The design did not predict this, and the gate has no memory condition. Note the direction: the expert's kernel exists to keep S x S tensors out of memory, and this candidate adds one.
- **Cost: compile time.** 0.2 to 0.4 s per compile of these workloads.
- **Design score at the final stage: 3.25 of 4, below the bar of 3.3** (`candidates/c1/proposal_final.json`). Two principles rose to 4 on the gate's records (the change is inspectable and attributed by measurement; every planned test ran). Four stayed at 3: the negative tests cover 4 of the pass's 8 refusal paths; the design's audit missed the memory consequence; that cost has no guard; one path under a default-off option is not exercised. By the gate's rules a score below the bar goes into the user's decision and does not change the gate's verdict. The last of the four is a borderline call: with that principle at 4 the score is 3.40, above the bar (`candidates/c1/integrity_final.md`, last section).

### B. Measure the softmax tiles (tuning opportunity T1)

- **Idea.** For this kind of kernel XLA takes the first tile shape its cost model ranks, and the model predicts the same time for all eight shapes it considers. Measured on the A100 they differ by 1.1 to 2.9 x, and v1's choice is often among the slowest. The option `xla_gpu_fusion_autotune_top_k_configs=8` (default 1) makes the autotuner time the eight and keep the fastest.
- **Modification if promoted.** One line (the option's default), or a rule such as "measure the best tilings when their predicted times tie": rung L1, a policy. It changes autotuning, so every gate measurement of it must tune afresh on every side.
- **Speed-up on the training shapes:** 1.034, 1.052, 1.273, 1.249 x. All of it is in the two softmax kernels.
- **Cost.** 0.3 to 2.6 s of compile time for the two kernels here. (An earlier message said about 80 s for the largest shape. That was wrong: it was the cold start of the first process of a job.)
- **How far its measurements can be trusted.** Where both exist, the autotuner's own timing of a softmax tiling and this experiment's timing of the same kernel agree within 4% (v1's two tiles and the two measured winners at S = 2048). That matters because of what C shows.
- **Not established.** Anything beyond the four training shapes: no evaluation shapes, no models, no repeats.

### C. Search all GEMM tiles (tuning opportunity T3)

- **Idea.** The GEMM autotuner measures a fixed list of 30 tile configurations for the A100. `xla_gpu_exhaustive_tiling_search=true` measures the whole search space instead (about 500 to 860 configurations per GEMM here), and finds faster tiles for the small shapes: the list has no tile with 32 rows, which is what wins for all five GEMMs at S = 139.
- **Speed-up on the training shapes:** 1.161, 1.061, 1.002, 1.015 x. It helps most where XLA is already ahead of the expert.
- **Cost.** 74 to 105 s of compile time against about 5 s.
- **Its result is not stable, and it can make a program slower.** At S = 2048 the search finds two tiles for the two large GEMMs that its own timings cannot tell apart (288 to 300 µs and 290 to 293 µs in two logged compiles), so which one a compile keeps is a coin flip: in five compiles, the first for both GEMMs twice, the second for both twice, one of each once. In the program the two are not equal: the kernel with the second tile takes 500 µs against 325 µs. A plain run of the compiled programs without the profiler confirms it: 3.49 ms per call with the second tile, 3.07 ms with the first, 3.14 ms for v1. So a compile with the option ends up 2% faster than v1 at this shape or 11% slower, at random. The autotuner's timing of that one configuration does not predict how the kernel runs in the program; why is not established (`tuning_opportunities.md`, last section).
- **Modification if promoted.** Not the option itself. The cheaper form is new entries in the A100's list (`default_configs/a100.txtpb`, a target-gated table, rung L1): a small search costs little compile time. Each new entry would have to be shown faster in the program, not only in the autotuner's timing.
- **Not established.** Which entries to add: the winners differ by shape and by GEMM, and the evidence is one family. The GEMM family itself (fam01) was not run with the option.

### A + B, B + C, A + B + C

- **A + B:** 1.117, 1.154, 1.378, 1.370 x. The two overlap: both act on the softmax part, and each alone already takes most of it. It needs no further source change: the autotuner measures tilings of the merged two-output kernel without error.
- **B + C:** 1.200, 1.125, 1.274, 1.264 x. They act on different kernels and their gains multiply.
- **A + B + C:** 1.345, 1.247, 1.378, 1.169 x. The best result at the three smaller shapes; at S = 2048 it is below A alone, because that compile kept C's slower tile. With the other tile it would be about 1.39 x there (estimated from the kernel times, not measured).

### D. A fused attention kernel (gap r01-g3)

Not attempted this round. It would keep the S x S intermediates out of global memory, as FlashAttention does, and needs a new fusion kind or a hand-written kernel (rung L4 or L5), with a design review and evidence of reuse beyond one family. It is the only strategy here that would lower memory use instead of raising it. What is left for it in time after A + B is small at the large shapes (next table).

## 3. Against the expert

XLA time ÷ FlashAttention-2 time on the training shapes. The first row is the round's pairing measurement; the others divide it by the speed-ups above, which come from other runs, so they are indicative. Below 1 means XLA is faster.

| | S = 139 | 199 | 571 | 2048 |
|---|---|---|---|---|
| XLA v1 | 0.69 | 1.29 | 1.43 | 1.33 |
| A: c1 | 0.63 | 1.11 | 1.15 | 1.02 |
| B: measured softmax tiles | 0.67 | 1.23 | 1.13 | 1.07 |
| C: all GEMM tiles | 0.60 | 1.22 | 1.43 | 1.31 |
| A + B | 0.62 | 1.12 | 1.04 | 0.97 |
| B + C | 0.58 | 1.15 | 1.13 | 1.05 |
| A + B + C | 0.52 | 1.03 | 1.04 | 1.14 |

The gate does not run the expert, so nothing is established for the evaluation shapes.

## 4. How the strategies relate

- **A and B overlap; C is separate.** A and B both shorten the softmax part; C acts on the GEMMs.
- **If B were adopted, A's contribution would be its own 1.08 to 1.10 x,** with its memory cost unchanged. A's larger gains at default options come from a tile choice that B would make properly for both.
- **Every candidate is cut from the current version.** Accepting A and later promoting B means B is built and gated on top of A (as v2), not merged side by side. A further candidate in this round gets a new evaluation set; the one opened for c1 is now seen.
- **The round allows 3 candidates;** 1 is used.

## 5. What it cost

| | Jobs | A100 node-hours | Note |
|---|---|---|---|
| Pairing of the round's batch (experts and XLA v1) | 1 (+1 CPU) | 1.9 | |
| Triage experiments, development of c1, informative runs after the freeze | 14 (+3 CPU) | 4.3 | B and C were measured here, with their combinations |
| Gate of c1 | 4 (+2 CPU) | 1.8 | build and tests ran on CPU nodes (0.2 node-hours) |
| Model-suite selection and v1 baselines (S0 work that ran during the round) | 11 (+1 CPU) | 7.7 | 24 models were judged to find the 12 of the suite; the baseline of the 12 is still running |
| **Round r01** | **30 (+7 CPU)** | **15.8** | about 285 service units at about 18 per A100 node-hour |

- Queue: the jobs waited 20.7 hours in sum (a job queued behind another of this user's jobs counts in full); the partition's 24 nodes were held by long jobs all day.
- Before the round, setup and S0 since 2026-11-24: 14 jobs, 4.8 A100 node-hours. Balance of the allocation: 28,183 service units of 28,379 at the start (the display lags).
- Agent, since S0 began (`versions/usage/usage_ledger.jsonl`, checkpoint "S8 r01 c1"): 235.9 million tokens of evolution work, of which 2.9 million were not read from cache and 0.94 million were output, in 555 model calls; active time at most 11.1 hours (it includes queue waits). Tool building in the same period: 101.7 million tokens.
- Candidate c1 itself: 0 build-fix attempts, 0 design revisions, 1 of the round's 3 candidates.

## 6. What is not established

- Any number for B, C and the combinations on shapes other than the four training shapes, and whether they hold when the compile is repeated.
- Anything outside one family: A's reach is the attention family, and in no model of the suite does the pass find a pair to merge.
- A's gain on shapes where the cost model's tile for the merged kernel is worse than at S = 1381; nine timed shapes show 1.035 to 1.31 x and no loss.
- Behaviour at a free-running GPU clock: every time here is at the base clock.
- Transfer to families the experiment has not seen: only the held-out evaluation at the very end can show it.

## 7. Recommendation, and the decisions that are the user's

*As of 2026-11-25. The recommendation is updated in section 8.5.*

**Recommendation** (the agent's; the choice is the user's):

1. **Accept A (c1) as v2, if its memory cost is acceptable.** It is the only strategy with evidence on shapes that were not seen, it passed every gate condition with no workload slower, and it is a compiler change of the kind the experiment is about. B can be built on top of it. The reasons against: +10% to +29% buffer memory for a gain whose own part is 8% to 10%, in a workload where the expert's whole point is to save that memory; and a design score of 3.25. If memory weighs more than a tenth of the time, decline A and take B alone.
2. **Let B (measured softmax tiles) become a candidate,** on top of v2 if A is accepted. It holds the larger part of the softmax gap at the large shapes (1.25 to 1.27 x), costs one line and at most a few seconds of compile time, and its measurements agree with this experiment's timing where both exist. It needs the rule decision (a tuning opportunity becomes a candidate), a gate with fresh autotuning on every side, and a new evaluation set: about 2 A100 node-hours.
3. **Do not promote C in its present form.** Its gain is small where there is a gap, it multiplies compile time by 15 to 20, and it keeps a slower tile at random. Keep its finding (the A100's list has no 32-row tile) for a later table candidate with evidence from more than one family.
4. **Leave D for a later round,** unless the gap that remains at S = 199 after A + B (about 1.1 x) matters more than the next families.

**The decisions that are the user's:**

1. **M7 for c1:** merge it as v2, decline it, or ask for a revised candidate (a revised one is a new candidate with a new evaluation set).
2. **Whether a tuning opportunity may become a candidate** (B, and in another form C). The rule "record only, no patch" is shared with the IREE part.
3. **Whether round r01 goes on** (2 of its 3 candidates are unused) **or closes** after the decision on c1.

**Three findings from this round that concern the other stacks too:**

- The oracle's largest-error figure cannot tell two correct fp16 programs apart; outputs have to be compared element by element (`tacc/compare_sides.py`).
- XLA v1's fp16 attention sits at 0.62 to 0.97 of the tolerance derived from FlashAttention's own fp16 error, and misses it on one evaluation shape. A stack that is judged by that rule can fail a fresh shape without any compiler change.
- A compiler's own autotuning measurement and the experiment's timing can rank a configuration differently (C above). A tuning strategy has to be judged in the program, with the autotuner run afresh on every side.

## 8. Update of 2026-11-26: the two conditions, the hardware reasons, and a fifth strategy

Made at the user's instruction after the discussion with the owner of the IREE part (ledger, `user_instruction`). Sections 1 to 7 stand as written on 2026-11-25; where this section gives a newer result, it replaces the older one. B and A + B are now measured on the whole cohort, not on the training shapes only.

### 8.1 The two conditions, strategy by strategy

A strategy counts when both hold at once:

1. **On the round's evaluation shapes it is faster than v1,** both timed in the same ABBA runs. As in the gate's M4, this counts every evaluation shape whose program changed, in both families: the round's evaluation set has 6 GEMM and 6 attention shapes (`eval_sets/seed20262124.json`). The bar is the gate's too: geometric mean at least 1.02, and the lower end of the 95% interval above 1.0.
2. **Nothing seen so far regresses** (M2 and M5): no new oracle failure, and no timed workload more than 5% slower than v1 in both halves of its run. "Seen so far" is every workload of the round (the 12 evaluation shapes and the 10 training workloads: 8 training shapes and 2 scaled-input checks) and the 12 models of the suite. Round r01 is the first round, so there is no earlier batch.

The cohort is the one of c1's gate. B and A + B were run on it with the gate's timing (cold caches, base clock, ABBA, 20 calls per side; model L3_3 on the reduced protocol, 3 single-call samples per side, MEASUREMENT §7), as informative runs, not gates. In these runs the 4 attention training shapes (S = 139, 199, 571, 2048) were not run again: they were timed with the same protocol in the earlier runs of section 2.

| | Condition 1: evaluation shapes, geomean (95% interval) | S = 129 | 130 | 1023 x 1024 | 1024 | 1381 | GEMM evaluation shapes whose program changed | Condition 2: the 22 kernel workloads | Condition 2: the 12 models | Both met |
|---|---|---|---|---|---|---|---|---|---|---|
| A (c1) | **1.127** (1.064 to 1.213), 5 shapes | 1.099 | 1.083 | 1.137 | 1.296 | 1.035 | none: all 6 identical to v1's | 22 at the gate: the 11 attention programs change and every timed one is faster (worst ratio 0.967); GEMM programs identical | all 12 programs identical to v1's | **yes** (its gate) |
| B (measure 8 tiles) | **1.052** (1.014 to 1.109), 7 shapes; before the correction ~~1.072 (1.025 to 1.143)~~ | 1.039 | 1.013 | 1.074 | 1.214 | 1.031 | 4096³: 1.010; 40 x 3776 x 656: 1.000 | 18 in this run: 11 programs change (7 attention, 4 GEMM); worst ratio 1.000; no new failure. The 4 attention training shapes (earlier runs, section 2): 1.03 to 1.27 x faster | 11 of 12 programs change (all but L3_27), all timed: worst ratio 1.011 (L3_10), none over the limit | **yes** (informative run, not a gate) |
| A + B | **1.151** (1.066 to 1.250), 6 shapes; before the correction ~~1.187 (1.127 to 1.276)~~ | 1.151 | 1.136 | 1.190 | 1.367 | 1.106 | 4096³: 0.989 | 18 in this run: 10 programs change (7 attention, 3 GEMM); worst ratio 1.011 (a GEMM configuration re-picked, 8.2); no new failure. Training shapes (section 2): 1.12 to 1.38 x faster | 11 of 12 programs change (all but L3_19), all timed: **L3_17 at 1.051 is over the limit**, then L3_34 at 1.022 | **not as measured**; yes on the kernels the two strategies change (8.2) |
| C (search all GEMM tiles) | not run | | | | | | | **fails** on existing evidence: at S = 2048 it keeps a tile 11% slower than v1 in 2 of 5 compiles | | no |
| D, E | not built | | | | | | | | | |

In the condition 1 columns a number is a speed-up, v1's time over the strategy's: above 1 is faster. In the condition 2 columns a ratio is the strategy's time over v1's: above 1 is slower. Every number is in `rounds/r01/ledger.jsonl` (records `experiment_result` of jobs 3615566 to 3615950, and the record `correction` of 2026-11-26) and can be recomputed with `tacc/cohort_table.py`: `python3 tacc/cohort_table.py rounds/r01/cohort_eval/v1 topk8 --eval rounds/r01/cohort_eval/wids_eval_all.txt --regression rounds/r01/cohort_eval/wids_regression.txt` for B, and the same with `rounds/r01/cohort_eval/c1` for A + B.

- **Correction of 2026-11-26 (the agent's mistake).** The first version of this table, and of the briefs, gave condition 1 for B and A + B on the 6 attention evaluation shapes only (`--eval rounds/r01/cohort_eval/wids_fam20_eval.txt`): B 1.072 (1.025 to 1.143), A + B 1.187 (1.127 to 1.276). The round's evaluation set also has 6 GEMM shapes, and the gate's M4 counts every evaluation shape whose program changed.
  - A is not affected: its GEMM programs are identical to v1's, so its gate already had 5 shapes.
  - B's and A + B's fresh compiles re-picked GEMM configurations on some GEMM evaluation shapes. Neither strategy causes that, but the rule counts those shapes: B adds 4096³ (1.010) and 40 x 3776 x 656 (1.000), A + B adds 4096³ (0.989). The other GEMM evaluation shapes are identical to v1's.
  - Both still meet condition 1, and no verdict changes. Condition 2 already included these shapes.

- **The sixth evaluation shape (S = 417) is left out for every strategy.** It fails the oracle with v1 (third output at 1.32 of the bound) and fails the same way with each strategy. The gate's rule excludes a failure that v1 shows in the same run.
- **With the option the compiled program is not repeatable.** Two compiles of one module with the option kept different programs for 21 of 30 workloads, among them models that c1 does not touch. Each row of B and A + B is one sample of what a compile with the option produces.
- **What the option costs at compile time:** a median of 1.2 s on the attention programs (10.5 to 11.6 s), and up to 26 s on a model (L3_34: 23 to 49 s).

### 8.2 What the model differences are made of

Each model's ratio, split by kernel class. *Library kernels* are cuDNN convolutions and GEMMs (cuBLAS and Triton GEMM fusions). *Fusion kernels* are all the others; the strategies change some of them. "Library only" is the ratio the model would have if only its library kernels had changed, "fusion only" the same for its fusion kernels; per-kernel medians over the 20 cold calls (3 samples for L3_3). The ratio columns are those of 8.1.

| Model | B: ratio | library only | fusion only | A + B: ratio | library only | fusion only |
|---|---|---|---|---|---|---|
| L3_3 | 0.918 | 0.918 | 1.000 | 0.968 | 0.967 | 1.000 |
| L3_6 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| L3_10 | 1.011 | 1.011 | 1.000 | 1.002 | 1.002 | 1.000 |
| L3_17 | 0.998 | 1.000 | 0.998 | **1.051** | **1.053** | 0.998 |
| L3_19 | 0.990 | 0.990 | 1.000 | unchanged | | |
| L3_25 | 0.999 | 1.000 | 0.999 | 1.000 | 1.000 | 1.000 |
| L3_27 | unchanged | | | 1.000 | 1.000 | 1.000 |
| L3_29 | 1.000 | 1.001 | 0.998 | 1.001 | 1.003 | 0.999 |
| L3_32 | 1.000 | 0.997 | 1.003 | 0.998 | 0.997 | 1.002 |
| L3_34 | 0.997 | 1.000 | 0.997 | 1.022 | 1.020 | 1.003 |
| L3_45 | 0.996 | 1.000 | 0.996 | 1.000 | 1.003 | 0.997 |
| L3_46 | 0.990 | 1.000 | 0.990 | 0.991 | 1.000 | 0.991 |

B's L3_45 was timed twice by two jobs at once (a scheduling mistake, ledger `harness_mistake`); the record kept and a clean remeasure agree within 0.13% per half, and the split is from the remeasure.

- **Why the two parts differ.** The exp side of every informative run compiles from an empty autotune cache (`tools/run_workload.py` never seeds the exp side), so XLA chooses every cuDNN convolution algorithm and GEMM configuration afresh, while v1's program is one earlier compile. Neither strategy touches those choices. c1 changes Triton reduction fusions only. The option is read only for generic Triton fusions (`xla/backends/gpu/transforms/config_assigner_pass.cc:458`, `ShouldAssignConfigToTritonFusion`, and `block_level_emitter.cc:143`); convolutions are custom calls and GEMM fusions have their own path, and neither depends on the option.
- **What the strategies do to the models** (fusion kernels only): 0.990 to 1.003 on every model, for both strategies.
- **What the library kernels do** (library kernels only): 0.918 to 1.053, mostly because the fresh compile re-picked them.
  - B's L3_3 is 8% faster because its compile put one GEMM on cuBLAS instead of the Triton kernel v1's compile kept.
  - In L3_17 the compile picked cuDNN's grouped direct kernel for one convolution: 1,106 µs in the program against 639 µs for the algorithm that v1 and B's compile kept. It is the same kind of disagreement between the autotuner's timing and the program's time (about 1.7 x) as C's GEMM tile in section 2.
  - One case is not a re-pick. In A + B's L3_34, a Triton GEMM whose code and launch are identical to v1's (the identity record lists no change to it) takes 3.5% longer in the program: +130 µs over its 256 launches, 2% of the model. Why is not established; the program around it differs, the kernel does not.
- **The rule for such a difference** (`references/MEASUREMENT.md` §9.5): under fresh autotuning, a difference counts toward the limit only if it repeats in a second pair of fresh compiles. B's compile of L3_17 with the same option (c1 does not touch that model) did not repeat it. A gate of B or A + B would need that repeat for every changed model, which doubles its model timing.
- **What this says about the experiment's own measurements:** a fresh compile of a model that neither strategy changes in its library kernels moved its time by −8% to +5%. Every comparison of two compiles needs the repeat, including the final experiments, which compile every version afresh.

### 8.3 Why each strategy is faster on the hardware

From `hardware_view.md`: one call at S = 2048 under ncu's hardware counters, training shapes only; these are not gate times.

- **The gap itself is memory traffic.** XLA moves 2.08 GB through the A100's DRAM per call, FlashAttention-2 0.23 GB. At the peak bandwidth of 1.555 TB/s, 2.08 GB alone take 1,339 µs: half of v1's call. The expert never writes an S x S tensor; XLA writes four and reads each one back.
- **A (c1) removes one pass and its instructions.** In v1 both softmax kernels read the scores and the backward kernel recomputes the probabilities from them; the merged kernel reads the scores once and computes the softmax once: 0.195 GB less traffic (2.08 to 1.89 GB). At the same tile, the merged kernel executes 59% of the instructions of the two kernels it replaces and takes 76% of their time. (Corrected 2026-11-26: this said the backward kernel no longer reads the probabilities back.)
- **B changes how full each multiprocessor is.** An A100 SM has 65,536 registers and 64 warp slots, and a thread keeps its share of the tile in registers.
  - v1's backward softmax tile (8 rows) needs 164 registers per thread in a block of 256, about 42,000 registers per block. One block fits an SM, so 8 of 64 warp slots are in use; the SM issues 1.52 instructions per cycle and DRAM runs at 52% of peak. The measured 2-row tile needs 92 registers per thread: five blocks fit, 19 warps are active, 2.20 instructions per cycle, DRAM at 85%. The two tiles execute almost the same instructions (ratio 1.12); the time ratio is 1.64.
  - v1's forward tile is too small instead: at 1 row per block each thread pays its fixed index and reduction overhead on 16 elements, and the kernel executes 1.59 times the instructions of the 2-row tile and takes 1.71 times as long.
  - XLA's cost model has no term for either effect (no register or occupancy term for these fusions; `hardware_view.md` section 4). It gives every whole-row tile the same estimate, so the order of enumeration decides.
- **C has nothing to gain on the hardware.** The GEMMs that write an S x S tensor run at 39% of peak DRAM throughput with v1's tile; the smaller tile the search sometimes keeps executes twice the instructions and is slower in the program.
- **D is the only strategy that removes the S x S traffic.** A, B and C leave all four S x S tensors going through memory.

### 8.4 Strategy E: B's gain from a hardware rule instead of a measurement (designed and simulated, not built)

- **The rule.** For a fusion with a reduction and without a matrix product, among the tile candidates whose estimate lies within 5% of the best, prefer:
  1. a tile whose share per thread fits a thread's share of the register file (65,536 / 2,048 = 32 registers on the A100);
  2. just enough warps in total to fill the device's 108 x 64 = 6,912 warp slots;
  3. fewer warps per block.

  Both limits come from XLA's device description; no shape and no table.
- **Evidence** (`hardware_view.md` section 6, job 3615672): XLA's own lists of 64 candidates at the four training shapes, each timed by XLA's autotuner. The rule's pick is 3.4% from the fastest tile on average (worst 11%); XLA's first candidate is 21% away (worst 68%), B's pick 1.2% (worst 7%).
- **Expected effect, not measured:** B's, on the shapes where B gains (S of 1023 and above), since the rule picks the kind of tile B kept there. Unlike B it costs no compile time, gives the same program every time and leaves GEMMs and every other kernel alone.
- **Modification:** about 60 lines in `xla/service/gpu/model/gpu_indexing_performance_model.cc`. The change reorders near-tied candidates and records two numbers per candidate (blocks and the largest live tile). It also adds new unit tests and updates existing ones. Rung L1, a target-gated policy. It changes what the autotuner is offered, so its gate compiles afresh on every side, with the repeat of section 8.2.
- **Why it is not built:**
  1. The framework routes a gap that an existing option closes to "tuning opportunity, no patch" (`config/experiment.json`, triage rule §3.1). E answers the same gap as B. Whether that rule allows E is decision 2 below, shared with the IREE part.
  2. Existing XLA unit tests assert the tiles the cost model picks today. E needs changes to those expectations, each to be justified, within the limit of three build-fix attempts.
  3. For small problems the rule re-picks the tile of every small reduction fusion, in the models too. Without that part it may change fewer than the five evaluation shapes that M3 asks of a one-family change.
  4. A build and a gate take about a day, a new evaluation set (c1's is now development evidence for this rule) and the round's second candidate.

### 8.5 The recommendation, updated

**Recommendation** (the agent's; the choice is the user's):

1. **Accept A (c1) as v2, if its memory cost is acceptable.** Unchanged from section 7. It is the only strategy that met both conditions under the gate itself, with no workload slower at all. Its hardware reason is now measured: it removes 0.195 GB of the 2.08 GB that one call moves through DRAM at S = 2048, and the merged kernel executes 59% of the instructions of the two kernels it replaces. Its cost is unchanged too: one more S x S buffer (+10% to +29% buffer memory) for a gain whose own part is 1.08 to 1.10 x.
2. **For the softmax tile, build E as candidate c2 on top of v2, if the two owners allow a candidate for a gap that an option closes. If they do not, record B and E and do not promote B.**
   - B now meets both conditions on the whole cohort (1.052 on the evaluation shapes after the correction in 8.1, nothing over the limit), and the kernels it changes move no model by more than 1% either way. The case against making it the default is how it decides. It times eight tiles at every compile, which costs up to 26 s on a model and gives a different program on each compile. It also trusts the autotuner's timing, which C and L3_17's convolution show can disagree with the program.
   - E puts the measured reason into the cost model: the registers a tile needs decide how many blocks fit an SM, and so how full the SM is. It costs no compile time, gives the same program every time and touches nothing else. It answers the IREE part's point that B replaces the model by a measurement. Its gain is simulated, not measured (3.4% from the best tile, against B's 1.2%), so its own gate decides.
3. **Go on with the round only for E, and only if about a day of work and about 12 A100 node-hours fit the week before the presentation;** otherwise close r01 after decision 1. Most of the node-hours are model timing. A gate of E compiles every side afresh (§9.4), so its changed models need the repeat of section 8.2, and one timing of the 12 models took about 4.5 node-hours per strategy here.
4. **C: still not in its present form. D: still for a later round.** D is the one strategy that removes the S x S traffic, which is what the expert does.

**The decisions that are the user's:**

1. **M7 for c1 (A):** merge it as v2, decline it, or ask for a revised candidate.
2. **The softmax tile:** (a) make B a candidate, which changes a default and needs the rule decision shared with the IREE part; (b) build E as candidate c2, which needs the same rule decision and about a day; (c) neither: B stays a recorded tuning opportunity and E a recorded design.
3. **Whether round r01 goes on** (two of three candidates unused) **or closes** after the decision on c1.

### 8.6 Gap closure: how much of the gap to the expert each strategy closes (reported only; it decides nothing)

The IREE part's agent proposed this figure in a methodology discussion on 2026-11-26: it is reported next to the gate's result and never replaces it. It is not a rule of the experiment until the two owners agree.

- **Definition:** gap closure = ln(t_v1 / t_strategy) / ln(t_v1 / t_FA2), the share of the log gap between v1 and FlashAttention-2 that the strategy closes. 0% is v1's time, 100% is the expert's, and above 100% is faster than the expert. "All three" is the same share over the three shapes together: the sum of the numerators over the sum of the denominators.
- **Inputs:**
  - t_v1 / t_FA2 from the round's pairing (`rounds/r01/pairing/pairing_table.json`): 1.2902, 1.4344 and 1.3303 at S = 199, 571 and 2048.
  - t_v1 / t_strategy for A from c1's gate re-timing of the training shapes (`candidates/c1/decision.md`: 1.167, 1.247, 1.309).
  - For B, A + B and C from section 2: one compile per shape, given to two decimals, so those three rows are indicative.

| | S = 199 | 571 | 2048 | All three |
|---|---|---|---|---|
| A (c1) | 61% | 61% | 94% | 72% |
| B | 19% | 66% | 78% | 57% |
| A + B | 55% | 89% | 110% | 86% |
| C | 23% | 0% | 7% | 9% |

How to use it:
- **Build it from ratios measured inside one run each:** v1 against FlashAttention-2 in the pairing run, and v1 against the strategy in the strategy's run. Never build it from absolute times of different runs: the same program measured up to 1.8% apart on different nodes (`references/MEASUREMENT.md` §11).
- **Only where the gap is readable, at least 1.25 x.** On a small gap the denominator is near zero and the share is noise. The figure does not exist at S = 139, where v1 is already faster than FlashAttention-2 (0.69), nor for GEMM, where XLA matches or beats the expert (pairing outcome `parity`).
- **Training shapes only.** The strategies were designed on these shapes, so the figure flatters them, and the gate's evaluation shapes have no expert time. It decides nothing: acceptance stays with the gate (M4 against v_r, M5 against v_r and v1), and the final result stays G(v) against v1.
