# Round r01: the strategies, side by side

**Status: 2026-11-25, about 17:05 CST. The gate of candidate c1 is complete: `ELIGIBLE_FOR_HUMAN_REVIEW`.** Nothing is merged; the version is v1. Three decisions are the user's; they are listed in section 7.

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
