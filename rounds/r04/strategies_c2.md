# Round r04 (run v2): the strategies after c2's gate

**Status: 2026-11-30, about 23:25Z. Candidate c2's gate is complete: `ELIGIBLE_FOR_HUMAN_REVIEW`.** Nothing is merged,
and the version is still v3. c1's `REJECT` was accepted on 2026-11-30 (16:20Z). The decisions that are the user's are
in section 6.

`strategies.md` (c1's gate) stays as written. This document takes its place for the M7 decision on c2; the round's
findings (its section 1) and strategies B, C and D are unchanged.

**Setup:**
- **Compiler and GPU:** v_r = v3 (`4b036b3`). The GPU is an NVIDIA A100-PCIE-40GB on Lonestar6. c2's gate ran on
  gpu-a100 c306-002 and gpu-a100-small v330-010 and v330-014.
- **Times:** GPU kernel times with cold caches, at the A100's base clock (`ncu --clock-control base`), as medians. Every
  ratio comes from one ABBA run in which v1, v3 and the candidate are timed together.
- **Evaluation sets:** M4 is computed on the round's second evaluation set: 90 shapes, 6 per family (seed 20265227),
  opened at c2's freeze. c1's evaluation set (seed 20265226) is validation data since c1's gate, and c2's gate checked
  it again.
- **Shapes:** GEMM shapes are [M, N, K, ta, tb, tc (, requantization shift)].

Records:
- `candidates/c2/decision.md`, with `gate.json`, `expert_report.json`, `proposal_final.json`, `review/x7_depthwise/`
  and `moved_c303-003/`;
- `strategy_numbers_c2.json` (`tacc/r04_strategy_numbers_c2.py`);
- `triage_addendum_c2.md` (experiments x5 and x6);
- `proposals/c2.json`, `c2_design.md` and `c2.review.json`.

## 1. The strategies, side by side

**Columns.**
- *All 46* and *The workloads it changes*: speed-up over v3 (= over v1) on the batch's 46 expert-kernel training
  workloads. Each is a geometric mean with a 95% bootstrap interval; a workload a strategy does not change counts as 1.
- *Unseen shapes (M4)*: the gate's geomean on the evaluation shapes it changes.
- *XLA ÷ own expert*: the geomean of XLA time over the unit's own expert time on 32 units (v3: 1.475).

B's figures come from a triage experiment, so they are indicative.

| | Strategy | All 46 | The workloads it changes | Unseen shapes (M4) | XLA ÷ own expert | Gate | Main cost or risk |
|---|---|---|---|---|---|---|---|
| A | **c1: int8 GEMMs on tensor cores** | 1.541 (1.100 to 2.265) | 5: 53.5 | 14.6 on 18; one 1.21× slower | 0.792 | **REJECT** (accepted) | a small-GEMM loss and an XLA int8 bug it exposes |
| A′ | **c2: c1 for int8 GEMMs of at least 2^24 multiply-adds, plus a guard for 8-bit integer K tiles** | **1.541** (1.100 to 2.264) | 5: **53.5** (29.8 to 82.4) | **19.0** (10.7 to 33.2) on 18, **all faster** (2.31 to 110×) | **0.792** | **ELIGIBLE_FOR_HUMAN_REVIEW** | XLA compiles int8 GEMMs about 4× longer (+0.1 to 3.1 s); memory up to 4.17× on small shapes; two small shapes c1 sped up stay on v3's path |
| B | **3xTF32 for f32 dots at precision HIGHEST** | 1.146 | 13: 1.621 (1.36 to 2.17) | not gated | 1.328 | no: it changes what HIGHEST computes, which is your decision | errors 0.16–0.26% of the oracle's bound; every f32 GEMM of the model suite would change |
| C | **f32: the autotuner's Triton choice** (r04-g2) | | 5 f32 shapes: 1.20 to 1.44× with an option | | | no | cause not established; the option loses elsewhere |
| D | **grouped GEMMs of small groups** (r04-g4) | | CUTLASS 1.38–2.38× faster on 4 shapes | | | no | a new fusion kind or emitter |
| A′ + B | both | 1.767 | 18 | | 0.713 | no | B would be gated on top of A′ |

## 2. A′: candidate c2

- **Idea.**
  - Every int8 GEMM reaches XLA as an s32 dot of widened s8 operands, which XLA runs as a CUDA-core multiply and reduce.
    c1 folded the widening into the dot so that it runs on int8 tensor cores.
  - c2 keeps that fold, with two changes, each answering one of c1's two defects:
    - **A size bound:** fold only dots of at least 2^24 multiply-adds (result elements, batch included, times K).
      Experiment x5 showed that c1's loss on the smallest shape (32×192×864, 5.3 million) is the GEMM's fixed latency
      on few output tiles, split over K or not. Every folded shape of 17 million or more gained.
    - **A guard:** `ConvertTritonGemmConfig` widens a K tile below 32 to 32 when both dot operands are 8-bit integers.
      Experiment x6 showed that v3's Triton s8 dot with a 16-wide K tile returns exactly twice the result (16,777,196
      of 16,777,216 elements) once the autotuner's numerics check is off (autotune levels 1 to 3). The A100's int8 MMA
      consumes K in steps of 32.
- **Modification.**
  - Branch `r04/c2-int8-fold-bound-guard`: c1's commit `1e68605` plus `27fe56f`. 8 files, +648 −4 against v3. c2's
    own commit: 6 files, +326 −82, made of the bound, the guard, their tests and one BUILD dependency.
  - Layers: a GPU policy for an existing pass (rung 3) and a target-gated configuration rule (rung 2).
  - Design review `READY_FOR_IMPLEMENTATION` (S = 3.0). 0 build-fix attempts, no design revision.
  - It does not change autotuning: no v3 program has an 8-bit integer dot, so every folded dot is a new instruction,
    tuned afresh.
- **Gate result** (`candidates/c2/decision.md`): **`ELIGIBLE_FOR_HUMAN_REVIEW`.**
  - **M1 build and tests: pass.** The frozen commit rebuilds to the development plugin. 4 test targets pass: 15, 11, 11
    and 52 tests, with 3 new bound tests and 4 new guard tests.
  - **M2 correctness: pass.**
    - 742 workloads: 60 training, 90 evaluation, 90 validation, 490 cumulative and 12 models. 0 new failures.
    - All 38 changed programs pass the exact integer oracle.
    - Excluded and reported: v3's 2 known failures and r02-g4.
  - **M3 reach: pass.**
    - The 3 int8 families, with 18 evaluation shapes.
    - The bound and the changed set agree exactly: every int8 workload at or above 2^24 changed (38), none below it (3).
    - Nothing else changed. The evaluator also lists one f16 depthwise convolution; that is a stale record, and section
      7 explains it.
  - **M4 gain: pass.** G = 19.046 (95% CI 10.684 to 33.219) on 18 unseen shapes; all 18 are faster.
  - **M5 hard limit: pass.**
    - The worst ratio is 0.544 against both v3 and v1: s8 → s32 32×672×800 (17.2 million multiply-adds), 1.84 times
      faster.
    - No workload is slower; nothing was flagged.
  - **M6: nothing to review.** No model changed.
  - **Design re-score: every hard gate passes.**
    - The PLANNED gates G2, G3, G5 and G6 are now PASS; G6 rests on the forced 16-wide GPU check and its PTX. P6 went
      from 3 to 4.
    - S = 3.15 is below the final-stage bar of 3.3, so the scorer says `REVISE_DESIGN`. That goes to you, as it did for
      v2 (3.25) and v3 (3.1).
- **Per workload, the unseen shapes** (cold medians in µs).
  - v1 compiles every one of them to v3's program, so each speed-up is also over v1.
  - Kernels per call change from 1–2 to 1–4 where the GEMM is split over K.

  | Family | Shape | v3 | c2 | Speed-up |
  |---|---|---|---|---|
  | s8 | 1152×15968×6208 | 114565 | 1040 | 110.1 |
  | s8 | 128×288×640 | 39.1 | 14.1 | 2.76 |
  | s8 | 3488×2304×10208 | 78700 | 973 | 80.9 |
  | s8 | 384×992×544 | 257.2 | 15.0 | 17.1 |
  | s8 | 4224×5920×1120 | 19349 | 348 | 55.6 |
  | s8 | 5856×320×416 | 922.6 | 33.5 | 27.5 |
  | s8 → f16 | 128×1216×1024 | 109.6 | 18.9 | 5.80 |
  | s8 → f16 | 2112×288×736 | 392.4 | 19.8 | 19.8 |
  | s8 → f16 | 256×384×352 | 45.8 | 10.7 | 4.28 |
  | s8 → f16 | 2816×224×10656 | 6614 | 129.8 | 51.0 |
  | s8 → f16 | 288×224×384 | 31.6 | 13.7 | 2.31 |
  | s8 → f16 | 32×2976×10816 | 982.0 | 48.1 | 20.4 |
  | s8 → s32 | 2048×992×12864 | 26028 | 279.7 | 93.0 |
  | s8 → s32 | 32×192×14592 | 86.7 | 21.1 | 4.10 |
  | s8 → s32 | 3936×32×448 | 61.4 | 9.1 | 6.75 |
  | s8 → s32 | 4992×1152×1376 | 4538 | 98.3 | 46.1 |
  | s8 → s32 | 64×11456×4608 | 3087 | 60.9 | 50.7 |
  | s8 → s32 | 64×14272×608 | 703.4 | 29.7 | 23.7 |

- **Training workloads:** 18.2 to 87.5 times faster than v3 (geomean 53.5), with programs identical to c1's.
- **Validation shapes** (c1's evaluation set):
  - The 15 folded shapes are 1.84 to 88.2 times faster (geomean 24.1).
  - The 3 below the bound keep v3's program, which removes c1's 1.21× loss.
  - It also gives up c1's 1.47× and 1.86× gains on two of them (s8 → f16 64×480×320 and s8 → s32 32×576×704;
    unsplit, x5 measured 3.07× and 2.52×).
- **Noise:**
  - 75 timing records at the base clock, 0 warnings.
  - The A/A floor is 0.42% for an overall ratio, with 0 false M5 flags in 12 comparisons.
  - The smallest gain, 1.84×, is far outside it.
- **Costs to XLA's users:**
  - XLA's own compile of a changed program takes 3.96× v3's (median; 0.59 to 3.71 s against 0.11 to 0.96 s). The
    whole compile process takes 1.27×.
  - Buffer memory is 0.23 to 4.17 times v3's. The largest ratio is on a small shape (0.33 MB to 1.36 MB); the largest
    growth is from 17.6 MB to 48.7 MB, on a GEMM split over K.

## 3. Against the expert

XLA ÷ expert time, geometric mean. The expert times come from the pairing session and A′'s speed-ups from its gate, so
these figures are indicative. A′'s training programs are c1's, so A′ equals A here.

| | v3 | A′ (c2) | B (experiment) | A′ + B |
|---|---|---|---|---|
| Own expert, 32 units with a time of their own | 1.475 | **0.792** | 1.328 | 0.713 |
| — int8, s8 result (K0812, K0816, K0837) | 32.9 | **0.795** | 32.9 | 0.795 |
| — int8, f16 result (K0468) | 101.6 | **1.268** | 101.6 | 1.268 |
| — int8, s32 result (K0828) | 83.2 | **1.080** | 83.2 | 1.080 |
| Units where XLA beats its own expert | 19 of 32 | 22 | 20 | 23 |
| Fastest expert, 41 workloads | 1.414 | 0.870 | 1.244 | 0.765 |

## 4. How the strategies relate

- **Approving A′ makes v4** = v3 + c1's commit + c2's commit.
- **B would be c3,** cut from v4 if A′ is merged (otherwise from v3), with the round's third evaluation set.
- **B and C touch the same f32 GEMMs,** so C's finding would need checking again after B.
- **Round limits:** 2 of 3 candidates used, with 0 build fixes and no design revision.

## 5. What c2 cost

- **A100 node time:** about 13.5 node-hours on the held nodes, at most 41 SU at 3 SU per node-hour. Held nodes are
  charged whether busy or not.

  | Step | Time |
  |---|---|
  | Experiments x5 and x6 | 1.54 h |
  | S6 development and G6 check | about 1 h, mostly waiting for the build |
  | The gate's 6 shards | 10.95 h, including about 50 minutes of each of the first 3 waiting for M1 |
  | Experiment x7 | 0.04 h |
- **CPU jobs:** 2 development-queue builds, 9 minutes together. The gate build waited about 45 minutes in the queue.
- **Allocation balance:** 27,377 SU at 23:24Z, against 27,447 SU at c1's S8 (11:14Z). It is shared with the v1 run, and
  running jobs are not charged yet.
- **Agent usage** (`tools/usage.py`, v2 window, between the checkpoints "S8 r04 c1 REJECT" at 11:20Z and "S8 r04 c2
  ELIGIBLE_FOR_HUMAN_REVIEW" at 23:23Z on 2026-11-30):
  - evolution: 108.2 million tokens, almost all read from cache, of which 0.58 million were output;
  - 8.4 active hours, including waits for jobs.

## 6. Recommendation, and the decisions that are the user's

**Recommendation** (the agent's; the choice is the user's): **approve c2 as v4.**
- It closes the round's largest gap. XLA goes from 11 to 102 times behind CUTLASS on the int8 units to within 1.27
  times, and ahead of the 3 requantizing units.
- It is faster on every one of the 18 unseen int8 shapes, by 2.31 to 110 times. It changes no other program, and no
  workload is slower.
- It fixes a latent XLA bug in v3: Triton int8 GEMMs with a 16-wide K tile return twice the right result.
- What it costs: 0.1 to 3.1 s more XLA compile time per int8 GEMM program (median 3.96× v3's), more buffer memory on small split
  GEMMs, and two small shapes left on v3's path. Its design score (3.15) is below the final bar, like v2's and v3's.
- After an approval: S9 rebuilds v4 from its tag, reruns the full cumulative suite and registers v4. In rounds 1 and 2
  that took 5.5 to 7 hours. Round r04 then closes, and round r05, the last batch, starts on v4.

**The decisions that are yours:**
1. **M7 on c2:** approve (v4), or reject (v3 stays; the round can still try one more candidate).
2. **B:** whether XLA may compute f32 dots at precision HIGHEST as 3xTF32. Still open; I recommend not as the default.
3. **The M2 rule:** whether a run-limit hit on a program identical to v_r's must be confirmed on another node before it
   counts. Still open. This round adds a third c303-003 case (section 7).
4. **The XLA bug:** whether to report the int8 `block_k = 16` doubling upstream. Still open; nothing has been sent.

## 7. Findings that concern the protocol and the harness

- **Stale compile records from a faulty node** (ledger: experiment x7, records_moved, harness_mistake; 23:16Z).
  - Round 3's report recorded `v2d_depthwise2d_f16/44x14x14x512x3x3x1x1/normal` as a known failure: no compile within
    1800 s on v1, v3 and c1 alike. c1's decision repeated it.
  - All four of those compiles ran on c303-003 and stalled in the autotuner's cuDNN runs.
  - On a good node (x7), v3 and v1 compile it in 54 and 18 s. Their programs are identical to c2's, and the checks pass.
  - The gate reuses one compile per key, so those timeouts made the workload look "changed" in c2's gate.
  - The four records, the only failed compiles in the cache, are moved aside (not deleted), so the next gate compiles
    them afresh. No gate outcome changes.
- **The M2 rule, again.** A faulty node's results persist through the compile cache, not only through check runs. That
  is one more reason to confirm run-limit hits on unchanged programs on another node (decision 3).

## 8. What is not established

- **Other GPUs:** the fold admits compute capability ≥ 8.0. It and the bound were measured on the A100 only.
- **A better bound:** no rule was found that keeps the two gaining shapes between 5.3 and 16.8 million multiply-adds
  folded while leaving the 5.3-million loss out.
- **Every path through the guard:** that every path to code generation passes the guard is read from source; only the
  override path was run on the GPU.
- **c1 against c2:** on 4 of the 15 validation shapes their programs differ (c2 is faster on two of them). Whether
  c2's guard or autotuning noise caused that is not established.
- **Unseen inputs:** int8 dots with K above 2^17 − 1 stay unfolded, and the suite has none. No model of the suite has
  an int8 dot.
- **c303-003:** why the node stalls is not established.
- **The A/A floor of the gate nodes themselves:** it was measured on another node of the same type.
