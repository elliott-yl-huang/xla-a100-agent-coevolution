# Round r02 (run v2): the strategies, side by side

**Status: 2026-11-29, about 03:10Z. Both candidates' gates are complete, and both are `ELIGIBLE_FOR_HUMAN_REVIEW`.**
Nothing is merged, and the version is still v2. The decisions that are the user's are in section 7.

**Setup.**
- **Compiler and GPU:** the current version v_r is v2 (`c385181`: v1 = `openxla/xla@97b8433b` plus round 1's fused
  attention forward). The GPU is an NVIDIA A100 on Lonestar6 (gpu-a100-small nodes v330-015 and v330-002).
- **Times:** GPU kernel times with cold caches, at the A100's base clock (`ncu --clock-control base`), as medians.
  Every ratio comes from one ABBA run in which v1, v2 and the candidate are timed together.
- **The speed-up is measured on the batch's expert-kernel workloads,** as the user asked on 2026-11-26.
  - Batch 2 is training backward: attention backward (FlashAttention-2/3 forward+backward units) and convolution
    gradients (CUTLASS data-gradient and weight-gradient units, 2-D and 3-D).
  - It has 47 unit entries, one training workload each (kind normal), and 61 training workloads with the scaled kinds.
  - The gate's M4 is reported as well. It is computed on each candidate's own sealed evaluation shapes (72 each).
- **v1 and v2 compile all 47 training workloads to the same programs** (the gates' program hashes). So every speed-up
  over v2 below is also the speed-up over v1.
- **Shape notation:**
  - attention backward: [B, Hq, Hkv, S, D, causal, softcap];
  - convolutions: [N, (D,) H, W, C_in, C_out, filter, stride, padding].

Records:
- the round: `strategy_numbers.json` (`tacc/r02_strategy_numbers.py`), `diagnosis.md`, `gaps.json`,
  `tuning_opportunities.md`;
- each candidate: `candidates/c1/decision.md` and `candidates/c2/decision.md`, with `gate.json` and
  `expert_report.json`.

## 1. What the round found

XLA v2 time ÷ the unit's own expert kernel time, geometric mean per family (pairing session, where XLA and the experts
were timed together). Above 1, XLA is slower. Many CUTLASS convolution units have no time of their own: they failed to
build or to pass the oracle on some shapes (the pairing table calls these families incomplete).

| Family | Units (with own time) | XLA v2 ÷ own expert | XLA v2 ÷ fastest expert | Gap |
|---|---|---|---|---|
| Attention backward, f16 | 14 (13) | 1.89 (0.75 to 5.05) | 1.99 | **r02-g1**: the S × S scores, probabilities and their gradients go through device memory, in 7 to 12 kernels |
| Attention backward, bf16 | 6 (6) | 0.70 (0.02 to 2.30) | 1.51 | r02-g1 |
| 3-D conv gradients, f16 → f32 (dgrad, wgrad) | 2 (2) | 0.82, 0.078 | 0.82, 0.078 | **r02-g2**: channels-first layouts, so XLA and cuDNN transpose around cuDNN's tensor-core kernel |
| 2-D conv data gradient, f16 → f32 | 5 (5) | 0.95 | 1.14 | **r02-g3**: the f32 result is a separate convert kernel; no candidate (section 4) |
| Other conv gradients (2-D f16, f32; 3-D f32; 2-D wgrad) | 20 (6) | 0.03 to 0.75 | 0.03 to 0.56 | none: XLA (cuDNN) is ahead |
| Attention backward f16, head size 192, no mask (1 shape) | | | | **r02-g4**: fails the oracle on v1 and v2 (1.29 × the bound): the frontend rounds 1/√192 to f16; reported, no compiler patch |

- **Overall:** over its 33 units with a time of their own, XLA v2 takes 0.65× the unit's own expert time. Over 39
  workloads it takes 0.61× the fastest expert's time. XLA is already faster than its own expert on 16 of the 33.
- The convolution units pull these means down: XLA runs those convolutions in cuDNN, which is far ahead of the CUTLASS
  units. The gaps worth closing are in attention backward. Its f16 family takes 1.89× its own experts' time.

## 2. The strategies

Speed-up over v2 (= over v1) on the 47 training workloads: geometric mean, with a 95% bootstrap interval using the
gate's resamples and seed. A workload a strategy does not change counts as 1.

| | Strategy | What it changes in XLA | All 47 | The workloads it changes | XLA ÷ own expert (v2: 0.651) | Gated | Main cost or risk |
|---|---|---|---|---|---|---|---|
| A | **c2: attention backward as three fused kernels** | three fusion kinds, their Triton emitters and a new pattern in round 1's pass; +2961/−18 lines, 16 files; on by default for compute capability ≥ 8.0 | **1.095** (1.025 to 1.187) | 7: **1.842** (1.399 to 2.393), 0.967 to 2.768 | 0.572 | **yes: M4 G = 2.263 (1.751 to 2.923) on 5 unseen shapes, 1.485 to 3.302** | one training workload 3.4% slower; batch size 1 not matched; design score 3.10, below the 3.3 bar; 2961 lines |
| B | **c1: 16-bit 3-D convolutions channels-last** | one layout rule extended from rank 4 to rank 5 (rung 2); +14/−4 lines and 3 tests | 1.016 (1.000 to 1.042) | 2: **1.461** (1.399 to 1.525) | 0.636 | **yes: M4 G = 1.538 (1.384 to 1.732) on 12 unseen shapes, 1.250 to 2.261, nothing slower** | XLA's compile of a changed program takes 3.5× as long (new autotuning) |
| B1 | **The option `xla_gpu_force_conv_nhwc=true`** | nothing: a per-compile option (rung 1; tuning: recorded, not patched) | not measured on all 47; on 6 others tried, 0.991 to 0.998 (f32 3-D) or unchanged (2-D f16) | B's 2: 1.523 and 1.399 | | no | turns every convolution of a module channels-last, f32 included, with no gain there |
| A + B | c2 and c1 | A's and B's | **1.113** (1.040 to 1.206) | 9 | 0.559 | no: one is rebased and gated again | A's and B's |

- **Both A and B have evidence on shapes that were not seen during their design:** each its own sealed evaluation set
  of 72 shapes, opened after its freeze.
- **No workload is changed by both A and B,** in any tier of either gate (checked on the 284 workloads the two gates
  share). A + B is therefore the product of the two on the training workloads. The two were never compiled together.
- **The cumulative suite (139 workloads) and the model suite (12 models):** neither candidate changes any of their
  programs, by the identity check. So both are at 1.000 against v2 there. Against v1, they keep v2's gains from round 1:
  19 cumulative programs differ between v1 and v2, all from round 1's change.

### A. Candidate c2: the attention backward as three fused kernels

- **Idea.**
  - v2 computes attention's backward as 5 GEMM kernels and 2 softmax-gradient kernels. It writes the S × S scores,
    probabilities and their gradients to device memory.
  - c2 replaces them with three Triton kernels that keep those tiles on chip. They recompute the tiles from per-row
    statistics, as FlashAttention-2's backward does, but with no atomics, so the result is deterministic:
    1. statistics: the row max m, the row sum l and rowsum(dP ∘ P);
    2. dQ;
    3. dK and dV, per query head. The group sum of grouped-query attention stays an XLA reduction.
- **Rule.**
  - Applies on compute capability ≥ 8.0, to f16 and bf16, at padded head size ≤ 64. At padded head size 128 it applies
    only when at most 2/3 of the score tiles are computed (a causal mask).
  - It was set from tile sweeps on training workloads only. At head size 128 without a mask, the fused form lost
    (0.66–0.81×).
- **Modification.**
  - Branch `r02/c2-fused-attention-backward`, frozen commit `d3d284f`, cut from v2. 16 files, +2961/−18 lines.
  - It extends round 1's `FusedAttentionRewriter` and its fused-attention emitter: three fusion kinds whose
    computations are the original HLO, one Triton emitter for each, and exclusions in the same consumers as round 1's
    kind.
  - Layer: fusion and code generation (rung 5). The S5 design review returned READY_FOR_IMPLEMENTATION (S 3.0).
  - 1 build-fix attempt (a test-only rename), 0 design revisions. It does not change autotuning.
  - It also fixes three latent holes in round 1's forward matcher (section 4).
- **Gate result** (`candidates/c2/decision.md`): **ELIGIBLE_FOR_HUMAN_REVIEW.**
  - **M1 build and tests: pass.** 7 test targets, run again with `--nocache_test_results`. Two planned tests that the
    frozen commit lacked ran as gate-side evidence (section 7).
  - **M2 correctness: pass.** 356 workloads (61 training, 72 evaluation, c1's 72 as validation, 139 cumulative, 12
    models), 0 new failures. The same 3 are excluded as in c1's gate: they fail on all three sides with unchanged
    programs.
  - **M3 reach: pass.** 2 families, 5 evaluation shapes.
  - **M4 gain: pass.** G = 2.263 on the 5 shapes, 1.485 to 3.302 each.
  - **M5 hard limit: pass,** with a worst ratio of 1.035: one training workload is 3.4% slower (below). That is within
    the limit of 1.05, and it is real: the same in both ABBA halves, and 5 times the larger A/A floor.
  - **M6: nothing to review.** No model's program changed.
  - **Hardware safety (G6): no open item.** The PTX of all three kernels was read. The sanitizers found 0 errors, on
    training workloads and on adverse development shapes, with both tilings.
- **Kernels and memory.** 7 to 9 kernels per call become 3 to 5. Buffer memory falls to 2–23% of v2's, because the
  S × S tensors are never written. XLA's own compile takes a median 0.77× v2's time.
- **On the expert-kernel workloads:**

  | Unit | Own expert | Workload | Speed-up | XLA ÷ own expert, v2 → c2 |
  |---|---|---|---|---|
  | K0150 | FA2 backward, hd 32, causal | f16 2×32×32×2048×32, causal | 2.768 | 5.05 → 1.82 |
  | K0151 | FA2 backward, hd 64, causal | f16 2×32×32×2048×64, causal | 2.552 | 3.64 → 1.43 |
  | K0146 | FA3 backward, hd 64 | f16 2×32×8×2048×64, causal | 2.509 | 3.73 → 1.48 |
  | K0164 | FA2 backward, hd 32 | f16 2×32×32×2048×32 | 1.990 | 3.25 → 1.63 |
  | K0163 | FA2 backward, hd 64, bf16 | bf16 2×32×32×2048×64 | 1.528 | 2.30 → 1.50 |
  | K0154 | FA2 backward, hd 96, causal | f16 2×32×32×2048×96, causal | 1.380 | 2.81 → 2.03 |
  | K0171 | FA3 backward, hd 64, bf16, softcap | bf16 2×32×8×2048×64, softcap 50 | **0.967** | 0.016 → 0.017 |

  - **The gap that remains.** c2 cuts XLA's distance to these experts from 2.3–5.0× to 1.4–2.0×, but every expert
    except K0171's stays faster.
  - **K0171** is an outlier. Its own expert, FA3's softcap backward, takes 365 ms on the A100. Against the fastest
    expert there (FA2), XLA goes from 1.59× to 1.64×.
  - These ratios are indicative, because the expert times come from the pairing session. In the gate, all 7 of these v2
    programs differ from the ones the pairing timed, because each independent compile autotunes again. Their gate times
    lie within −0.5% to +3.2% of the pairing's.
- **Weak cases.**
  - **Softcap without a mask, at padded head size 64** (K0171's workload): 3.4% slower than v2.
    - c2's three kernels there take 33–83% longer than on the same size without softcap. v2 takes about the same time
      with or without softcap.
    - The two softcap evaluation shapes do gain: 1.88× with a causal mask, 1.49× without one at S 1182.
    - Where the loss starts is not established.
  - **Batch size 1 is not matched.**
    - At batch 1, XLA folds the transposes of the S × S operands into the dK and dV dots before c2's rewriter runs.
      The matcher accepts them only as explicit transposes.
    - Those programs stay v2's: correct, but with no gain. In the gates, 3 workloads the rule admits are affected (1
      evaluation shape, 2 of c1's).
    - A probe on development shapes (node step 143) confirms it: batch 1 is rejected ("dot contracting dimensions"),
      while batch 2 with the same 32 batch-heads is fused.
    - Round 1's forward matcher does handle batch 1: two of the cumulative prefill programs it changed have batch 1. The
      gap is in c2's backward matcher only.
  - **Head size above 128, and 128 without a mask,** are excluded by the rule. That covers 6 of the 12 evaluation shapes
    of attention backward.
  - **c2's generated kernels are slower than the triage experiment's hand-written ones.**
    - At padded head size ≤ 64, the gap is 6–29% (cross-session; on the softcap workload, 0.967 against 1.141). At 128
      the two are equal.
    - The cause is not established. Both evaluate P from the row statistics without a division, and both keep the
      program's rounding steps. The generated and the hand-written kernels have not been compared in detail.
- **Design score at the final stage: 3.10, below the 3.3 bar (REVISE_DESIGN).**
  - All hard gates pass. P2 rose to 4, from the inspected lowering and the measured per-kernel attribution. The other
    principles stay at 3.
  - P4 stays at 3 because the negative tests cover 6 rejection classes, but not the dot-dimension, score-chain and
    group-size checks. P3 carries a note on the batch-1 form.
  - Under the gate's rules the score goes to the user's decision and does not change the verdict. Round 1's c1 was in
    the same position (3.25).

### B. Candidate c1: 16-bit 3-D convolutions channels-last

- **Idea.**
  - On compute capability 8.x, XLA's layout heuristic gives channels-last (NHWC) layouts only to 2-D 16-bit
    convolutions. A 3-D one gets NCDHW.
  - So XLA transposes the frontend's channels-last tensors to NCDHW and back, and cuDNN transposes again inside, around
    the same channels-last tensor-core kernel.
  - c1 extends the existing rule to rank 5: 16-bit 3-D convolutions get NDHWC on 8.x. f32 convolutions and other GPUs
    keep their layouts.
- **Modification.**
  - Branch `r02/c1-conv3d-nhwc`, frozen commit `5d9ffaa`, cut from v2. 2 files: `layout_assignment.cc` (+14/−4) and its
    test (+100: 3 new tests).
  - Layer: a target-gated policy in an existing pass (rung 2). No design review was required.
  - 0 build-fix attempts. It does not change autotuning.
- **Gate result** (`candidates/c1/decision.md`): **ELIGIBLE_FOR_HUMAN_REVIEW.**
  - **M1 build and tests: pass.** The frozen commit rebuilds to the development plugin; `layout_assignment_test` runs
    57 tests again, all passing.
  - **M2 correctness: pass.** 284 workloads (61 training, 72 evaluation, 139 cumulative, 12 models), 0 new failures.
    3 fail on all three sides with programs c1 does not change (r02-g4, and two known from round 1).
  - **M3 reach: pass.** 2 families, 12 evaluation shapes.
  - **M4 gain: pass.** G = 1.538 on 12 unseen shapes, 1.250 to 2.261 each.
  - **M5 hard limit: pass.** Nothing is slower; the smallest gain is 1.25×. The A/A floor of this node type is 0.42%.
  - **M6: nothing to review.** No model changed.
- **Kernels and memory:** 4 to 11 kernels per call become 2 to 6; buffer memory is 0.36 to 0.99 of v2's.
- **Cost:** XLA's own compile of a changed program takes 3.5× v2's time (1.4 to 2.8 s against 0.4 to 0.5 s). The
  re-laid-out convolutions are new to the autotuner, which tunes 2 or 3 of them per program.
- **On the expert-kernel workloads:**
  - The two units it changes were already slower than XLA, and it widens that lead: K0758 dgrad3d goes from 0.82 to
    0.54 XLA ÷ expert, and K0469 wgrad3d from 0.078 to 0.056.
  - The pairing's fastest reference for dgrad3d, a library path, was 1.41× faster than v2. c1's 1.53× passes it
    (indicative, across sessions).

### B1. The option `xla_gpu_force_conv_nhwc=true` (tuning: recorded, not patched)

- It gives the same layouts per compile, with no code change. On the two training workloads: 1.523× and 1.399×, 7 → 2
  and 8 → 3 kernels, and the oracle passes (`tuning_opportunities.md`, steps 120 and 123).
- But it turns every convolution of a module channels-last, f32 included. It suits a user who knows the module and
  sets it per module. c1 makes the same choice by default, for the 16-bit 3-D class only.

### A + B

- **On the training workloads:** 1.113 (1.040 to 1.206) on all 47, with 9 workloads changed. XLA's time ÷ its own
  expert's falls to 0.559.
- **Merging both:** one becomes v3; the other is rebased onto v3 and gated again with a new evaluation set. That uses
  the round's third and last candidate slot.

## 3. Against the expert

XLA ÷ expert time, geometric mean. The expert times come from the pairing session, and the speed-ups from the gates,
so these figures are indicative.

| | v2 | A (c2) | B (c1) | A + B |
|---|---|---|---|---|
| Own expert, 33 units with a time of their own | 0.651 | 0.572 | 0.636 | 0.559 |
| — attention backward f16 (13 units) | 1.888 | **1.400** | 1.888 | 1.400 |
| — attention backward bf16 (6 units) | 0.699 | 0.655 | 0.699 | 0.655 |
| — 3-D dgrad f16 → f32 (1 unit) | 0.821 | 0.821 | **0.538** | 0.538 |
| — 3-D wgrad f16 → f32 (1 unit) | 0.078 | 0.078 | **0.056** | 0.056 |
| Units where XLA beats its own expert | 16 of 33 | 16 | 16 | 16 |
| Fastest expert, 39 workloads | 0.613 | 0.550 | 0.602 | 0.539 |

- **Where XLA is furthest behind,** attention backward f16, A takes it from 1.89× its own experts to 1.40×. No unit
  crosses to the faster side: the changed units go from 2.3–5.0× to 1.4–2.0×.
- **In the convolution families,** XLA (through cuDNN) is already ahead of the CUTLASS units, and B widens that lead.
- The A + B fastest-expert figure is computed from the rows of `strategy_numbers.json`. The other figures are in its
  summary.

## 4. How the strategies relate

- **A and B are separate.** A acts on attention backward, B on 16-bit 3-D convolution gradients. They share no code and
  no changed workload.
- **Both are cut from v2.** Merging both means: one becomes v3, the other is rebased onto v3 and gated again (a new
  evaluation set). The two together were never compiled.
- **c2 also fixes three latent holes in round 1's forward matcher** (design note section 9; MERGE_GATE section 8):
  - the softmax's reduced dimension was not checked to be the key length;
  - a mask's rows were not checked to be the query rows;
  - the kernel's 32-bit offsets were unbounded.

  No suite workload triggers them (r01's 15 prefill training programs are unchanged by c2), so these fixes arrive only
  with c2.
- **Gap r02-g3** (the f32 convert after a 16-bit 2-D data gradient) has no candidate. In the triage experiment, fusing
  the convert into the convolution measured 0.906–1.002×, so it was not pursued.
- **Gap r02-g4** is a frontend matter, which is reported, not patched. Computed with the exact f32 scale, the workload
  passes (1.293 → 0.496 of the bound).
- **Round limits:** 2 of 3 candidates used; c1 made 0 build fixes and c2 made 1; c2's one design revision is unused.

## 5. What it cost

| | A100 hours | Note |
|---|---|---|
| Pairing of batch 2 (experts and XLA v2 on the 47 workloads) | 12.53 | 13 node steps |
| Triage: the g4 diagnosis, experiments X1 to X4 and X3b to X3d, the tile sweeps | 5.07 | 13 steps |
| c1: development check, gate (4 shards) | 7.44 | 0.10 + 7.34 |
| c2: development check, G6 beyond the plan, gate (8 shards), batch-1 probe | 6.91 | 0.33 + 0.16 + 6.25 + 0.17 |
| Round 1's B experiments, finished on these nodes | 0.77 | recorded in r01 |
| Between steps, and the nodes' start checks | about 2.5 | |
| **Node jobs 3619729 and 3619831** (gpu-a100-small, one A100 each) | **35.2 so far** | 18.5 and 16.7 h at 02:52Z. Both are still held, to 08:23Z and 10:07Z on 11-30 |

- **Service units.**
  - **The node jobs:** charged when they end. The rate is at most 3 SU per hour (the full-node gpu-a100 rate), so
    at most 106 SU for the hours so far.
  - **A failed start:** an earlier node job (3619330) ended after 15 minutes with a node failure.
- **CPU jobs** (development queue, one node each):
  - c1: 2 jobs (development build; M1), 0.10 node-hours;
  - c2: 5 jobs (3 development build and test jobs; M1; the gate-side tests), 0.38 node-hours.
- **Allocation balance:** 27,826 SU on 2026-11-29, against 27,918 SU on 2026-11-27.
  - The allocation is shared with the v1 run's jobs, so the difference is not this round's alone.
  - Running jobs are not charged yet.
- **Held for later:** three gpu-a100 node jobs (3618424 to 3618426, 48 h each) are still waiting in the queue. Their
  estimated start is about 04:30Z on 2026-11-30. At most 432 SU if they run their full 48 hours.
- **Agent usage for this round** (`tools/usage.py`, between the checkpoints "S10 r01" at 2026-11-28 02:05Z and "S8 r02
  c2" at 2026-11-29 02:51Z):
  - 362.7 million tokens, almost all read from cache, of which 1.73 million were output;
  - 24.8 active hours, including waits for jobs.

## 6. What is not established

- **A and B compiled together.**
- **The cause of A's softcap slowdown,** and where among softcap shapes the loss starts.
- **Why A's generated kernels trail the triage experiment's** at padded head size ≤ 64.
- **A on more unseen shapes:** its M4 rests on 5 shapes. They all gain (1.49 to 3.30), but 5 is few.
- **A on other equivalent forms of the backward.** Batch size 1 is established as unmatched; other frontends and
  layouts were not tried.
- **Other GPUs.** A's rule admits compute capability 8.0 and later (Hopper included, with the sm_80 code path); B's
  admits 8.x. Both were measured on the A100 only.
- **Models.** Neither candidate changes any of the 12 models; no model of the suite has an attention backward or a 3-D
  convolution.
- **B on bf16 3-D convolutions, forward 3-D convolutions and 3-D convolutions with a 16-bit result.** Its rule covers
  them, but the suite has none.
- **B's compile-time cost in a real program with many convolution shapes.** Here it was about 1 to 2.4 s more per
  program.
- **A's three latent fixes of round 1's forward matcher:** only unit tests show them.
- **The A/A floor of the two gate nodes themselves.** It was measured on another node of the same type.
- **Times at a free-running clock.** Every time here is at the base clock.
- **Transfer to families the experiment has not seen.** As noted in round 1: run v2's batches cover all 9 contract
  families of the v1 run, so the v1 run's held-out split is not an untouched test for run v2.

## 7. Recommendation, and the decisions that are the user's

**Recommendation** (the agent's; the choice is the user's):

1. **Take both, B first.**
   - **Accept B (c1) as v3 now.**
     - It is the smallest and safest change of the round: +14/−4 lines in one existing rule (rung 2), plus 3 tests.
     - All 12 unseen shapes are faster (1.25 to 2.26×), and nothing is slower.
     - Its cost is compile time, on the changed programs only.
   - **Then gate A again, rebased onto v3,** as the round's third candidate (c3) with a new evaluation set. Accept it as
     v4 if it passes.
     - A is the larger gain on the batch's expert workloads: 1.095 against B's 1.016 over all 47, and 1.84× on its 7.
     - But its evidence on unseen shapes rests on 5 shapes. Its design score is below the bar, and it has a measured
       slowdown and a reach gap.
     - A second, independent evaluation set doubles its unseen evidence before it enters a version.
     - The two share no file and no workload, so the rebase is mechanical. The new gate costs about 6.5 A100 hours on
       the two held nodes, about 3 to 4 hours of wall time.
     - Each merge also has its S9 run: a rebuild from the new tag and the whole cumulative suite again. In round 1 that
       took 0.8 A100 hours.
2. **The reverse order is just as valid** if you want A's gain in the version first. Then B is the one gated again: about
   7.5 A100 hours, with less to learn from it.
3. **Not recommended now: changing A in that same slot.**
   - Matching batch 1 is a matcher change, so the design would need a new check.
   - The cause of the softcap slowdown is not established.
   - Either fits better as a candidate of a later round, or of this round if you raise its candidate limit.

**The decisions that are yours:**
1. **M7 for c1 (B):** approve it as v3, or not.
2. **M7 for c2 (A):** approve it, either directly or as the rebased c3 after a new gate, or not.
3. **If both:** the order.
4. **Optional:** whether a rebased A should also match batch size 1. That makes it a changed candidate: more work
   before its gate, in the same slot.

**Findings that concern the protocol and the harness:**
- **A data-tier slip (2026-11-28 20:05:24Z).** While c2 was still in development, I read log lines of c1's gate that
  named four of c1's evaluation shapes of the attention-backward families.
  - Under PROTOCOL section 2, that froze c2 at its last commit (`d3d284f`, 20:01Z). Nothing changed after it, and its M4
    uses its own, later evaluation set.
  - Since then, gate progress is read from counts and exit codes only.
- **c2's test plan had two items without a test in the frozen commit:** a tensor mask in the backward, and CUDA devices
  before Ampere. They ran as gate-side evidence on a test-only commit outside the patch, and passed.
- **The gate's collect tool requires every evaluation set opened in the round.** So c2's set was opened only after
  c1's gate had been evaluated; otherwise c1 would have needed runs on c2's set.
- **The gate does not check a rule against its reach.**
  - M3 counts what changed, not what should have.
  - c2's batch-1 gap came to light only when I checked every attention workload of the gate against the rule by hand.
- **A reporting tool counted different programs as session drift.**
  - `tacc/expert_report.py` reported the largest gate-versus-pairing difference over every timed workload. It is meant
    to cover only those whose v2 program is the same in both sessions.
  - For c2 none is (all 7 were compiled again and autotuned differently), so its 3.2% was a compile difference.
  - Fixed on 2026-11-29 (ledger `harness_fix`); c1's 0.21% stands.
