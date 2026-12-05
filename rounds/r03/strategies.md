# Round r03 (run v2): the strategies, side by side

**Status: 2026-11-29, about 21:15Z. Candidate c1's gate is complete: `REJECT`, by M5 alone (one workload 7.2% slower,
reproduced).** Nothing is merged, and the version is still v3. The decisions that are the user's are in section 7.

**Setup.**
- **Compiler and GPU:** the current version v_r is v3 (`4b036b3`: v1 = `openxla/xla@97b8433b` plus round 1's fused
  attention forward and round 2's fused attention backward). The GPU is an NVIDIA A100-PCIE-40GB on Lonestar6 (gate:
  gpu-a100-small nodes v330-015, v330-002, v330-010 and gpu-a100 node c303-003).
- **Times:** GPU kernel times with cold caches, at the A100's base clock (`ncu --clock-control base`), as medians. Every
  ratio comes from one ABBA run in which v1, v3 and the candidate (or an experiment's side) are timed together.
- **The speed-up is measured on the batch's expert-kernel workloads,** as the user asked on 2026-11-26.
  - Batch 3 is forward convolutions: CUTLASS 2-D and 3-D implicit-GEMM units (f16, f16 → f32, f32), deconvolution,
    depthwise, grouped, a dual convolution (example 13), the scale-shift-ReLU mainloop fusion (example 25) and one
    weight gradient, in 14 families.
  - It has 44 unit entries, one training workload each (kind normal), and 62 training workloads with the scaled kinds.
  - The gate's M4 is computed on the round's sealed evaluation set: 84 shapes, 6 per family (seed 20264226).
- **v1 and v3 compile all 44 training workloads to the same programs** (the gate's program hashes). So every speed-up
  over v3 below is also the speed-up over v1.
- **Shape notation:** convolutions are [N, (D,) H, W, C_in, C_out, filter, stride, padding (, epilogue kind)].

Records:
- the round: `diagnosis.md`, `gaps.json`, `tuning_opportunities.md`, `strategy_numbers.json`
  (`tacc/r03_strategy_numbers.py`), the experiments under `inspect/experiments/` (L3D, X2, X3T, X3T2);
- the candidate: `candidates/c1/decision.md`, with `gate_after_remeasure.json`, `expert_report.json` and
  `m5_explain/`.

## 1. What the round found

XLA v3 time ÷ the unit's own expert kernel time, geometric mean per family (pairing session, where XLA and the experts
were timed together). Above 1, XLA is slower. Units without a time of their own failed to build or to pass the oracle
on their shapes.

| Family | Units (with own time) | XLA v3 ÷ own expert | XLA v3 ÷ fastest expert | Gap |
|---|---|---|---|---|
| f32 2-D forward | 6 (4) | 0.683 (0.441 to 2.303) | 0.933 | **r03-g2**: precision HIGHEST keeps XLA on cuDNN's CUDA-core kernels; CUTLASS example 28 (3xTF32 on tensor cores) is 1.42–2.30× faster on 3 shapes and passes the oracle |
| 16-bit 3-D forward, f16 → f32 | 1 (1) | 0.797 | 0.797 | **r03-g1**: channels-first layouts, so XLA and cuDNN transpose around cuDNN's channels-last kernel (44% of the time); torch's cuDNN path is 1.40× faster |
| 16-bit 3-D forward with scale-shift-ReLU | 1 (1) | 0.812 | 0.812 | r03-g1 (53% of the time in layout kernels) |
| grouped 2-D, f16 | 8 (8) | 0.410 (0.150 to 0.919) | 0.574 | **r03-o1** on one shape (per group 128 → 256 channels): cuDNN has no direct engine and the fastest one is already chosen; an observation, nothing to change |
| f32 3-D forward | 3 (2) | 0.913 (0.732 to 1.140) | 0.893 | none by the pairing (parity on all 3 shapes); experiment X3T2 found the 3xTF32 form 1.22–3.27× faster than XLA (strategy B) |
| 2-D forward f16 → f32 | 3 (3) | 0.985 (0.835 to 1.108) | 0.988 | the f32 result is a separate convert kernel, which comes from the frontend (r02-g3 again): no patch |
| 2-D forward, f16 | 12 (7) | 0.269 (0.062 to 0.582) | 0.337 | none: XLA (cuDNN) is far ahead of the CUTLASS units |
| f32 deconvolution | 3 (3) | 0.209 | 0.209 | none |
| scale-shift-ReLU 2-D, grouped f16 → f32, scale-shift-ReLU weight gradient | 3 (3) | 0.840, 0.800, 0.038 | same | none |
| dual convolution, f16 deconvolution, depthwise | 4 (0) | | | no expert unit passed; XLA is the fastest of the references |

- **Overall:** over its 32 units with a time of their own, XLA v3 takes 0.432× the unit's own expert time, and it is
  faster than its own expert on 28 of the 32. Over 40 workloads it takes 0.508× the fastest expert's time.
- XLA runs every convolution of this batch in cuDNN, which is ahead of most CUTLASS units. The gaps are where XLA's own
  choice keeps cuDNN off its best path: the layout (r03-g1) or the arithmetic precision HIGHEST allows (r03-g2).

## 2. The strategies

Speed-up over v3 (= over v1) on the 44 training workloads: geometric mean, with a 95% bootstrap interval using the
gate's resamples and seed. A workload a strategy does not change counts as 1. B's figures come from a triage experiment
(hand-edited modules, sessions other than the pairing's), so they are indicative.

| | Strategy | What it changes in XLA | All 44 | The workloads it changes | XLA ÷ own expert (v3: 0.432) | Gated | Main cost or risk |
|---|---|---|---|---|---|---|---|
| A | **c1: 16-bit 3-D convolutions channels-last** | one layout rule extended from rank 4 to rank 5 (rung 2); +14/−4 lines and 3 tests (round 2's patch, byte-identical) | 1.019 (1.000 to 1.050) | 2: **1.529** (1.509 to 1.549) | 0.421 | **yes: REJECT (M5).** M4 G = 1.704 (1.579 to 1.840) on 12 unseen shapes, 1.37 to 2.13 each; 39 of the 40 timed changed workloads faster (1.25 to 2.63); one cumulative 3-D data gradient 7.2% slower, reproduced | the slowdown comes from one autotuner choice for the re-laid-out convolution; a fresh compile chooses differently. XLA's compile takes 3.3× as long on changed programs |
| A′ | **the same c1, judged again under a changed M5 rule** | as A | as A | as A | as A | not yet: needs your rule decision, then a repeated gate run with a new evaluation set | about 8 to 14 A100 hours, 2 to 3 hours of wall time on the held nodes |
| A1 | **The option `xla_gpu_force_conv_nhwc=true`** | nothing: a per-compile option (tuning: recorded, not patched) | not measured on all 44 | A's 2: 1.511 and 1.515 | | no | turns every convolution of a module channels-last, f32 included, where it loses (f32 3-D: 0.911 to 0.998) |
| B | **3xTF32 for f32 3-D convolutions at precision HIGHEST** | a new pass, the convolution analog of XLA's dot algorithm rewriter (rung 3), on compute capability ≥ 8.0 | 1.046 (1.000 to 1.118) | 3: **1.925** (1.221, 1.789, 3.265) | 0.422 | no: it changes what precision HIGHEST computes, which is your decision | errors up to 23× f32's (still within 1.2% of the oracle's bound); no expert shows a 3-D gap; 3 convolutions to tune instead of 1 |
| B2 | **a fused 3xTF32 convolution kernel**, as example 28 | a new emitter or custom kernel (rung 5) | | the 2-D gap shapes: example 28 is 1.42 to 2.30× faster than XLA | | no | a large new kernel path from one expert unit; not attempted this round |
| A′ + B | both | A's and B's | 1.066 (1.013 to 1.144) | 5 | 0.411 | no | A's and B's; B would be gated on top of A |

**Not pursued, with the reason:**
- **3xTF32 for every HIGHEST f32 convolution:** refuted by experiment X3T. Through XLA's own cuDNN path, three TF32
  convolutions plus the split and sum work are slower than cuDNN's one FMA kernel on every 2-D shape (0.53 to 0.86×),
  with or without channels-last layouts (X3T2). It would slow down the gap family itself.
- **r03-o1** (one grouped shape): XLA's autotune log shows cuDNN offering no direct engine there, and the fastest one is
  already chosen. Nothing in XLA can reach the expert.

### A. Candidate c1: 16-bit 3-D convolutions channels-last

- **Idea.**
  - On compute capability 8.x, XLA's layout heuristic gives channels-last (NHWC) layouts only to 2-D 16-bit
    convolutions. A 3-D one gets NCDHW, so XLA transposes the frontend's channels-last tensors to NCDHW and back, and
    cuDNN converts again inside, around its channels-last tensor-core kernel.
  - c1 extends the rule to rank 5: 16-bit 3-D convolutions get NDHWC on 8.x. f32 convolutions and other GPUs keep their
    layouts.
  - Round 2 found the gap in 3-D gradients (r02-g2), round 3 in the 3-D forward direction (r03-g1). The patch is the same.
- **Modification.**
  - Branch `r03/c1-conv3d-nhwc`, frozen commit `68895ee`: round 2's commit cherry-picked onto v3, byte-identical.
    2 files: `layout_assignment.cc` (+14/−4) and its test (+100: 3 new tests).
  - Layer: a target-gated policy in an existing pass (rung 2). No design review was required.
  - 0 build-fix attempts. It does not change autotuning.
- **Gate result** (`candidates/c1/decision.md`): **REJECT.**
  - **M1 build and tests: pass.** The frozen commit rebuilds to the development plugin; `layout_assignment_test` runs 57
    tests, all passing.
  - **M2 correctness: pass.** 502 workloads (62 training, 84 evaluation, 344 cumulative, 12 models), 0 new failures.
    4 are excluded and reported: 2 known failures of v3, round 2's frontend case r02-g4, and one newly opened depthwise
    shape whose compile does not finish within the run limit (30 minutes) on v1, v3 and c1 alike.
  - **M3 reach: pass.** 4 families (the two 3-D forward families of this round, the two 3-D gradient families of round
    2), 12 evaluation shapes.
  - **M4 gain: pass.** G = 1.704 on the 12 unseen shapes, 1.37 to 2.13 each.
  - **M5 hard limit: FAIL.** `v2c_dgrad3d_f16f32/3x32x28x28x32x256x3x3x3x1x1` (a 3-D data gradient from round 2's c2
    evaluation set, now in the cumulative suite) takes 1.072× v3's time, in both ABBA halves, and again (1.073) in the
    fresh re-measurement. The limit is 1.05. The A/A floor of this node type is 0.64% at most.
  - **M6: nothing to review.** No model changed.
- **Why that one workload is slower.**
  - c1 removes its 177 µs of layout kernels, as everywhere else. But the gate's c1 program runs the gradient in cuDNN
    engine 23 (657.4 µs), where v3 runs engine 43 (449.0 µs).
  - Two fresh compiles with XLA's autotune log (`m5_explain/`): cuDNN offers the same 32 configurations for both
    layouts. Fresh v3 picks engine 43 again; fresh c1 also picks engine 43, which the autotuner measures at 402.8 µs on
    the channels-last layout against 516.1 µs for v3's (with the conversions). It measures engine 23 at 585.4 µs.
  - So the loss is one autotuning sample: c1's re-laid-out convolution is new to the autotuner and must be tuned
    afresh, and its two samples disagree. The fresh program was not timed.
  - Under the gate's rules this is still a REJECT: the gate measures the candidate's programs as compiled, and the flag
    reproduced on that program. Confirming with a second compile is written only for gates that autotune every side
    afresh (MEASUREMENT section 9, rule 5).
- **Everything else.**
  - Kernels: 3 to 11 per call become 2 to 6; buffer memory falls to 0.35 to 1.00 of v3's.
  - The evaluation shapes of round 2's c1 gate measure as they did there (for example 1.252 against 1.250, 1.967 against
    1.968).
  - Compile time: XLA's own compile of a changed program takes 3.3× v3's (median; 0.6 to 3.4 s against 0.2 to 0.6 s).
- **On the expert-kernel workloads:** the two units it changes were already slower than XLA, and it widens that lead.
  K0269 (3-D forward f16 → f32) goes from 0.797 to 0.515 XLA ÷ expert, and K0432 (example 25's 3-D mainloop fusion)
  from 0.812 to 0.538. The pairing's fastest reference on the K0269 shape, torch's cuDNN path at 135.5 µs, is passed:
  c1 takes 122.3 µs (indicative, across sessions).

### A′. The same c1, judged again under a changed M5 rule

- **The rule change (yours to make; MERGE_GATE section 3 leaves rule changes to the user):** an M5 flag on a workload
  whose flagged instruction the candidate tuned afresh is confirmed only if a second, fresh compile of the candidate
  reproduces it. This extends MEASUREMENT section 9 rule 5 from fully fresh gates to the instructions a candidate tunes
  itself under decision reuse.
- **What follows:** a repeated gate run of the unchanged c1 (`candidates/c1/gate_run2/`) with the round's next
  evaluation set (PROTOCOL section 2). Compiles and checks of the unchanged programs come from the caches, so the run
  is cheaper than the first.
- **Outcome:** if the second compile of the flagged workload also loses by more than 5%, c1 stays rejected. If not,
  and everything else holds, c1 is `ELIGIBLE_FOR_HUMAN_REVIEW` and can become v4 with your approval.
- **The risk the rule would accept:** a user's own compile can make the slow choice too. On this shape the autotuner's
  measurements favour engine 43 by a wide margin (402.8 against 585.4 µs), so the bad pick looks rare, but one gate
  saw it once.

### A1. The option `xla_gpu_force_conv_nhwc=true` (tuning: recorded, not patched)

- On the two training workloads it gives the same layouts as c1, with no code change: 1.511× and 1.515×, 7 → 2 and
  7 → 3 kernels, and the oracle passes (`tuning_opportunities.md`, step 150cz).
- But it turns every convolution of a module channels-last, f32 included, where it loses: 0.911, 0.998 and 0.920 on the
  f32 3-D training shapes. It suits a user who knows the module and sets it per module.

### B. 3xTF32 for f32 3-D convolutions at precision HIGHEST

- **Idea.** CUTLASS example 28 computes an f32 convolution on tensor cores by splitting each operand into two TF32 parts
  and issuing three products (big·big, big·small, small·big) with f32 accumulation. XLA refuses tensor cores for a
  convolution whose precision is HIGHEST, and the frontend exports every f32 convolution that way. XLA already offers
  this arithmetic for dots, as an explicit algorithm (`ALG_DOT_TF32_TF32_F32_X3`).
- **The rule B would add:** on compute capability ≥ 8.0, an f32 convolution with 3 spatial dimensions whose operand
  precisions are HIGHEST becomes three TF32 convolutions of split operands with an f32 sum, guarded for non-finite
  partial sums as the dot rewriter is (rung 3).
- **Evidence (experiments X3T and X3T2, training workloads only; `diagnosis.md` section 2.1).** The decomposition
  written into the module and compiled by v3:
  - is correct everywhere: 23 checks, scaled inputs included. Its largest error is 2.8 to 23 times f32's, within 1.2%
    of the oracle's bound;
  - is faster on all three f32 3-D training shapes: 1.221, 1.789 and 3.265 (geomean 1.925). On the largest, v1 runs
    cuDNN's 45-kernel FFT path (2612.7 µs); the decomposition runs in 14 kernels (800.1 µs);
  - would also take XLA below its own expert on K0271's shape (1.140 → 0.637 XLA ÷ expert).
- **Why it is not a default yet.**
  - It changes the arithmetic of precision HIGHEST, which XLA maps to full f32 for every dot and convolution. Closing
    a gap this way is a stop condition of the protocol (a semantics change), so it needs your decision.
  - The corpus shows no 3-D gap: the pairing has XLA at parity on that family (at most 1.14× behind an f32 SIMT unit
    on one shape). The gain comes from cuDNN's slow 3-D FMA engines, found by our own experiment.
  - Not measured: r02's f32 3-D gradients in the cumulative suite (the rule would change them too), compile time with
    three convolutions to tune, and non-finite inputs (the guard is planned, not tested).
- **If you accept it:** candidate c2, cut from v3 (or from v4 after A′), with a design review (a semantics change),
  positive and negative tests, the development check, and a gate on its own evaluation set. About 6 to 8 hours.

### B2. A fused 3xTF32 convolution kernel (rung 5): not attempted

- On the 2-D f32 gap shapes, only the fused form wins: example 28 splits the operands in registers inside one kernel
  and beats even the sum of three TF32 cuDNN kernels (66.0, 114.1 and 216.7 µs against 108.5, 148.2 and 280.0 µs).
- In XLA this is a new convolution emitter or custom kernel, with one expert unit as its evidence, and it would share
  B's semantics question. It fits a later round, if more f32 convolution families show the same gap.

## 3. Against the expert

XLA ÷ expert time, geometric mean. The expert times come from the pairing session, A's speed-ups from the gate and B's
from the experiments, so these figures are indicative.

| | v3 | A (c1) | B (experiment) | A′ + B |
|---|---|---|---|---|
| Own expert, 32 units with a time of their own | 0.432 | 0.421 | 0.422 | 0.411 |
| — 3-D forward f16 → f32 (K0269) | 0.797 | **0.515** | 0.797 | 0.515 |
| — 3-D forward with scale-shift-ReLU (K0432) | 0.812 | **0.538** | 0.812 | 0.538 |
| — f32 3-D forward (K0271, K0274) | 1.140, 0.732 | 1.140, 0.732 | **0.637, 0.599** | 0.637, 0.599 |
| Units where XLA beats its own expert | 28 of 32 | 28 | 29 | 29 |
| Fastest expert, 40 workloads | 0.508 | 0.497 | 0.484 | 0.474 |

- In this batch XLA is already ahead of most CUTLASS convolution units, and A and B widen leads rather than close gaps.
  The one real gap on the expert's side, example 28 on 2-D f32 shapes, would need B2.

## 4. How the strategies relate

- **A and B are separate.** A acts on 16-bit 3-D convolutions (layout), B on f32 3-D convolutions (arithmetic). They
  share no code and no changed workload.
- **A′ is not a new candidate:** it is the same commit, judged in a second gate run under the changed rule, on the
  round's next evaluation set.
- **B would be candidate c2,** cut from v3, or from v4 if A′ is merged first, with the evaluation set after A′'s.
- **Round limits:** 1 of 3 candidates used. c1 made 0 build fixes and used no design revision.
- **Round 2's c1** is the same patch. It was `ELIGIBLE_FOR_HUMAN_REVIEW` there (G = 1.538 on 12 unseen shapes) and was
  not chosen, because c2 was merged as v3. This gate is its second independent evaluation set (G = 1.704); the M5
  failure comes from a workload that round 2's c1 gate never ran.

## 5. What it cost

| | A100 hours | Note |
|---|---|---|
| Preparing batch 3 (smoke checks of the new wrappers and harness) | 7.46 | 4 node steps; the wrappers were built in a CPU job |
| Pairing of batch 3 (experts and XLA v3 on the 44 workloads) | 10.45 | 8 node steps |
| Triage experiments: L3D, X2, X3T, X3T2 | 3.02 | 5 node steps |
| c1: development check | 0.13 | |
| c1: gate (6 shards, shard 5 redone as 2 halves, the M5 re-measurement) | 13.88 | about 2.4 of them were redone work: the harness mistake in section 7 |
| **Node jobs** | | 3619729 and 3619831 (gpu-a100-small, since 2026-11-28; held to 08:23Z and 10:07Z on 11-30), 3622199 (gpu-a100-small, to 12-01 09:44Z), 3618424 and 3618426 (gpu-a100, since 18:05Z and 18:13Z, to 12-01 about 18:10Z); 3618425 ended at 20:00Z on the faulty node |

- **Service units:** node jobs are charged when they end, at most 3 SU per node-hour (the full-node gpu-a100 rate).
  The node jobs so far add up to about 92 node-hours at 21:15Z (they span rounds 2 and 3), so at most about 275 SU. The CPU jobs
  were 3 development-queue jobs, 6.4 minutes together.
- **Allocation balance:** 27,758 SU on 2026-11-29 at about 20:05Z, against 27,826 SU at round 2's report. It is shared
  with the v1 run's jobs, and running jobs are not charged yet.
- **Agent usage for this round** (`tools/usage.py`, between the checkpoints "S10 r02" at 09:06Z and "S8 r03 c1 REJECT"
  at 21:07Z on 2026-11-29): 272.4 million tokens, almost all read from cache, of which 1.32 million were output; 12.0
  active hours, including waits for jobs.

## 6. What is not established

- **Whether c1 with engine 43 is faster than v3 on the failing shape.** The fresh compile was not timed; the
  autotuner's own measurements (402.8 against 516.1 µs) suggest so.
- **How often the autotuner's choice for a re-laid-out convolution flips.** On the failing shape two samples disagree;
  the other 39 timed changed workloads have one sample each.
- **B beyond its three training shapes:** on the f32 3-D gradients of the cumulative suite, on unseen shapes, on
  models, its compile time, and with non-finite inputs.
- **Why XLA's compile of one depthwise evaluation shape does not finish in 30 minutes** (v1, v3 and c1 alike). It is
  validation data, so it was not investigated this round.
- **Other GPUs.** A's rule admits compute capability 8.x, B's would admit ≥ 8.0; both were measured on the A100 only.
- **bf16 3-D convolutions and 3-D convolutions with a 16-bit result:** A's rule covers them; the suite has none.
- **Models.** No model of the suite has a 3-D convolution, so neither strategy changes any of the 12.
- **The A/A floor of the gate nodes themselves.** It was measured on another node of the same type.
- **Times at a free-running clock.** Every time here is at the base clock.

## 7. Recommendation, and the decisions that are the user's

**Recommendation** (the agent's; the choice is the user's):

1. **Change the M5 rule as in A′, and have c1 judged again.**
   - The gate's REJECT is correct under its current rule, but its only failure is one autotuning sample that a fresh
     compile does not repeat. The rule cannot see this under decision reuse.
   - c1 is the round's one gated mechanism with broad evidence: two independent evaluation sets (round 2: 1.25 to
     2.26×; round 3: 1.37 to 2.13×), 39 of the 40 timed changed workloads faster, no correctness failure.
   - The repeated gate run costs about 8 to 14 A100 hours on the held nodes (2 to 3 hours of wall time). If the
     second compile loses too, c1 stays rejected, and that will be the honest answer.
   - If you prefer to keep the rule as it is, c1 stays rejected, the version stays v3, and the round closes without a
     merge.
2. **Do not make B the default now.**
   - It changes what precision HIGHEST computes for one class of convolution.
   - Its gain is real on the three training shapes, but no expert in the corpus shows a 3-D gap; the gain answers
     cuDNN's slow 3-D FMA engines.
   - If you want speed at HIGHEST for f32 3-D convolutions anyway, it is a well-defined candidate (c2), about 6 to 8
     hours, gated like any other.
3. **Leave B2 for a later round.**

**The decisions that are yours:**
1. **c1 (A or A′):** accept the REJECT, or change the M5 rule for instructions a candidate tunes afresh and have c1
   judged again in a repeated gate run.
2. **B:** whether XLA may compute f32 3-D convolutions at precision HIGHEST as 3xTF32. If yes, c2 is built and gated;
   if no, r03-g2 stays a recorded gap.
3. **If both:** A′ first. B is then cut from v4.

**Findings that concern the protocol and the harness:**
- **A harness mistake of mine, found and redone (ledger harness_mistake, 20:06Z).**
  - To speed up a gate shard, I ran a cache-warming step on an idle node. That node, c302-004, has a broken module
    system: the step's `module load cuda/12.8` failed silently, and XLA compiled with another ptxas (12.9 instead of
    12.8).
  - The shard read those programs, and 22 unrelated workloads looked "changed" (only the PTX version line differed).
  - I caught it from the per-shard counts before anything was evaluated. I stopped the shard, released the node, and
    moved the 88 compile and 104 gate records aside without deleting anything. Then I ran the shard again on good nodes,
    behind a check that refuses a node without CUDA 12.8's ptxas.
  - The start check of every new node job now does the same, and c302-004 is excluded.
- **A rule gap: M5's re-measurement times the same program again.** When the candidate's own autotuning made the
  difference, a re-measurement cannot tell. A′ is the narrow fix; it is your decision.
- **The compile cache does not key on the CUDA toolchain.** A program compiled with another ptxas is taken for the same
  program. The ptxas check at node start closes the hole for this run.
- **A data-tier slip (ledger data_tier_note, 19:48Z).** While diagnosing the gate, I read the names of four
  evaluation shapes outside c1's families, with no results. No candidate is built from them, and any later candidate
  gets the next evaluation set.
- **A newly opened evaluation shape does not compile within 30 minutes** (depthwise 2-D f16, on v1, v3 and c1). It joins
  the cumulative suite when the round closes; every later gate will spend up to 30 minutes on its candidate side.
