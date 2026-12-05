# Round r04 (run v2): the strategies, side by side

**Status: 2026-11-30, about 11:25Z. Candidate c1's gate is complete: `REJECT`, for two reasons of substance (a
reproduced 1.21× slowdown on the smallest int8 GEMM, and an XLA bug that c1 exposes), plus two M2 failures that come
from a faulty node.** Nothing is merged, and the version is still v3. The decisions that are the user's are in section
7.

**Setup.**
- **Compiler and GPU:** the current version v_r is v3 (`4b036b3`: v1 = `openxla/xla@97b8433b` plus round 1's fused
  attention forward and round 2's fused attention backward). The GPU is an NVIDIA A100-PCIE-40GB on Lonestar6 (gate:
  gpu-a100 nodes c303-003 and c306-002, gpu-a100-small node v330-010).
- **Times:** GPU kernel times with cold caches, at the A100's base clock (`ncu --clock-control base`), as medians. Every
  ratio comes from one ABBA run in which v1, v3 and the candidate (or an experiment's side) are timed together.
- **The speed-up is measured on the batch's expert-kernel workloads,** as the user asked on 2026-11-26.
  - Batch 4 is dense GEMMs: CUTLASS units and examples for int8 (with s32, f16 and requantized s8 results), f16, bf16,
    f32, f64, grouped GEMMs and three epilogue or mainloop fusions, in 15 families.
  - It has 46 unit entries, one training workload each (kind normal), and 60 training workloads with the scaled kinds.
  - The gate's M4 is computed on the round's sealed evaluation set: 90 shapes, 6 per family (seed 20265226).
- **In the gate, v1 and v3 compile all 46 training workloads to the same programs** (the gate's program hashes), so
  every speed-up over v3 below is also over v1. (11 of them, in several dtypes, compiled to another program than in
  the pairing session: XLA's autotuner does not always choose the same way between compiles (MEASUREMENT section 9);
  for f32 GEMMs that is gap r04-g2.)
- **Shape notation:** GEMMs are [M, N, K, ta, tb, tc (, requantization shift)], with ta = 1 for A stored M x K, tb = 1
  for B stored K x N and tc = 1 for the result stored M x N; grouped GEMMs are [G, M_max, N, K, ta, tb, tc].

Records:
- the round: `diagnosis.md`, `gaps.json`, `tuning_opportunities.md`, `strategy_numbers.json`
  (`tacc/r04_strategy_numbers.py`), the experiments under `inspect/experiments/` (X1, X1P, X2, X2A, X2B, X3);
- the candidate: `candidates/c1/decision.md`, with `gate_after_remeasure.json`, `expert_report.json`, `m5_explain/`,
  `m2_diag/` and `proposal_final.json`.

## 1. What the round found

XLA v3 time ÷ the unit's own expert kernel time, geometric mean per family (pairing session, where XLA and the experts
were timed together). Above 1, XLA is slower. Units without a time of their own failed to build or to pass the oracle
on their shapes.

| Family | Units (with own time) | XLA v3 ÷ own expert | XLA v3 ÷ fastest expert | Gap |
|---|---|---|---|---|
| int8, s8 result (requantized) | 3 (3) | **32.9** (11.1 to 84.9) | 36.4 | **r04-g1**: the frontend widens int8 operands to s32, and XLA's dot strength reduction turns the s32 dot into broadcast, multiply and reduce on CUDA cores; CUTLASS runs int8 tensor-core MMA |
| int8, f16 result | 1 (1) | **101.6** | 101.6 | r04-g1 |
| int8, s32 result | 1 (1) | **83.2** | 83.2 | r04-g1 |
| f32 | 11 (5) | 0.818 (0.331 to 2.938) | 1.352 | **r04-g2**: on 5 of 11 shapes the autotuner keeps a Triton CUDA-core kernel that is 1.20–1.44× slower than cuBLAS's; **r04-g3**: CUTLASS's 3xTF32 kernel (example 27) passes the f32 rule and is 1.42–3.29× faster on 6 shapes |
| grouped f32 | 2 (2) | 1.507 (1.382 to 1.644) | 1.512 | **r04-g4**: XLA runs one GEMM kernel per group; CUTLASS's grouped kernel runs all groups in one launch; also r04-g3 |
| grouped f64 | 1 (1) | 2.116 | 2.116 | r04-g4 |
| grouped f16 | 2 (2) | 1.500 (0.947 to 2.377) | 1.500 | r04-g4 on the 15-group shape (example 24: 302 against XLA's 718 µs); parity with large groups |
| bias + GELU f16 | 1 (1) | 1.157 | 1.157 | observation: the unit fuses the epilogue; one workload, below the clustering bar |
| K-reduction bf16 | 1 (1) | 1.178 | 1.178 | observation (example 23); one workload |
| f16 | 11 (4) | 0.661 (0.551 to 0.904) | 0.597 | none: XLA (Triton or cuBLAS) at parity or ahead |
| f16 → f32 | 5 (5) | 0.843 (0.653 to 1.013) | 0.932 | none |
| bf16, bf16 → f32 | 3 (3) | 0.706 and 0.795 | 0.790 and 0.795 | none |
| f64 | 3 (3) | 0.168 (0.019 to 0.639) | 0.168 | none: XLA (cuBLAS) far ahead |
| bias + residual f16 (example 47) | 1 (0) | | | no expert unit passed; XLA is the fastest of the references |

- **Overall:** over its 32 units with a time of their own, XLA v3 takes 1.475× the unit's own expert time, and it is
  faster than its own expert on 19 of the 32. Without the 5 int8 units it takes 0.769×. Over 41 workloads it takes
  1.414× the fastest expert's time.
- The int8 gap dominates the round: 11 to 102 times. Elsewhere XLA is mostly at parity or ahead (cuBLAS, or its own
  Triton GEMMs), with three smaller gaps on f32 and grouped GEMMs.

## 2. The strategies

Speed-up over v3 (= over v1) on the 46 training workloads: geometric mean, with a 95% bootstrap interval using the
gate's resamples and seed. A workload a strategy does not change counts as 1. B's figures come from a triage experiment
(hand-edited modules, a session other than the pairing's), so they are indicative.

| | Strategy | What it changes in XLA | All 46 | The workloads it changes | XLA ÷ own expert (v3: 1.475) | Gated | Main cost or risk |
|---|---|---|---|---|---|---|---|
| A | **c1: int8 GEMMs on tensor cores** (fold the widening converts into the dot) | a GPU policy for XLA's existing ConvertOperandFolding pass, run on compute capability ≥ 8.0 (rung 3); 6 files, +400 lines, 12 unit tests | 1.541 (1.100 to 2.265) | 5: **53.5** (29.7 to 82.4) | 0.792 | **yes: REJECT** (M5 reproduced; design re-score G6 FAIL; M2). M4 G = **14.6** (7.3 to 27.6) on 18 unseen shapes: 17 faster (1.47 to 88.2×), one 1.21× slower | exposes an XLA bug: Triton int8 GEMMs with a 16-wide K tile return twice the right result, kept out only by the autotuner's default numerics check. XLA's own compile takes 4.1× as long on changed programs |
| A′ | **c2: c1 with both defects fixed** | as A, plus a guard against K tiles below 32 for 8-bit integer Triton GEMMs (rung 2), plus a fix for small int8 GEMMs that a measurement must choose first | expected as A | expected as A's 5 | expected 0.792 | not built: your decision | a design step first; about 6 to 10 A100 hours with its gate on a new evaluation set |
| B | **3xTF32 for f32 dots at precision HIGHEST** | a policy (rung 2): on compute capability ≥ 8.0, an f32 dot at HIGHEST with no algorithm uses XLA's existing `ALG_DOT_TF32_TF32_F32_X3` | 1.146 | 13: **1.621** (1.36 to 2.17) | 1.328 | no: it changes what precision HIGHEST computes, which is your decision | errors 0.16–0.26% of the oracle's bound (v1's HIGHEST: 0.16–1.15%); every f32 GEMM of the model suite would change too |
| C | **f32: the autotuner's Triton choice** (r04-g2) | nothing yet: the cause is not established. The option `xla_gpu_enable_triton_gemm=false` is recorded as tuning | | 5 f32 shapes: 1.20 to 1.44× with the option | | no | the option loses where Triton is the better choice (0.955 and 0.679) |
| D | **grouped GEMMs of small groups** (r04-g4) | a new fusion kind or emitter (rung 4–5); not attempted | | CUTLASS's grouped kernel is 1.38–2.38× faster on 4 shapes | | no | a large new code path |
| A′ + B | both | A′'s and B's | 1.767 | 18 | 0.713 | no | A′'s and B's; B would be gated on top of A′ |

**Not pursued, with the reason:**
- **An option for the int8 gap:** none exists. The option that turned dot strength reduction off was removed from XLA
  (`xla.proto` reserves it), and without strength reduction the s32 dot would go to the loop emitter. No option folds
  converts into dots.
- **The two observations** (bias + GELU, K-reduction): one workload each, below the clustering bar (diagnosis section 5).

### A. Candidate c1: int8 GEMMs on tensor cores

- **Idea.**
  - The frontend has no int8 matmul, so every int8 GEMM reaches XLA as an s32 dot of two widened s8 operands. XLA's dot
    strength reduction turns that dot into broadcast, multiply and reduce on CUDA cores: 11 to 102 times slower than
    CUTLASS's int8 tensor-core kernels.
  - XLA already has the pass that undoes the widening (ConvertOperandFolding), but neither the GPU nor the CPU pipeline
    runs it. c1 runs it in the GPU pipeline on compute capability ≥ 8.0 with a narrow policy: s8 × s8 → s32 dots only,
    no dot algorithm, static shapes, and K ≤ 2^17 − 1. The bound on K comes from the saturating Triton int8 MMA: up to
    that K no partial sum can saturate.
  - The folded dot is XLA's ordinary int8 GEMM (what JAX emits for an int8 matmul with an int32 result), and it goes to
    Triton or cuBLAS.
- **Modification.**
  - Branch `r04/c1-int8-dot-convert-folding`, frozen commit `1e68605` on v3. 6 files, +400 lines: a 20-line `CanFold`
    policy, one `AddPass`, BUILD entries and 12 unit tests (4 folded cases, 8 kept).
  - Layer: an existing pass with a GPU policy (rung 3). Design review `READY_FOR_IMPLEMENTATION` (S = 3.0).
  - 0 build-fix attempts, no design revision. It does not change autotuning.
- **Gate result** (`candidates/c1/decision.md`): **REJECT.**
  - **M1 build and tests: pass.** The frozen commit rebuilds to the development plugin; 3 test targets pass (12, 11 and
    52 tests).
  - **M2 correctness: fail, by the gate's rule** (see below). 652 workloads (60 training, 90 evaluation, 490 cumulative,
    12 models). All 23 changed programs pass the exact integer oracle.
  - **M3 reach: pass.** The 3 int8 families, 18 evaluation shapes. Nothing else changed: 629 workloads, the 12 models
    included, compile to v3's programs.
  - **M4 gain: pass.** G = 14.596 on the 18 unseen shapes (95% CI 7.345 to 27.634). 17 are faster, by 1.47 to 88.2
    times.
  - **M5 hard limit: fail.** The smallest int8 GEMM of the set, s8 → s32 32×192×864 (5.3 million multiply-adds), takes
    1.213 and 1.212× v3's time in the two halves, and 1.217 and 1.203 in the fresh re-measurement. v3 runs it as one
    reduction (12.0 µs). c1's folded dot is split over K into a Triton GEMM plus a reduction kernel (14.4 µs). The
    split is made before the autotuner sees the dot; which pass makes it was not established. The next-smallest
    shapes gain (32×576×704: 1.86; 64×480×320: 1.47).
  - **M6: nothing to review.** No model changed.
  - **Design re-score: G6 fails, so `REJECT_DESIGN`** (S = 2.85).
    - A fresh compile of a folded dot with XLA's autotune log showed 19 configurations profiled. All 8 Triton
      configurations with a 16-wide K tile (`block_k = 16`) returned exactly twice the right value, on every output
      element; the autotuner's numerics check rejected them.
    - The A100's int8 MMA consumes K in steps of 32, and XLA's Triton GEMM offers 16-wide K tiles for s8 operands with
      no guard.
    - That check runs only at `xla_gpu_autotune_level` ≥ 4, which is the default. At levels 1 to 3, nothing stops such
      a configuration from being chosen.
    - The bug is v3's: any program that writes an s8 dot directly reaches it. c1 makes every widened int8 GEMM reach
      it, and a latent bug a patch exposes must be fixed in the same candidate (MERGE_GATE section 8).
- **The M2 failures come from a faulty node, not from c1.**
  - Two candidate checks reached the 30-minute run limit on node c303-003, on programs identical to v3's. Neither
    program has a dot that c1 folds: one is an f16 depthwise convolution from round 3, the other a model.
  - Diagnostic re-runs (not gate steps): both pass in 5 to 11 s with c1 on c306-002 and v330-010, with v3's errors to
    the last digit. On c303-003, the depthwise check hung with v3's plugin as well as with c1's.
  - The gate counts these as M2 failures. Whether such a hit should first be confirmed on another node is a rule
    question (section 7). It does not change this decision.
  - c303-003's node job ends after its current step, and the node is excluded from new node jobs, as c302-004 and
    c301-003 are.
- **Everything else.**
  - Kernels: 1 or 2 per call in v3, 1 to 4 in c1, where the GEMM is split over K. Buffer memory is 0.23 to 2.52 times
    v3's: the requantizing family loses its separate convert, and split GEMMs add partial buffers.
  - Compile time: XLA's own compile of a changed program takes 4.1× v3's (median; 0.5 to 2.5 s against 0.1 to 0.9 s).
    Each folded dot is a new instruction to the autotuner, which profiles about 19 configurations for it.
- **On the expert-kernel workloads:** on its 5 training workloads, c1 is 18.1 to 87.5 times faster than v3 (geomean
  53.5). XLA ÷ own expert goes from 32.9, 101.6 and 83.2 to 0.795, 1.267 and 1.081 for the s8, s8 → f16 and s8 → s32
  families. XLA now beats the 3 requantizing units (K0812, K0816, K0837) and is within 1.27× of the other two.

### A′. c2: c1 with both defects fixed (not built: your decision)

- **What it would add to c1.**
  1. **A guard against 16-wide K tiles for 8-bit integer GEMMs.** It goes in the Triton GEMM configuration space and in
     the emitter's check of a forced configuration (`xla_gpu_override_triton_config` adds configurations directly), so
     that no autotune level and no override can reach one.
     - Test: a forced `block_k = 16` configuration on an s8 dot is refused or widened, and the result is exact.
     - This also fixes the bug for programs that write s8 dots directly, which v3 has today.
  2. **A fix for small int8 GEMMs.** First, establish which pass splits the small dot over K, and time the unsplit int8
     GEMM on the failing shape. Then either keep small products unsplit or leave dots below a size bound unfolded,
     whichever the measurement supports, stated as a shape class, never as a list of shapes.
- **The data it may use.**
  - c1's opened evaluation set is now validation data (PROTOCOL section 2). c2 would be designed with it in view.
  - Its gate would re-check those shapes for M2 and M5 through the cumulative suite, and would take M4 from a new
    evaluation set.
- **Cost:** a design review, a development build and check, and a gate on a new evaluation set: about 6 to 10 A100
  hours, and 3 to 4 hours of wall time on the held nodes. If the first step finds no general fix for small GEMMs, I
  would stop and report before building.
- **Risk:** the small-GEMM rule would rest on one validation shape and its neighbours. The new set may hold another
  small shape where the GEMM path loses.

### B. 3xTF32 for f32 dots at precision HIGHEST (not built: your decision)

- **Idea.** The f32 families run at precision HIGHEST (the frontend's matmul precision "highest"), which XLA computes
  in full f32 on CUDA cores (cuBLAS's SGEMM or a Triton FMA kernel). CUTLASS example 27 splits each f32 operand into
  two TF32 parts and computes three TF32 products on tensor cores with f32 accumulation (3xTF32). It passes the f32
  rule and is the fastest side on 6 of the 11 f32 training shapes, 1.42–3.29× faster than XLA. XLA already has this
  arithmetic as the dot algorithm `ALG_DOT_TF32_TF32_F32_X3`, used only when a program asks for it.
- **The rule it would be.** On compute capability ≥ 8.0, an f32 dot at precision HIGHEST (algorithm unset) uses
  `TF32_TF32_F32_X3`: rung 2, a small policy.
- **Numbers (experiment X3, indicative: hand-edited modules, a session other than the pairing's).** Every f32 dot of
  the 16 f32 and grouped f32 training workloads asked for the algorithm. All pass the f32 rule, with errors of
  0.16–0.26% of the bound (v1's HIGHEST programs: 0.16–1.15%). Against v1 on the 13 timed workloads: 1.36× to 2.17×,
  geomean 1.62×, every one faster. On the f32 family, XLA ÷ own expert would go from 0.818 to 0.498; XLA's TF32x3 is
  still about 1.5× slower than example 27 on the large shapes (K0810: 2.938 → 1.506).
- **Why it is your decision.** It changes what precision HIGHEST computes. XLA's contract for HIGHEST is full f32;
  3xTF32 rounds both splits to 10 mantissa bits and drops the low-by-low product. On these inputs its errors are
  smaller than v1's, but a program that relies on HIGHEST being IEEE f32 arithmetic would see a different result. It
  would also change every f32 GEMM of the model suite (the frontend's precision is "highest" everywhere), which the
  gate would then measure. This is round 3's strategy B (3xTF32 for convolutions) for GEMMs, where XLA's algorithm
  already exists.

### C. The f32 autotuner choice (r04-g2): recorded, not built

- **What was found.** On 5 of the 11 f32 shapes XLA keeps a Triton FMA kernel that is 1.20–1.44× slower than cuBLAS's
  SGEMM. Across 22 fresh compiles of two of these modules, the autotuner kept Triton in 16. Its logs show why: it
  profiles its best Triton configuration at 1.39–1.62 ms, below cuBLAS's 1.72–1.79 ms, but the Triton kernel XLA then
  emits with that very configuration runs at 2.55 ms, while cuBLAS's profile matches its real time within 0.5%.
- **Why no candidate.** The cause of the optimistic profile is not established (the isolated candidate and the
  emitted kernel were not compared yet). The one existing option that avoids it, `xla_gpu_enable_triton_gemm=false`,
  gains 1.20–1.44× on those shapes but loses where Triton is the better choice (a grouped f32 workload 0.955×, a tiny
  f64 GEMM 0.679×), so it is a tuning opportunity for f32-heavy programs, not a default.
- **Next step, if you want it pursued:** dump the isolated candidate (`xla_dump_isolated_hlos_pre_and_post_config_
  assignment`) and compare its kernel with the emitted one; the fix would then be in the autotuner (profile the kernel
  the pipeline emits) or in the emitter, with M5 checks on the f32 GEMMs of the model suite.

### D. Grouped GEMMs of small groups (r04-g4): recorded, not built

- **What was found.** XLA runs a grouped GEMM as one kernel per group. When the groups are small, each kernel fills
  only part of the GPU, and CUTLASS's grouped kernel (one launch over every group's tiles) is 1.38–2.38× faster: f16
  with 15 groups (example 24, 302 against XLA's 718 µs), f32 (K0442, K0448) and f64 (K0773). With large groups XLA is
  at parity.
- **Why not this round.** It needs a new fusion kind or emitter (rung 4–5: independent dots that share N and K fused
  into one grouped Triton GEMM). No existing option reduces the kernel count.

## 3. Against the expert

XLA ÷ expert time, geometric mean. The expert times come from the pairing session, A's speed-ups from the gate and B's
from the experiment, so these figures are indicative. A′ is assumed equal to A on the training shapes: they are large,
and their c1 programs pass the exact oracle, so none uses a 16-wide K tile.

| | v3 | A (c1) | B (experiment) | A′ + B |
|---|---|---|---|---|
| Own expert, 32 units with a time of their own | 1.475 | 0.792 | 1.328 | 0.713 |
| — int8, s8 result (K0812, K0816, K0837) | 32.9 | **0.795** | 32.9 | 0.795 |
| — int8, f16 result (K0468) | 101.6 | **1.267** | 101.6 | 1.267 |
| — int8, s32 result (K0828) | 83.2 | **1.081** | 83.2 | 1.081 |
| — f32 (K0440, K0447, K0449, K0451, K0810) | 0.818 | 0.818 | **0.498** | 0.498 |
| — grouped f32 (K0442, K0448) | 1.507 | 1.507 | **0.980** | 0.980 |
| Units where XLA beats its own expert | 19 of 32 | 22 | 20 | 23 |
| Fastest expert, 41 workloads | 1.414 | 0.870 | 1.244 | 0.765 |

- The int8 units are the round's real gap, and c1's mechanism closes most of it: XLA goes from 11 to 102 times behind
  CUTLASS to within 1.27 times, and ahead on the requantizing units.
- What remains behind the experts after A′ and B: example 27's fused 3xTF32 on large f32 shapes (1.5×), the grouped
  kernels with small groups (D), and the two single-workload observations.

## 4. How the strategies relate

- **A′ and B are separate.** A′ acts on int8 GEMMs, B on f32 GEMMs; they share no code and no changed workload.
- **B and C touch the same GEMMs.** Under B the f32 dots ask for the TF32x3 algorithm, which changes what the autotuner
  compares, so C's finding would need checking again after B.
- **A′ would be candidate c2,** cut from v3, with the round's next evaluation set. **B would be c3,** cut from v3, or
  from v4 if c2 is merged first.
- **Round limits:** 1 of 3 candidates used. c1 made 0 build fixes and used no design revision.

## 5. What it cost

| | A100 hours | Note |
|---|---|---|
| Preparing batch 4 (smoke checks of the new wrappers and harness) | 2.23 | 7 node steps; the wrappers were built in 4 CPU jobs |
| Pairing of batch 4 (experts and XLA v3 on the 46 workloads) | 6.12 | 11 node steps (5.94), plus the grouped-wrapper repair after my alignment bug (0.18) |
| Triage experiments: X1, X2 (with X2A), X3, X2B | 2.03 | 4 node steps |
| c1: development check | 0.83 | |
| c1: gate (6 shards) | 7.18 | including the two 30-minute hangs on c303-003 (1.00) |
| c1: the M5 re-measurement, the autotune log and the hang diagnostic | about 0.8 | 3 node steps; on c303-003 its last two diagnostic checks were still running at 11:25Z |
| **Node jobs** | | 3618424 and 3618426 (gpu-a100, since 11-29 18:05Z and 18:13Z; 3618424 released after its current step, c303-003 being faulty; 3618426 held to 12-01 about 18:10Z), 3622199 (gpu-a100-small, to 12-01 09:44Z); 3619729 and 3619831 (gpu-a100-small) reached their limits at 06:44Z and 07:41Z; 3624115 and 3624116 (gpu-a100-small, their replacements) are pending |

- **Service units:** node jobs are charged when they end, at most 3 SU per node-hour (the full-node gpu-a100 rate).
  Since round 3's report (11-29 21:15Z), the held nodes have run about 62 node-hours, so at most about 186 SU. The CPU
  jobs were 6 development-queue jobs, 10.5 minutes together.
- **Allocation balance:** 27,447 SU on 2026-11-30 at about 11:14Z, against 27,758 SU at round 3's report. It is shared
  with the v1 run's jobs, and running jobs are not charged yet.
- **Agent usage for this round** (`tools/usage.py`, between the checkpoints "S10 r03" at 02:36Z and "S8 r04 c1 REJECT"
  at 11:20Z on 2026-11-30, v2 accounting window): 200.5 million tokens, almost all read from cache, of which 0.93
  million were output; 8.7 active hours, including waits for jobs.

## 6. What is not established

- **Whether a fixed c2 beats v3 on small int8 GEMMs.** Which pass splits the small dot over K, and the time of the
  unsplit int8 GEMM there, were not measured.
- **Where XLA's Triton int8 GEMM doubles the result** with a 16-wide K tile, and whether, at autotune levels 1 to 3,
  such a configuration would be the fastest and so chosen. The gate's compiles did not log the autotuner.
- **Why c303-003 stalls on two programs.** Its kernel log shows nothing during the hangs; the processes had allocated
  their device memory; v3's own check hung there too.
- **B beyond its 13 training workloads:** on unseen shapes, on the model suite's f32 GEMMs, its compile time, and with
  non-finite inputs.
- **C's cause:** the isolated Triton candidate and the emitted kernel were not compared.
- **Other GPUs.** c1's rule admits compute capability ≥ 8.0, B's would too; both were measured on the A100 only.
- **Models.** No model of the suite has an int8 dot, so c1 and c2 change none of the 12.
- **The A/A floor of the gate nodes themselves.** It was measured on another node of the same type.
- **Times at a free-running clock.** Every time here is at the base clock.

## 7. Recommendation, and the decisions that are the user's

**Recommendation** (the agent's; the choice is the user's):

1. **Accept c1's REJECT.** It is correct under the rules, for two reasons of substance: a reproduced 1.21× slowdown
   on the smallest int8 GEMM, and an XLA bug that c1 makes reachable.
2. **Build A′ (c2).**
   - The int8 gap is the largest of the round, and c1's mechanism held on 17 of the 18 unseen shapes (1.47 to 88.2
     times faster), with no correctness failure in any changed program.
   - Both defects are concrete. The guard also fixes an XLA bug that v3 has today for programs that write int8 dots
     directly.
   - If the first step finds no general fix for small int8 GEMMs, I stop and report before building.
3. **Do not make B the default now.** It changes what precision HIGHEST computes for every f32 GEMM. If you want speed
   at HIGHEST anyway, it is a well-defined candidate (c3), gated like any other.
4. **Leave C and D recorded** for a later round.

**The decisions that are yours:**
1. **c1 and c2:** accept the REJECT, and whether to build c2 (A′).
2. **B:** whether XLA may compute f32 dots at precision HIGHEST as 3xTF32. If yes, c3 is built and gated; if no,
   r04-g3 stays a recorded gap.
3. **The M2 rule:** today a candidate-side run-limit hit counts as a failure even on a program identical to v_r's.
   Should such a hit first be confirmed on another node? This does not change c1's outcome.
4. **The XLA bug:** whether to report the int8 `block_k = 16` result doubling to XLA's maintainers. Publishing is
   yours to decide; nothing has been sent.

**Findings that concern the protocol and the harness:**
- **A faulty node (ledger node_job_stop, 11:15Z).**
  - c303-003 hangs on two programs whatever compiler built them, with nothing in its kernel log. In the gate this
    produced the two M2 failures and an hour of stalls.
  - Its job ends after its current step. The node joins c302-004 and c301-003 on the exclude list.
- **The M2 rule cannot tell a node fault from a candidate fault** when the program is unchanged. The narrow fix is
  decision 3 above.
- **A usage-accounting slip of mine, redone (ledger harness_mistake, 11:20Z).** I first ran the S8 checkpoint without
  `--since`, so it measured from the v1 run's start. I ran it again with the v2 window, as every earlier checkpoint
  is. The first line stays in `versions/usage/usage_ledger.jsonl` and is to be ignored (11:18:49Z).
- **A data-tier note (ledger data_tier_note).** While diagnosing M2, I printed shard 4's timeline: family names,
  candidate compile and check times, and exit codes. It covered 89 workloads, including r04 workloads outside c1's
  families, possibly evaluation shapes, with no shapes, no kernel times and no outputs. No candidate is built from
  them, and any later candidate gets the next evaluation set.
