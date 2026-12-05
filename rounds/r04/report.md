# Round r04 report (run v2)

- **Round:** r04 of run v2. Corpus batch v2-B4, dense GEMMs: 50 expert units (CUTLASS units and examples), 46 of which
  have a training workload of this round, in 15 families. The 4 int4 units (K0811, K0817, K0821, K0822) have none:
  torch has no 4-bit integer type, so the frozen frontend cannot state s4 operands (ledger next_round_prep_progress, as
  for round 3's 6 integer convolution units). The manifest holds 60 training workloads: the 46 unit workloads plus 14
  scaled kinds.
- **v_r:** v3 = `4b036b3e1e1fd6e43c93796aa1799b36d17ee280` (v1 = openxla/xla@97b8433b plus round 1's fused attention
  forward and round 2's fused attention backward).
- **Outcome:** candidate c2, int8 GEMMs on tensor cores with a size bound and a K-tile guard, is merged as **v4**.
  - The user approved it at M7 on 2026-11-30 (23:32Z).
  - v4 is commit `e605e44` on `evolve/main`, tag `v4` (local refs). It squashes c1's commit `1e68605` and c2's
    `27fe56f` into one commit on v3, with c2's frozen tree.
  - Candidate c1, the same fold without the bound and the guard, was `REJECT`. The user accepted the REJECT on
    2026-11-30 (16:16Z) and left the choice to build c2 to the agent. c1's branch `r04/c1-int8-dot-convert-folding`
    (frozen commit `1e68605`) is kept as evidence.
  - Strategy B (3xTF32 for f32 dots at precision HIGHEST) was not taken: the user chose to close the round without it
    (2026-12-01, 03:29Z). Its gap, r04-g3, stays recorded. Strategies C (r04-g2) and D (r04-g4) were recorded, not
    built.
- **Dates:** the round's first job (the batch-4 expert wrappers) ran 2026-11-30T03:09Z, its first node step started at
  03:14Z, and the intake was frozen at 04:20Z. The gate decisions were written at 11:22Z (c1) and 23:25Z (c2). The S9
  rerun ran from 2026-12-01T01:06Z to 08:08Z, and the round closed (S10) after it, at the usage checkpoint
  "S10 r04".
- **Details:**
  - `strategies.md` (after c1's gate) and `strategies_c2.md` (after c2's gate): the strategies and their numbers, as
    presented to the user;
  - `candidates/c1/decision.md` and `candidates/c2/decision.md`: the gate records;
  - `diagnosis.md`, `triage_addendum_c2.md`, `gaps.json`, `tuning_opportunities.md`: the triage, with the experiments
    under `inspect/experiments/`;
  - `versions/v4/s9_summary.json`: the S9 rerun.

## 1. Pairing outcome per family

From `pairing/pairing_table.json`, cold caches, geometric mean over the family's shapes. "XLA ÷ fastest" is XLA v3's
time divided by the fastest other side in the same session, and "XLA ÷ expert" divides by the fastest expert. Above 1,
XLA is slower. The status and outcome labels are those `tools/pair.py` wrote. "ex N" is CUTLASS example N.

| Family | Status, outcome | Experts passing G1 and G2 (shapes) | XLA ÷ fastest | XLA ÷ expert |
|---|---|---|---|---|
| v2e_gemm_s8 | paired: gap, readable | K0812 3, K0816 3, K0837 3 | 36.40 | 36.40 |
| v2e_gemm_f32 | paired: gap, readable | K0440 6, K0449 6, ex 27 (3xTF32) 6, K0451 2, K0447 1 (K0436, K0536, K0541, K0542, K0544, ex 14 (TF32) 0) | 1.59 | 1.35 |
| v2e_gemm_f16 | paired: parity | K0113 5, K0125 5, K0138 5, K0133 4 (K0116, K0119, K0129, K0132, K0139, the CuTe SGEMM, ex 47 stream-K 0) | 1.00 | 0.60 |
| v2e_gemm_f16f32 | paired: parity | K0111 4, K0114 4, K0118 4, K0128 4, K0124 1 | 0.98 | 0.93 |
| v2e_gemm_s8f16 | incomplete | K0468 1 | 101.57 | 101.57 |
| v2e_gemm_s8s32 | incomplete | K0828 1 | 83.22 | 83.22 |
| v2e_grouped_f64 | incomplete | K0773 1 | 2.12 | 2.12 |
| v2e_grouped_f16 | incomplete | K0115 1, ex 24 (grouped) 1 | 1.62 | 1.50 |
| v2e_grouped_f32 | incomplete | K0442 2, K0448 2 | 1.51 | 1.51 |
| v2e_gemm_kreduce_bf16 | incomplete | ex 23 (split K reduction) 1 | 1.18 | 1.18 |
| v2e_gemm_bias_gelu_f16 | incomplete | K0112 1 | 1.16 | 1.16 |
| v2e_gemm_bf16 | incomplete | K0130 2, K0135 2 | 0.97 | 0.79 |
| v2e_gemm_f64 | incomplete | K0779 2, ex 18 2, ex 19 1 | 0.88 | 0.17 |
| v2e_gemm_bf16f32 | incomplete | K0120 1 | 0.79 | 0.79 |
| v2e_gemm_bias_res2_f16 | incomplete | ex 47 (two residuals) 0 | 0.78 | none |

- **What "incomplete" means:** fewer than 3 timed shapes, or no expert passed G1 and G2 on 3 shapes. Each unit brings
  one training shape, so a family with fewer than 3 units is incomplete by construction.
- **Expert-kernel workloads (the user's measure for run v2):** XLA v3 takes 1.475× its unit's own expert, over the 32
  units with a time of their own, and is faster than its own expert on 19 of the 32. Without the 5 int8 units it takes
  0.769×. Over 41 workloads it takes 1.414× the fastest expert's time. The int8 gap dominates the round: XLA is 11 to
  102 times slower than CUTLASS there. Elsewhere XLA is mostly at parity or ahead (cuBLAS, or its own Triton GEMMs).
- **v1 and v3 compile all 46 training workloads to the same programs** in the gates (program hashes): rounds 1 and 2
  changed attention only. 11 of them compiled to another program than in the pairing session, in several types,
  because XLA's autotuner does not always choose the same way between compiles (MEASUREMENT section 9); for f32 GEMMs
  that is gap r04-g2.
- **Pairing cost:** 6.12 A100 hours: 11 node steps (5.94), plus 0.18 hours to re-pair one grouped workload after a
  wrapper alignment bug of the agent's (ledger harness_mistake, 06:26Z). Before the intake, 7 node steps (2.23 A100 hours) of
  smoke checks of the new wrappers and harness found two wrapper mistakes (K0112's layouts, K0837's operand reorder) and
  one contract defect (the f32 tolerance rule, fixed to the project's existing f32 GEMM rule before any round data
  existed; ledger contract_fix, 04:06Z).

## 2. Gaps found

| Gap | Families | Evidence class | Layer and rung | Taken up |
|---|---|---|---|---|
| **r04-g1**: the frontend widens int8 operands to s32, and XLA's DotStrengthReduction turns the s32 dot into broadcast, multiply and reduce on CUDA cores; CUTLASS runs int8 tensor-core MMA. XLA's ConvertOperandFolding, which would make the dot s8 × s8 → s32, is not in the GPU pipeline | s8, s8 → f16, s8 → s32 | lowering/target, readable | an existing pass with a GPU policy (rung 3) | c1: `REJECT`, accepted; **c2: merged as v4** |
| **r04-g2**: on 5 of the 11 f32 shapes the autotuner keeps a Triton CUDA-core kernel that is 1.20–1.44× slower than cuBLAS's SGEMM. It profiles that configuration at 1.39–1.62 ms, below cuBLAS's 1.72–1.79 ms, but the kernel XLA then emits runs at 2.55 ms | f32 | backend-selection/configuration; not readable (the fast side is cuBLAS) | none: the cause is not established; an option is recorded (section 3) | C: recorded, not built |
| **r04-g3**: precision HIGHEST keeps f32 dots on CUDA cores; CUTLASS example 27 computes them as 3xTF32 on tensor cores, passes the f32 rule, and is 1.42–3.29× faster on 6 shapes | f32, grouped f32 | numerical, readable | target-gated policy (rung 2) with XLA's existing `ALG_DOT_TF32_TF32_F32_X3`; it changes what HIGHEST computes, so it needs the user's decision | **B not taken** (the user, 2026-12-01) |
| **r04-g4**: XLA runs a grouped GEMM as one kernel per group; CUTLASS's grouped kernel runs every group's tiles in one launch, 1.38–2.38× faster on 4 shapes with small groups | grouped f16, f32, f64 | graph/fusion, readable | a new fusion kind or emitter (rung 4–5) | D: recorded, not built |
| **r04-g5** (found after S4, `triage_addendum_c2.md`): XLA's Triton s8 GEMM with a 16-wide K tile returns exactly twice the result on the A100, whose int8 MMA consumes K in steps of 32. XLA's search space offers such tiles, and only the autotuner's output check (autotune level ≥ 4, the default) keeps them out. A latent bug of v3 that c1 exposed | s8, s8 → f16, s8 → s32 | legality/verification, readable | a legality rule where Triton GEMM configurations become tiles (rung 2) | **c2: merged as v4** |
| Observations, one workload each (below the clustering bar): bias + GELU f16 (K0112, 1.16×), split K reduction bf16 (example 23, 1.18×) | | | none | none |

## 3. Tuning opportunities

From `tuning_opportunities.md`, measured on training workloads only with the experiment side of `tools/run_workload.py`:
- **`xla_gpu_enable_triton_gemm=false`** (r04-g2, experiment X2): every dot goes to cuBLAS. 1.20× to 1.44× on the 4 f32
  shapes where v3's autotuner chose Triton, but 0.955× on a grouped f32 workload and 0.679× on a tiny f64 GEMM, where
  Triton was the better choice. Every program passes the oracle. It applies to every dot of a module, so it is a
  module-level choice for f32-heavy programs, not a default. Recorded, not applied.
- **The dot algorithm `TF32_TF32_F32_X3`** (r04-g3, experiment X3): an existing construct that a program can ask for;
  the frontend's precision "highest" does not. All 16 f32 and grouped f32 programs pass the f32 rule (errors 0.16–0.26%
  of the bound), and the 13 timed ones are 1.36× to 2.17× faster than v1 (geomean 1.62×). XLA's 3xTF32 is still about
  1.5× slower than example 27 on the large shapes. Not applicable without changing what the program asks for.
- **r04-g1 and r04-g4:** no existing option. The option that turned dot strength reduction off was removed from XLA
  (`xla.proto` reserves it), and no option folds converts into dots or fuses independent dots into one kernel.

## 4. Candidates

### c2: int8 GEMMs on tensor cores, with a size bound and a K-tile guard (merged as v4)

- **Mechanism:**
  - On compute capability ≥ 8.0, XLA's ConvertOperandFolding pass runs in the GPU pipeline with a GPU policy
    (IntegerDotConvertFolding). It folds the widening converts of s8 operands into s32 dots: s8 × s8 → s32, no dot
    algorithm, static shapes, contracting size K ≤ 2^17 − 1, and at least 2^24 multiply-adds (result elements, batch
    included, times K).
  - The folded dot is XLA's ordinary int8 GEMM. It goes to Triton or cuBLAS, which use the int8 tensor-core MMA
    (`mma.sync.aligned.m16n8k32` with s32 accumulation), instead of DotStrengthReduction's multiply and reduce on CUDA
    cores.
  - A guard in ConvertTritonGemmConfig widens the contraction tile of a Triton GEMM whose two operands are 8-bit
    integers to at least 32.
  - Where each limit comes from:
    - the K bound keeps every partial sum of the saturating int8 MMA exact;
    - the 2^24 bound comes from experiment x5: c1's loss on a shape of 5.3 million multiply-adds is the GEMM's fixed
      latency on few output tiles, and every folded shape of 17 million or more gained;
    - the guard comes from experiment x6: v3's own Triton s8 dot with a 16-wide K tile returns exactly twice the
      result once the autotuner's check is off.
- **Diff:**
  - Branch `r04/c2-int8-fold-bound-guard`: c1's commit `1e68605` plus `27fe56f`. 8 files, +648/−4 lines against v3
    (frozen patch sha256 `f61e2b0d…`).
  - Rungs 3 (a GPU policy for an existing pass) and 2 (a target-gated configuration rule).
  - It does not change autotuning: no v3 program has an 8-bit integer dot, so every folded dot is a new instruction,
    tuned afresh.
- **Effort:** 0 build-fix attempts, no design revision. The S5 review returned `READY_FOR_IMPLEMENTATION` with S 3.0.
  It is the round's second of at most 3 candidates.

| Gate | Result |
|---|---|
| M1 build and tests | PASS: gate build from 27fe56f (job 3626329), plugin identical to the development snapshot; 4 test targets with `--nocache_test_results`: 15, 11, 11 and 52 tests, with 3 new bound tests and 4 new guard tests |
| M2 correctness | PASS: 742 workloads (60 training, 90 evaluation, 90 validation (c1's evaluation set), 490 cumulative, 12 models), 0 new failures. All 38 changed programs pass the exact integer oracle. Excluded and reported: v3's 2 known failures and r02-g4 |
| M3 reach | PASS: the 3 int8 families, 18 evaluation shapes. Every int8 workload at or above 2^24 multiply-adds changed (38) and none below it (3); nothing else changed (the evaluator also listed one convolution, from stale records: section 7) |
| M4 gain | PASS on speed: G = 19.046 (95% CI 10.684 to 33.219, n = 18); all 18 are faster, by 2.31× to 110.1×. Capability 0 of 2: FAIL |
| M5 hard limit | PASS: worst 0.544 against v3 and v1 (s8 → s32 32×672×800, a validation shape: 1.84× faster); 0 flags |
| M6 review | PASS: no model program changed; 0 known regressions worsened |
| G6 hardware safety | PASS: with `block_k = 16` forced at autotune level 1 and no cuBLAS fallback (x6's failing setting), the guard makes the tile 32 and both the direct s8 module and a widened 4096³ training workload pass the exact rule; the PTX's int8 MMA steps K by 32 and stores each output element once |
| Design re-score | S = 3.15, `REVISE_DESIGN` (below the 3.3 bar; every hard gate PASS); the user weighed it at M7, as for v2 (3.25) and v3 (3.1) |
| Decision | `ELIGIBLE_FOR_HUMAN_REVIEW` → **approved (M7, 2026-11-30) → v4** |

**On the expert-kernel workloads** (training shapes, `candidates/c2/expert_report.json`; indicative, since pairing and
gate are different sessions):
- over all 46: 1.541× (1.100 to 2.264);
- on the 5 whose program changed: 53.5× (29.8 to 82.4), from 18.2× to 87.5×; their programs are c1's;
- XLA ÷ own expert, over the 32 units with a time of their own: 1.475 → 0.792. For the int8 families: s8 32.9 → 0.795,
  s8 → f16 101.6 → 1.268, s8 → s32 83.2 → 1.080. XLA now beats the 3 requantizing units (K0812, K0816, K0837) and is
  within 1.27× of the other two;
- units where XLA beats its own expert: 19 → 22 of 32; XLA ÷ fastest expert over 41 workloads: 1.414 → 0.870.

**Found in the review, beyond the gate's numbers:**
- **Two small shapes keep v3's program.** Below the bound, c1's 1.47× and 1.86× gains on two validation shapes
  (s8 → f16 64×480×320 and s8 → s32 32×576×704) are given up with its 1.21× loss. No rule was found that keeps those
  two folded while leaving the loss out.
- **Compile time and memory, reported, not gated.** XLA's own compile of a changed program takes 3.96× v3's (median;
  0.59–3.71 s against 0.11–0.96 s), the whole compile process 1.27×: each folded dot is new to the autotuner. Buffer
  memory is 0.23 to 4.17 times v3's; the largest ratio is on a small shape (0.33 to 1.36 MB), the largest growth from
  17.6 to 48.7 MB on a GEMM split over K.
- **v3's latent bug is closed for every program,** including programs that write s8 dots directly, which reach it in
  v3 at autotune levels 1 to 3.

### c1: int8 GEMMs on tensor cores, the fold alone (`REJECT`, accepted by the user)

- **Mechanism:** the same fold, without the size bound and the guard.
- **Diff:** frozen commit `1e68605` on v3; 6 files, +400 lines (patch sha256 `eaf357bb…`): a 20-line `CanFold` policy,
  one `AddPass`, BUILD entries and 12 unit tests. Rung 3. It does not change autotuning.
- **Effort:** 0 build-fix attempts, no design revision. The S5 review returned `READY_FOR_IMPLEMENTATION` with S 3.0.

| Gate | Result |
|---|---|
| M1 build and tests | PASS: gate build from 1e68605 (job 3625520), plugin identical to the development snapshot; 3 test targets: 12, 11 and 52 tests |
| M2 correctness | FAIL by the gate's rule: 652 workloads (60 training, 90 evaluation, 490 cumulative, 12 models). All 23 changed programs pass the exact integer oracle. The 2 new failures are candidate check runs that hit the 1800 s run limit on node c303-003, on programs identical to v3's; elsewhere they pass in 5 to 11 s, and on that node v3's own check hung too (section 7) |
| M3 reach | PASS: the 3 int8 families, 18 evaluation shapes |
| M4 gain | PASS on speed: G = 14.596 (95% CI 7.345 to 27.634, n = 18); 17 faster, by 1.47× to 88.2×. Capability 0 of 2: FAIL |
| M5 hard limit | **FAIL:** s8 → s32 32×192×864 (5.3 million multiply-adds) at 1.213 and 1.212 × v3's time in the two ABBA halves, 1.217 and 1.203 in the fresh re-measurement. v3 runs it as one reduction (12.0 µs); c1's dot is split over K into a GEMM and a reduction (14.4 µs). 2 flags, 2 reproduced |
| M6 review | PASS: no model program changed |
| Design re-score | G6 FAIL → `REJECT_DESIGN` (S = 2.85): all 8 Triton configurations with a 16-wide K tile returned exactly twice the right result; only the autotuner's check kept them out |
| Decision | `REJECT` → **accepted by the user (M7, 2026-11-30)**, who left the decision to build c2 to the agent |

### Strategy B: not built

- **What it would have been:** candidate c3, cut from v4. On compute capability ≥ 8.0, an f32 dot at precision HIGHEST
  with no algorithm would use XLA's existing `ALG_DOT_TF32_TF32_F32_X3` (rung 2).
- **Numbers (experiment X3, indicative):** 1.62× (1.36 to 2.17) on its 13 timed training workloads, 1.146× over all
  46; errors 0.16–0.26% of the oracle's bound (v1's HIGHEST programs: 0.16–1.15%). Every f32 GEMM of the model suite
  would change too.
- **Why not:** it changes what precision HIGHEST computes, which is the user's decision. The user chose to close the
  round without it. The agent's recommendation was not to make it the default. This is round 3's strategy B for GEMMs,
  where XLA's algorithm already exists.

### Strategies C and D: recorded, not built

- **C (r04-g2):** the cause of the optimistic Triton profile is not established. The next step would dump the isolated
  autotuning candidate and compare its kernel with the emitted one.
- **D (r04-g4):** it needs a new fusion kind or emitter (rung 4–5), a large new code path.

## 5. Worst per-workload ratio

- **c2 (now v4), against v_r and v1** (v1 and v3 compile the int8 workloads to one program): nothing is slower. The
  worst timed workload is s8 → s32 32×672×800 (validation), at a time ratio of 0.544, i.e. 1.84× faster.
- **c1:** s8 → s32 32×192×864 (evaluation), at 1.214 against both: the M5 failure.
- **Models:** neither candidate changes a model's program. No model of the suite has an int8 dot.
- **The version against v1, from the S9 rerun:** nothing is slower than the limit. The worst timed workload is
  `v2b_bwd_bf16/2x32x8x2048x64x0x50/normal`, an attention backward with softcap that v3 changed, at a time ratio of
  1.044 (1.043 and 1.046 in the two halves; the limit is 1.05). Round 2's c2 gate measured the same program at 1.035,
  in another session.

## 6. Integration (S9) and close (S10)

**S9, integration (2026-11-30 to 12-01):**
- **The version.**
  - v4 is commit `e605e44` on `evolve/main`, with tag `v4` (local refs). Its parent is v3, and its tree is c2's frozen
    commit's (`d2c05c0`).
  - It was built from the tag in job 3627591.
  - The snapshot's `SHA256SUMS` are identical to the gate snapshot's (`r04-c2-gate`), so v4 is the binary the gate
    measured.
  - Registered as `versions/v4/manifest.json`.
- **The rerun.**
  - Scope: the full cumulative suite (490 workloads: rounds 1 to 3) and the 12 models, on v1 and v4, with the oracle
    and timing. The cumulative suite holds no int8 workload, so v4 should compile every one of them to v3's program.
  - 16 node steps, `230_r04_s9_v4_rerun_s00` to `s15`: rc 0 each, from 01:06:52Z to 08:07:57Z, on three held nodes:
    v330-014 (job 3624115, 5 steps), c306-002 (job 3618426, 6 steps) and v330-010 (job 3622199, 5 steps). Each step
    took 2,863 to 5,479 s, 19.61 node-step hours in all.
  - New in this rerun, a time guard: before each workload the step reads its node job's time left, and below 45 minutes
    it stops the node job's queue and exits, so that no run is cut off by the job's limit. It did not trigger.
  - Summary: `versions/v4/s9_summary.json` (`tacc/r04_s9_summary.py`, a copy of round 2's with two cross-checks).
- **Correctness.** 487 of the 490 cumulative workloads and all 12 models pass the oracle on both v1 and v4. The 3 that
  fail run the same program on v1 and v4:
  - v3's 2 known failures: a gather GEMM's scaled kind (1.70 times the bound on both) and a decode shape (1.03 times);
  - round 2's frontend case r02-g4, `v2b_bwd_f16/2x16x16x2048x192x0x0/normal`, in the suite since round 2's S10 and
    rerun here for the first time.

  They are v4's known failures (`versions/v4/known_failures.json`, 3 entries).
- **Programs.**
  - v4 compiles all 502 workloads to the programs c2's gate measured for the candidate, and those are v3's: on 501 in
    the gate's records, and on the depthwise workload through x7, since the gate held only its stale c303-003 records
    for v1 and v3. So v4 is v3 on everything seen before round 4: c2 changes only int8 dots, and they enter the suite
    now.
  - Against v1: 453 cumulative workloads and all 12 models compile to the same program. The 37 that changed are all in
    the attention families that v2 and v3 changed: prefill 16, backward 18, paged decode 3.
- **Speed against v1.**
  - Over the 444 timed cumulative workloads, the geomean speed-up of v4 over v1 is 1.060 (95% CI 1.039 to 1.083), with
    an unchanged workload counting 1.
  - Over the 34 timed changed ones it is 2.135 (1.880 to 2.443), from 0.958 to 5.33. The best is
    `v2a_prefill_bf16/4x32x32x2048x32x1x0/normal`. The other 3 changed workloads are scaled kinds, which the protocol
    does not time.
  - The models' programs are v1's, so their ratio is 1.
  - The 18 changed workloads that round 2's S9 also timed reproduce its ratios within 1.6% (median 0.24%), in another
    session. Every timing record of the rerun is ncu at the base clock.
- **Compile time** (reported, not gated). v4's compile wall time per workload, against c2's candidate at the gate (the
  same programs), has a median ratio of 1.02 (cumulative) and 1.05 (models). The spread follows the node:
  - both compiles on the same node: median 1.00 to 1.02;
  - the gate on c306-002 and the rerun on a v330 node: 2.47 and 2.54; the reverse: 0.42 and 0.40. The v330 nodes
    (gpu-a100-small) compiled about 2.5 times slower than c306-002; their CPUs were not compared;
  - the largest ratios are a node step's first compile (65.8 s against 2.8 s);
  - the lowest are two gate compiles of 124 s whose cause is not established (v4 now 6.4 and 6.5 s, as v3 at the
    gate).
- **`known_regressions.json`:** no entry. No workload is slower than v1 beyond the limit, in both halves or in either.
- **Usage checkpoint** "S9 v4" (2026-12-01T08:22Z): 113.5 active hours and 1.589 billion tokens of evolution work since
  the run's start.

**S10, close (2026-12-01):**
- **`suite.py add-round r04`** added 240 workloads to `suite/cumulative.json`, which now has 730 (sha256 `79698cf8…`):
  - this round's 60 training workloads;
  - c1's evaluation set (90, seed 20265226) and c2's (90, seed 20265227).
- None of the added workloads fails on v3 or v4 in the gates.
- **This report** and the usage checkpoint "S10 r04".
- **Next:** round r05, the run's last corpus batch, on v4.

## 7. Findings about the protocol and the harness

- **A faulty node, c303-003** (ledger node_job_stop 11:15Z; experiment x7, records_moved and harness_mistake 23:16Z).
  - The node hangs on certain GPU programs, whatever compiler built them, with nothing in its kernel log.
  - It caused c1's two M2 failures and about an hour of stalls in c1's gate. Its job was released, and the node is
    excluded from new node jobs, with c302-004 and c301-003.
  - **A correction to round 3's report** (section 6 there): `v2d_depthwise2d_f16/44x14x14x512x3x3x1x1/normal` is not
    a known failure. All four compiles that timed out at 1800 s ran on c303-003. On a good node (x7), v3 and v1
    compile it in 54 and 18 s, their programs are identical to c2's, and the checks pass.
  - The gate reuses one compile per key, so those stale timeouts also made the workload look "changed" in c2's gate.
    The four records, the only failed compiles in the cache, were moved aside (nothing deleted), so it compiles afresh
    from now on. No gate outcome changed.
- **The M2 rule cannot tell a node fault from a candidate fault** when the program is unchanged, and a faulty node's
  results persist through the compile cache. Whether a run-limit hit on an unchanged program must be confirmed on
  another node is still open with the user; the rule is unchanged.
- **An XLA bug found by the round:** the int8 `block_k = 16` doubling (r04-g5), fixed in v4. Whether to report it
  upstream is the user's decision; nothing has been sent.
- **Harness mistakes of the agent's, recorded and redone:**
  - two wrapper mistakes found by the smoke checks before the intake (K0112's layouts, K0837's operand reorder; 04:06Z);
  - a grouped-wrapper alignment bug that failed example 24 on one training shape; the wrappers were rebuilt and the
    workload re-paired (06:26Z);
  - the S8 usage checkpoint first run without `--since` (11:20Z); the first line stays in the usage ledger, to be
    ignored;
  - a usage label not switched to review_qa for a user question (16:20Z; backfilled);
  - the v4 build's `job_submitted` record held TACC's sbatch banner instead of the job id (23:35Z); a correcting
    record names job 3627591.
- **A data-tier note** (ledger data_tier_note, 11:20Z): while diagnosing c1's M2, the agent printed one gate shard's
  timeline (family names, compile and check times, exit codes; no shapes, kernel times or outputs), which may have
  covered evaluation workloads outside c1's families. No candidate was built from them, and c2 took M4 from a new
  evaluation set.

## 8. Jobs, queue waits and service units

| Job | Queue | Purpose | Queue wait | Run time | SU |
|---|---|---|---|---|---|
| 3624565, 3624572, 3624687, 3625411 | development | batch-4 expert wrappers, out of tree: build, fixed build, rebuild after the smoke checks, grouped-wrapper repair | 1 s; 1 s; 1 s; 4 min 25 s | 38 s; 56 s; 54 s; 4 s | at that queue's rate |
| 3625460, 3625520 | development | c1: development build and test; M1 | 39 min 14 s; 2 min 11 s | 4 min 30 s; 3 min 31 s | at that queue's rate |
| 3626190, 3626329 | development | c2: development build and test; M1 | 51 min 9 s; 44 min 46 s | 4 min 52 s; 4 min 13 s | at that queue's rate |
| 3627591 | development | the v4 build | 22 min 59 s | 2 min 13 s | at that queue's rate |
| 3618424 | gpu-a100 | held node c303-003: smoke checks, pairing, c1's gate; released after its last step (the faulty node) | 46 h 50 min | 17 h 36 min (11-29 18:05Z to 11-30 11:41Z) | at most 53 |
| 3618426 | gpu-a100 | held node c306-002: pairing, experiments, both gates, the S9 rerun | 46 h 58 min | running since 2026-11-29T18:13Z; its 48 h end about 12-01 18:13Z | charged when it ends; at most 3 per hour |
| 3622199 | gpu-a100-small | node v330-010: the same | 16 min 31 s | running since 2026-11-29T09:44Z; its 48 h end 12-01 09:44Z | charged when it ends; at most 3 per hour |
| 3619729, 3619831 | gpu-a100-small | nodes v330-015 and v330-002, since round 2: smoke checks, pairing, experiments | 21 min; 14 min | ended at their time limits, 11-30 06:44Z and 07:41Z (46 h 21 min and 45 h 34 min) | at most 139 and 137 for the whole jobs, which served rounds 2 to 4 |
| 3624115 | gpu-a100-small | node v330-014, the replacement for 3619729: experiments, c2's gate, the S9 rerun | 13 h 10 min | running since 2026-11-30T13:37Z | charged when it ends; at most 3 per hour |
| 3624116, 3626332, 3626333 | gpu-a100-small; gpu-a100 (2) | further held nodes (the user's holding preference) | pending since 11-30 00:27Z; 18:13Z | not started | none yet; at most 144 each |

- The node jobs are charged when they end, at most 3 SU per hour each (the full-node gpu-a100 rate).
- **Node-step hours by purpose** (`strategies.md` section 5, `strategies_c2.md` section 5, the S9 rerun):

  | Purpose | A100 hours |
  |---|---|
  | Smoke checks of the new wrappers and harness | 2.23 |
  | Pairing | 6.12 |
  | Triage experiments X1, X2 (with X2A), X3, X2B | 2.03 |
  | c1: development check | 0.83 |
  | c1: gate, with the two 30-minute hangs on c303-003 | 7.18 |
  | c1: the M5 re-measurement, the autotune log and the hang diagnostics | about 0.8 |
  | c2: experiments x5 and x6 | 1.54 |
  | c2: development check and G6 | about 1 |
  | c2: gate, 6 shards | 10.95 |
  | c2: experiment x7 | 0.04 |
  | S9 rerun | 19.61 |
  | **Total** | **about 52.3** |
- **Allocation balance:** 27,264 SU on 2026-12-01 (27,694 SU at round 3's report; shared with the v1 run's jobs, and
  running jobs are not charged yet).
- **Agent usage** (`tools/usage.py`, v2 accounting window, between the checkpoints "S10 r03" at 2026-11-30T02:36Z and
  "S9 v4" at 2026-12-01T08:22Z): 25.98 active hours of evolution work and 335.9 million tokens (1.70 million output),
  plus 4.35 million tokens labelled review_qa. The checkpoint "S10 r04" closes the round's account.

## 9. Not established

- **c2 (v4):**
  - other GPUs: the fold admits compute capability ≥ 8.0, and it and the bound were measured on the A100 only;
  - a better bound: no rule was found that keeps the two gaining shapes between 5.3 and 16.8 million multiply-adds
    folded while leaving the 5.3-million loss out;
  - every path through the guard: that every path to code generation passes it is read from source; only the override
    path ran on the GPU;
  - c1 against c2: on 4 of the 15 folded validation shapes their programs differ (c2 is faster on two). Whether the
    guard or autotuning noise caused that is not established;
  - unseen inputs: int8 dots with K above 2^17 − 1 stay unfolded, and the suite has none; no model of the suite has an
    int8 dot;
  - where in Triton the 16-wide int8 tile doubles the result.
- **B:** everything beyond its 13 training workloads: unseen shapes, the model suite's f32 GEMMs, compile time and
  non-finite inputs. It was not built.
- **C:** why the autotuner's Triton profile is optimistic for these f32 GEMMs.
- **c303-003:** why the node stalls.
- **Measurement:** the A/A floor of the gate nodes themselves (it was measured on another node of the same type); times
  at a free-running clock.
- **Compile time:** why the v330 nodes compile about 2.5 times slower than c306-002, and why two of c2's gate compiles
  took 124 s.
- **Transfer:** run v2's batches cover all 9 contract families of the v1 run, so the v1 run's held-out split is not an
  untouched test for run v2 (reported 2026-11-26).
