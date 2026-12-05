# Round r03 report (run v2)

- **Round:** r03 of run v2. Corpus batch v2-B3, forward convolutions: 50 expert units, 44 of which have a training
  workload of this round, in 14 families. The 6 int8/int4 units (K0208, K0210, K0217, K0221, K0225, K0236) have none:
  their contract needs an integer export path that the frontend lacks (ledger next_round_prep_progress, deferred). The
  manifest holds 62 training workloads: the 44 unit workloads plus 18 scaled kinds.
- **v_r:** v3 = `4b036b3e1e1fd6e43c93796aa1799b36d17ee280` (v1 = openxla/xla@97b8433b plus round 1's fused attention
  forward and round 2's fused attention backward).
- **Outcome: no merge. The version stays v3.**
  - The one gated candidate, c1 (16-bit 3-D convolutions channels-last), is `REJECT` by M5 alone: one cumulative
    workload is 7.2% slower, and the slowdown reproduced. The user accepted the REJECT at M7 on 2026-11-30 and kept the
    M5 rule as it is, so there is no repeated gate run.
  - Strategy B (3xTF32 for f32 3-D convolutions at precision HIGHEST) was not taken: the user chose to close the round
    (2026-11-30). Its gap, r03-g2, stays recorded.
  - c1's branch `r03/c1-conv3d-nhwc` (frozen commit `68895ee`) is kept as evidence.
- **Dates:** the round's first job (the expert wrappers) ran 2026-11-29T04:44Z, its first node step started at
  09:03:56Z, and the intake was frozen at 11:39Z. The gate decision was written at 21:06Z. The user's decisions are
  recorded at 2026-11-30T00:46Z (c1) and 02:32Z (B), and the round closed (S10) after them, at the usage checkpoint
  "S10 r03".
- **Details:**
  - `strategies.md`: the strategies and their numbers, as presented to the user;
  - `candidates/c1/decision.md`: the gate record;
  - `diagnosis.md`, `gaps.json`, `tuning_opportunities.md`: the triage, with the experiments under
    `inspect/experiments/`.

## 1. Pairing outcome per family

From `pairing/pairing_table.json`, cold caches, geometric mean over the family's shapes. "XLA ÷ fastest" is XLA v3's
time divided by the fastest other side in the same session, and "XLA ÷ expert" divides by the fastest expert. Above 1,
XLA is slower. The status and outcome labels are those `tools/pair.py` wrote. "ex N" is CUTLASS example N.

| Family | Status, outcome | Experts passing G1 and G2 (shapes) | XLA ÷ fastest | XLA ÷ expert |
|---|---|---|---|---|
| v2d_fprop2d_f32 | paired: gap, readable | K0752 4, ex 28 3, K0742 1, K0743 1 (K0741, K0751 0) | 1.12 | 0.93 |
| v2d_group2d_f16 | paired: gap, readable | K0878 7, K0875 5, K0880 5, K0881 5, K0882 5, K0874 3, K0877 3, K0879 3 | 1.01 | 0.57 |
| v2d_fprop2d_f16 | paired: parity | K0744 12, K0739 8, K0748 5, K0753 5, K0746 2, K0755 2, K0757 1 (K0282 to K0286 0) | 0.91 | 0.34 |
| v2d_fprop3d_f16f32 | incomplete | K0269 1 | 1.40 | 0.80 |
| v2d_ssr_fprop3d_f16 | incomplete | ex 25 (3-D) 1 | 0.82 | 0.81 |
| v2d_fprop3d_f32 | incomplete | K0271 2, K0274 1, K0275 0 | 0.98 | 0.89 |
| v2d_fprop2d_f16f32 | incomplete | K0754 2, ex 16 2, ex 17 1 | 0.99 | 0.99 |
| v2d_ssr_fprop2d_f16 | incomplete | ex 25 1 | 0.84 | 0.84 |
| v2d_group2d_f16f32 | incomplete | ex 42 1 | 0.82 | 0.80 |
| v2d_deconv2d_f32 | incomplete | K0909 1, K0912 1, K0915 1 | 0.88 | 0.21 |
| v2c_ssr_wgrad2d_f16 | incomplete | ex 26 1 | 0.06 | 0.04 |
| v2d_deconv2d_f16 | incomplete | ex 34 0 | 0.97 | none |
| v2d_depthwise2d_f16 | incomplete | ex 46 0 | 0.92 | none |
| v2d_b2b2d_f16 | incomplete | ex 13 (register and shared-memory variants) 0 | 0.41 | none |

- **What "incomplete" means:** fewer than 3 timed shapes, or no expert passed G1 and G2 on 3 shapes. Each unit brings
  one training shape, so a family with fewer than 3 units is incomplete by construction; the others are incomplete
  where no single expert passed on 3 shapes.
- **Expert-kernel workloads (the user's measure for run v2):** XLA v3 takes 0.432× its unit's own expert, over the 32
  units with a time of their own, and is faster than its own expert on 28 of the 32. It takes 0.508× the fastest
  expert's time over 40 workloads. XLA runs every convolution of this batch in cuDNN, which is ahead of most CUTLASS
  units.
- **v1 and v3 compile all 44 training workloads to the same programs** (the gate's program hashes): rounds 1 and 2
  changed attention only.
- **Pairing cost:** 8 node steps, 10.45 A100 hours, after 7.46 A100 hours of smoke checks of the new wrappers and
  harness (4 node steps). The smoke checks found one contract defect before the intake: 4 alignment units need K a
  multiple of 8, so 4 training shapes changed (ledger harness_mistake).

## 2. Gaps found

| Gap | Families | Evidence class | Layer and rung | Taken up |
|---|---|---|---|---|
| **r03-g1**: on compute capability 8.x, 16-bit 3-D convolutions get channels-first layouts, so XLA and cuDNN transpose around cuDNN's channels-last tensor-core kernel (44% and 53% of the time); torch's cuDNN path is 1.40× faster. The same gap as round 2's r02-g2, here in the forward direction | fprop3d f16→f32, ssr_fprop3d f16 | lowering/target; not readable (the fast reference is a library path; the CUTLASS units are slower than XLA) | target-gated policy (rung 2): round 2's c1 patch, unchanged; rung 1 option in section 3 | **c1: REJECT (M5), accepted by the user** |
| **r03-g2**: precision HIGHEST keeps f32 convolutions on cuDNN's CUDA-core kernels; CUTLASS example 28 computes them as 3xTF32 on tensor cores, 1.42–2.30× faster on 3 shapes, and passes the oracle | fprop2d f32 | numerical, readable | rung 3 (a pass, the convolution analog of the dot algorithm rewriter) or rung 5 (a fused kernel); either changes what HIGHEST computes, so it needs the user's decision | **B not taken** (the user, 2026-11-30); B2 left for a later round |
| r03-o1 (an observation, not a gap): one grouped shape with 128 → 256 channels per group | group2d f16 (1 shape) | backend-selection; XLA's autotune log shows cuDNN offering no direct engine, and the fastest one already chosen | none | nothing to change |
| f16→f32 2-D forward: the f32 result is a separate convert kernel | fprop2d f16→f32 | frontend (r02-g3 again) | none | no patch |

**What the experiments settled for r03-g2** (`diagnosis.md` section 2.1, training workloads only):
- **X3T:** the 3xTF32 decomposition written into the module and compiled by v3's own cuDNN path is correct on all 10
  workloads, but slower than v1 on every 2-D workload (0.53–0.86×). Three TF32 convolutions plus the split and sum work
  cost more than cuDNN's one FMA kernel.
- **X3T2:** with channels-last layouts the decomposition is slower still in 7 of 8 timed cases, and the one exception
  still loses to v1, so the 2-D loss does not come from cuDNN's layout conversions. On the three f32 3-D training
  workloads, with v3's own layouts, the decomposition is 1.22×, 1.79× and 3.27× faster (geomean 1.925), because cuDNN's
  3-D FMA engines are slow. Its largest error is 2.8–23.3× f32's, at most 1.14% of the oracle's bound.
- So the 2-D gap that the expert shows needs a fused kernel (B2), and the 3-D gain (B) answers no expert gap.

## 3. Tuning opportunities

From `tuning_opportunities.md`, measured on training workloads only with the experiment side of `tools/run_workload.py`:
- **`xla_gpu_force_conv_nhwc=true`** (r03-g1, strategy A1): 1.511× and 1.515× on the two 16-bit 3-D training
  workloads (7 → 2 and 7 → 3 kernels; the oracle passes on the normal and scaled kinds). It turns every convolution of a
  module channels-last, f32 included, where it loses (f32 3-D: 0.911×, 0.998×, 0.920×). Recorded, not applied.
- **`xla_gpu_experimental_enable_conv_fusion=true`:** every program changes and passes, at 0.925–1.000×. No
  opportunity.
- **r03-o1 and r03-g2:** no existing option helps. No option allows tensor-core arithmetic for a HIGHEST convolution,
  and 1xTF32 would fail the oracle anyway: the TF32 units K0741 and K0751 fail at 1.16–1.48 × the bound.

## 4. Candidates

### c1: 16-bit 3-D convolutions channels-last (REJECT, accepted by the user)

- **Mechanism:** on compute capability 8.x, 16-bit (f16, bf16) convolutions with 3 spatial dimensions get the
  channels-last layouts (NDHWC, ODHWI) that 2-D ones already get, in `layout_assignment.cc`'s heuristic. f32
  convolutions and other GPUs keep their layouts.
- **Diff:** round 2's c1 commit cherry-picked onto v3, byte-identical. 2 files: `layout_assignment.cc` +14/−4 and its
  test +100 (3 tests). Patch sha256 `4b00671f…`. Rung 2. It does not change autotuning.
- **Effort:** 0 build-fix attempts, 0 design revisions, no S5 review (a target-gated layout choice in one existing
  pass). 1 of the round's 3 candidate slots.

| Gate | Result |
|---|---|
| M1 build and tests | PASS: gate build from 68895ee (job 3622867), plugin identical to the development snapshot; `layout_assignment_test` 57 tests with `--nocache_test_results` |
| M2 correctness | PASS: 502 workloads (62 training, 84 evaluation, 344 cumulative, 12 models), 0 new failures; 4 excluded and reported (section 6) |
| M3 reach | PASS: 4 families (this round's two 3-D forward families, round 2's two 3-D gradient families), 12 evaluation shapes |
| M4 gain | PASS on speed: G = 1.704 (95% CI 1.579 to 1.840, n = 12), 1.37 to 2.13 per shape. Capability 0 of 2: FAIL |
| M5 hard limit | **FAIL:** `v2c_dgrad3d_f16f32/3x32x28x28x32x256x3x3x3x1x1/normal` (cumulative, from round 2's c2 evaluation set) at 1.072 × v3's time in both ABBA halves; the fresh re-measurement repeated it (1.073). 2 flags, 2 reproduced |
| M6 review | PASS: no model program changed; 0 known regressions worsened |
| Decision | `REJECT` → **accepted by the user (M7, 2026-11-30)**; the M5 rule unchanged; not merged |

**Why the one workload is slower.**
- c1 removes that workload's 177 µs of layout kernels, as everywhere else. But the gate's c1 program runs the gradient
  in cuDNN engine 23 (657.4 µs), where v3 runs engine 43 (449.0 µs).
- In two fresh compiles with XLA's autotune log (`candidates/c1/m5_explain/`), cuDNN offers the same 32 configurations
  for both layouts. Fresh c1 picks engine 43 too, measured by the autotuner at 402.8 µs, against 516.1 µs for v3's
  choice. It measures engine 23 at 585.4 µs.
- So the loss is one autotuning sample of an instruction that c1 creates and must tune afresh. The current M5 rule
  re-times the same program, so it cannot tell this apart from a real slowdown. The user kept the rule; the fresh
  program was not timed.

**Everything else:**
- 39 of the 40 timed changed workloads are faster, 1.25× to 2.63×. Kernels per call drop from 3–11 to 2–6, and buffer
  memory to 0.35–1.00 of v3's.
- The shapes of round 2's c1 evaluation set measure as they did in that gate (for example 1.252 against 1.250).
- **On the expert-kernel workloads** (`candidates/c1/expert_report.json`): 1.019× over all 44 (1.000 to 1.050), and
  1.529× on its 2 (1.509 to 1.549). XLA was already faster than both units, and c1 widens the margin: K0269 0.797 → 0.515,
  K0432 0.812 → 0.538 (XLA ÷ own expert, indicative across sessions).
- **Compile time:** XLA's own compile of a changed program takes 3.3× v3's (median; 0.6–3.4 s against 0.2–0.6 s).
  Reported, not gated.

### Strategy B: not built

- **What it would have been:** candidate c2, a pass that computes f32 3-D convolutions at precision HIGHEST as three
  TF32 convolutions of split operands with an f32 sum, on compute capability ≥ 8.0.
- **Numbers (experiment, indicative):** 1.925× on its 3 training workloads, 1.046× (1.000 to 1.118) over all 44.
- **Why not:** it changes what precision HIGHEST computes, which is the user's decision. The user chose to close the
  round without it. The agent's recommendation was not to make it the default: no expert of the corpus shows a 3-D
  gap.

## 5. Worst per-workload ratio

- **c1, against v_r and v1** (v1 and v3 compile that workload to one program): the M5 workload above, at a time ratio
  of 1.072, i.e. 7.2% slower. The ratio is 11 times the larger A/A floor, and its ABBA halves agree within 0.03% in
  both runs. The other 39 timed changed workloads are 1.25× to 2.63× faster.
- **Models:** c1 changes no model's program. No model of the suite has a 3-D convolution.
- **The version:** v3 is unchanged by this round, so no workload's ratio against v1 changes.

## 6. Close (S10)

**No S9:** no candidate was approved.

**S10, close (2026-11-30):**
- **`suite.py add-round r03`** added 146 workloads to `suite/cumulative.json`, which now has 490:
  - this round's 62 training workloads;
  - c1's evaluation set, 84 workloads (seed 20264226).
- **A known failure now in the suite.** One of the added evaluation workloads, `v2d_depthwise2d_f16/44x14x14x512x3x3x1x1/normal`,
  does not compile within the run limit of 1800 s on v1, v3 and c1 alike. The next gate excludes it as failing at v_r,
  like round 2's frontend case r02-g4, but every later gate will spend up to 30 minutes on its compiles. The limit was
  not changed.
- **M2's other exclusions,** unchanged from round 2: v3's two known failures (`v2_gather_gemm_f16/8192x4096x4096x2048/scaled`
  and `v2a_dec_f16/11x16x4x8x14892x32x0x0x22/normal`) and r02-g4 (`v2b_bwd_f16/2x16x16x2048x192x0x0/normal`).
- **This report** and the usage checkpoint "S10 r03".
- **Next:** round r04, the run's fourth corpus batch, on v3.

## 7. Findings about the protocol and the harness

- **A harness mistake of the agent's, found and redone** (ledger harness_mistake, 2026-11-29T20:06Z):
  - A cache-warming step ran on node c302-004, whose module system is broken. Its `module load cuda/12.8` failed
    silently, and XLA compiled with the venv's ptxas 12.9, so 22 unrelated workloads looked "changed" (only the PTX
    version line differed).
  - It was caught from the shard counts before evaluation. The 88 compile records and 104 gate records involved were
    moved aside (nothing deleted), and the shard ran again on good nodes.
  - Every node job's start check, and every compiling step, now requires CUDA 12.8's ptxas. c302-004 is excluded.
- **The compile cache does not key on the CUDA toolchain.** A program compiled with another ptxas is taken for the same
  program. The ptxas check closes the hole for this run; the harness itself is unchanged.
- **M5's re-measurement re-times the same program.** When a candidate's own autotuning makes the difference, a
  re-measurement cannot tell. The user kept the rule (2026-11-30). It applies again to any later candidate whose change
  creates instructions the autotuner must tune afresh.
- **A data-tier slip** (ledger data_tier_note, 2026-11-29T19:48Z): while diagnosing the gate, the agent read the names
  of four evaluation shapes outside c1's families, with no results. No candidate was built from them, and that
  evaluation set is now in the cumulative suite.

## 8. Jobs, queue waits and service units

| Job | Queue | Purpose | Queue wait | Run time | SU |
|---|---|---|---|---|---|
| 3621691 | development | batch-3 expert wrappers: 16 libraries, out of tree | 1 s | 49 s | at that queue's rate |
| 3622536 | development | c1: development build and test | 1 s | 2 min 53 s | at that queue's rate |
| 3622867 | development | c1: M1 gate build and test | 0 s | 2 min 39 s | at that queue's rate |
| 3622199 | gpu-a100-small | third node: smoke checks, pairing, experiments, gate shards, the M5 re-measurement | 16 min 31 s | running since 2026-11-29T09:44Z; held to 12-01 09:44Z | charged when it ends; at most 3 per hour |
| 3619729, 3619831 | gpu-a100-small | node steps since round 2 (both rounds) | 21 min; 14 min | running since 2026-11-28T08:23Z and 10:07Z; their 48 h ends at 08:23Z and 10:07Z on 11-30 | charged when they end; at most 3 per hour each |
| 3618424, 3618426 | gpu-a100 | held nodes (48 h), gate shards and experiments | 46 h 50 min; 46 h 58 min | running since 2026-11-29T18:05Z and 18:13Z | charged when they end; at most 3 per hour each |
| 3618425 | gpu-a100 | held node on c302-004 (the faulty node above), stopped | 46 h 52 min | 1 h 53 min | at most 5.7 |
| 3624115, 3624116 | gpu-a100-small | replacements for 3619729 and 3619831 (the user's holding preference) | pending since 2026-11-30T00:27Z | not started | none yet; at most 288 |

- **Node-step hours by purpose** (`strategies.md` section 5): smoke checks 7.46, pairing 10.45, triage experiments 3.02,
  c1's development check 0.13, c1's gate 13.88 (about 2.4 of them redone work after the harness mistake). Total 34.94
  A100 hours.
- **Allocation balance:** 27,694 SU on 2026-11-30 at about 02:35Z (27,758 on 2026-11-29 at about 20:05Z; shared with
  the v1 run's jobs, and running jobs are not charged yet).
- **Agent usage** (`tools/usage.py`, between the checkpoints "S10 r02" at 2026-11-29T09:06Z and "S8 r03 c1 REJECT" at
  21:07Z): 272.4 million tokens, almost all read from cache, of which 1.32 million were output; 12.0 active hours,
  including waits for jobs. The checkpoint "S10 r03" closes the round's account.

## 9. Not established

- **c1:**
  - whether c1 with engine 43 on the failing shape is faster than v3 (the fresh compile was not timed);
  - how often the autotuner's choice for a re-laid-out convolution flips (two samples on one shape disagree; the other
    39 have one each);
  - bf16 3-D convolutions and 3-D convolutions with a 16-bit result (the rule covers them; the suite has none);
  - other 8.x GPUs; the compile-time cost in programs with many convolution shapes.
- **B:** everything beyond its three training shapes: the f32 3-D gradients of the cumulative suite, unseen shapes,
  compile time with three convolutions to tune, and non-finite inputs. It was not built.
- **The depthwise evaluation shape:** why XLA's compile does not finish in 30 minutes. It was validation data in this
  round, so it was not investigated.
- **Measurement:** the A/A floor of the gate nodes themselves (it was measured on another node of the same type); times
  at a free-running clock.
- **Transfer:** run v2's batches cover all 9 contract families of the v1 run, so the v1 run's held-out split is not an
  untouched test for run v2 (reported 2026-11-26).

## Correction (2026-12-01, recorded in round r04)

Section 6 calls `v2d_depthwise2d_f16/44x14x14x512x3x3x1x1/normal` a known failure that does not compile within the run
limit on v1, v3 and c1. That is wrong.
- Every compile of it that timed out ran on node c303-003, which was found on 2026-11-30 to hang on certain GPU
  programs, whatever compiler built them.
- On a good node (round r04's experiment x7, `rounds/r04/candidates/c2/review/x7_depthwise/`), v3 and v1 compile it in
  54 and 18 s, and their programs pass the oracle.
- The stale compile records were moved aside, not deleted (`rounds/r04/candidates/c2/moved_c303-003/moved.json`), so
  later gates compile it afresh.

The same finding answers section 9's open question about its compile time. Ledger: `rounds/r04/ledger.jsonl`,
harness_mistake of 2026-11-30T23:16:13Z. Nothing else in this report changes.
