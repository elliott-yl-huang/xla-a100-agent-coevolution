# Round r02 report (run v2)

- **Round:** r02 of run v2. Corpus batch v2-B2, training backward: 50 expert units, 47 of which have a training
  workload of this round (`inputs/expert_corpus_a100/top250/round_workloads_v2.json`), in 12 families. The manifest
  holds 61 training workloads: the 47 unit workloads plus their scaled kinds.
- **v_r:** v2 = `c385181a8b5806421f380a2e107c4dfb758677c4` (v1 = openxla/xla@97b8433b plus round 1's fused attention
  forward).
- **Outcome:** candidate c2, the fused attention backward, is merged as **v3**.
  - The user chose it at M7 on 2026-11-29 (strategy A only).
  - v3 is commit `4b036b3` on `evolve/main`, tag `v3` (local refs). It is a squash of the frozen commit `d3d284f`, with
    the same tree.
  - Candidate c1 (strategy B, 16-bit 3-D convolutions channels-last) was also `ELIGIBLE_FOR_HUMAN_REVIEW`. It was not
    chosen, so it is not merged, and its branch `r02/c1-conv3d-nhwc` is kept as evidence. A later merge would need a
    rebase onto v3 and a new gate.
- **Dates:** the round's first node job started 2026-11-28T08:23Z. The round closed (S10) on 2026-11-29 at about
  09:07Z (usage checkpoint "S10 r02", 09:06:43Z), after the S9 rerun ended at 08:54Z.
- **Details:**
  - `strategies.md`: the strategies and the numbers;
  - `candidates/c1/decision.md` and `candidates/c2/decision.md`: the gate records;
  - `diagnosis.md`, `gaps.json`, `tuning_opportunities.md`: the triage.

## 1. Pairing outcome per family

From `pairing/pairing_table.json`, cold caches, geometric mean over the family's shapes. "XLA ÷ fastest" is XLA v2's
time divided by the fastest other side in the same session, and "XLA ÷ expert" divides by the fastest expert. Above 1,
XLA is slower. The status and outcome labels are those `tools/pair.py` wrote.

| Family | Status, outcome | Experts passing G1 and G2 (shapes) | XLA ÷ fastest | XLA ÷ expert |
|---|---|---|---|---|
| v2b_bwd_f16 | paired: gap, readable | FA2 14, FA3 12 | 1.99 | 1.99 |
| v2b_bwd_bf16 | paired: gap, readable | FA2 6, FA3 6 | 1.51 | 1.51 |
| v2c_dgrad2d_f16f32 | paired: gap, readable | K0910 4, K0913 4, K0918 1, K0919 4, K0925 5 | 1.17 | 1.14 |
| v2c_dgrad2d_f16 | paired: parity | K0884 3 (5 other units 0) | 0.84 | 0.56 |
| v2c_wgrad2d_f16f32 | paired: XLA fastest | K0039 2, K0042 3, K0047 2 | 0.08 | 0.04 |
| v2c_wgrad2d_f32 | paired: parity | K0046 3 (2 other units 0) | 0.29 | 0.03 |
| v2c_dgrad3d_f16f32 | incomplete | K0758 1 | 1.40 | 0.82 |
| v2c_dgrad3d_f32 | incomplete | K0765 2, K0762 0 | 0.95 | 0.16 |
| v2c_wgrad3d_f16f32 | incomplete | K0469 1 | 0.11 | 0.08 |
| v2c_wgrad3d_f32 | incomplete | K0470 2, K0475 0 | 0.43 | 0.20 |
| v2c_dgrad2d_f32 | incomplete | K0905 0, K0911 0 | 1.00 | none |
| v2c_wgrad2d_f16 | incomplete | K0477 0, K0478 0 | 0.06 | none |

- **What "incomplete" means:** fewer than 3 timed shapes, or no expert passed G1 and G2 on 3 shapes. Many CUTLASS
  convolution units failed to build or to pass the oracle on some shapes.
- **Expert-kernel workloads (the user's measure for run v2):** XLA v2 takes 0.65× its unit's own expert, over the 33
  units with a time of their own, and 0.61× the fastest expert, over 39 workloads. 16 of the 33 are already slower than
  XLA. The convolution units, where XLA runs cuDNN, pull these means down. Attention backward f16 takes 1.89× its own
  experts.
- **Pairing cost:** 13 node steps, 12.53 A100 hours.

## 2. Gaps found

| Gap | Families | Evidence class | Layer and rung | Taken up |
|---|---|---|---|---|
| **r02-g1**: XLA computes attention's backward in 5 GEMM and 2 softmax-gradient kernels, with the S × S scores, probabilities and their gradients in device memory (34–60% of the time in the two [S, S] passes); FlashAttention keeps them on chip and recomputes them from per-row statistics | bwd f16, bwd bf16 | graph/fusion, readable | fusion-kind extension formed by a pass (rung 5), extending round 1's | **c2, merged as v3** |
| **r02-g2**: on compute capability 8.x, the layout heuristic gives channels-last layouts only to 2-D 16-bit convolutions, so 3-D ones run between six transposes around cuDNN's channels-last kernel (30–43% of the time) | dgrad3d f16→f32, wgrad3d f16→f32 | lowering/target; not readable (the fast reference is a library path; the CUTLASS units are slower than XLA) | target-gated policy (rung 2); rung 1 option below | c1: eligible, not chosen |
| **r02-g3**: the f16→f32 data gradient writes f16 and converts in a separate kernel (21–43%); the convolution fusion rejects an upcasting output convert | dgrad2d f16→f32 | backend-selection/configuration, readable | none this round: the fix needs a cuDNN-graph engine with an f32 output for f16 operands, or a non-library kernel, both larger than the gap (≤ 1.47× on 3 workloads) | no candidate |
| **r02-g4**: `v2b_bwd_f16/2x16x16x2048x192x0x0/normal` fails the oracle on v1 and v2 (1.293 × the bound): the frontend rounds the constant 1/√192 to f16 | bwd f16 (1 workload) | numerical, readable; frontend (P0) | none: recorded and reported, no compiler patch; with the exact f32 scale it passes (0.496) | reported |

## 3. Tuning opportunities

From `tuning_opportunities.md`, measured on training workloads only with the experiment side of `tools/run_workload.py`:
- **`xla_gpu_force_conv_nhwc=true`** (r02-g2, strategy B1): 1.523× and 1.399× on the two 16-bit 3-D training workloads
  (7 → 2 and 8 → 3 kernels; the oracle passes on the normal and scaled kinds). On f32 3-D it gives the same kernels at
  0.991–0.998×, and on 2-D f16 the program is identical. It is recorded, not applied: it turns every convolution of a
  module channels-last.
- **`xla_gpu_experimental_enable_conv_fusion=true`** (r02-g3): every program changes and passes, but the convert stays a
  separate kernel: 0.906–1.002×. No opportunity.
- **r02-g1:** no existing option fuses the backward or skips masked tiles.
- **r02-g4:** `xla_gpu_enable_triton_gemm=false` leaves the failure unchanged (1.2929 × the bound): it is the frontend's
  constant, not the GEMM backend.

## 4. Candidates

### c2: fused attention backward (merged as v3)

- **Mechanism:**
  - FusedAttentionRewriter outlines the attention backward the frontend writes into three kCustom fusions whose
    computations are the original HLO: the row statistics (m, l and rowsum(dP ∘ P)), dQ, and dK and dV per query head.
  - Each is emitted as one Triton kernel that recomputes the score tiles from the statistics, with no atomics
    (deterministic). The group sum of grouped-query attention stays an XLA reduction.
  - The rule: compute capability ≥ 8.0, f16 or bf16, padded head size ≤ 64, or 128 with at most 2/3 of the score tiles
    computed.
  - It also fixes three latent holes of round 1's forward matcher.
- **Diff:**
  - 16 files, +2961/−18 lines (frozen patch sha256 6f0e6c0d…).
  - Rung 5, extending round 1's pass and emitter.
  - It does not change autotuning. It is on by default.
- **Effort:** 1 build-fix attempt (a test-only rename), 0 design revisions. The S5 review returned
  READY_FOR_IMPLEMENTATION with S 3.0.

| Gate | Result |
|---|---|
| M1 build and tests | PASS: build from d3d284f identical to the development snapshot; 7 test targets with `--nocache_test_results`; 2 planned tests the frozen commit lacked ran as gate-side evidence on the test-only commit 0d251e9 and pass |
| M2 correctness | PASS: 356 workloads (61 training, 72 evaluation, 72 of c1's set as validation, 139 cumulative, 12 models), 0 new failures; 3 fail at v_r with programs c2 does not change, excluded and reported |
| M3 reach | PASS: 2 families, 5 evaluation shapes, 18 changed workloads |
| M4 gain | PASS on speed: G = 2.263 (95% CI 1.751 to 2.923, n = 5). Capability 0 of 2: FAIL |
| M5 hard limit | PASS: 16 timed, 0 flags, 0 reproduced; worst 1.035 (below) |
| M6 review | PASS: no model program changed, 0 known regressions worsened |
| G6 hardware safety | PASS: PTX read; racecheck, memcheck, synccheck and initcheck 0 errors on training and adverse development shapes, both tilings |
| Design re-score | S = 3.10, REVISE_DESIGN (below the 3.3 bar; all hard gates G0 to G8 PASS); the user weighed it at M7 |
| Decision | ELIGIBLE_FOR_HUMAN_REVIEW → **approved (M7) → v3** |

**On the expert-kernel workloads** (training shapes, `candidates/c2/expert_report.json`):
- over all 47: 1.095× (1.025 to 1.187);
- on the 7 whose program changed: 1.842× (1.399 to 2.393), 0.967 to 2.768;
- their gap to their own expert falls from 2.3–5.0× to 1.4–2.0× (indicative: pairing and gate are different sessions,
  and the gate's v2 programs differ from the pairing's on all 7);
- attention backward f16, XLA ÷ own expert: 1.888 → 1.400. No unit crosses to the faster side.

**Found in the review, beyond the gate's numbers:**
- **Batch size 1 is not matched.** At batch 1, XLA folds the transposes of the S × S operands into the dK and dV dots
  before the rewriter runs, and the matcher accepts only an explicit transpose. The programs stay v2's: correct, no
  gain. 3 gate workloads the rule admits are affected. The review probe (node step 143, development shapes) confirms
  it.
- **One training workload is 3.4% slower** (bf16 2×32×8×2048×64, softcap 50, no mask). c2's kernels take 33–83% longer
  there than without softcap; the cause and where the loss starts are not established.
- **c2's kernels trail the triage experiment's hand-written kernels** by 6–29% at padded head size ≤ 64
  (cross-session), and equal them at 128. The cause is not established.

### c1: 16-bit 3-D convolutions channels-last (eligible, not chosen)

- **Mechanism:** on compute capability 8.x, 16-bit convolutions with 3 spatial dimensions get the channels-last layouts
  (NDHWC, ODHWI) that 2-D ones already get, in `layout_assignment.cc`'s heuristic; f32 convolutions and other GPUs keep
  their layouts.
- **Diff:** 2 files, `layout_assignment.cc` +14/−4 and its test +100 (3 tests). Rung 2. It does not change autotuning.
- **Effort:** 0 build-fix attempts; no S5 review (a target-gated layout choice in one existing pass).

| Gate | Result |
|---|---|
| M1 build and tests | PASS: build from 5d9ffaa identical to the development snapshot; `layout_assignment_test` 57 tests |
| M2 correctness | PASS: 284 workloads (61 training, 72 evaluation, 139 cumulative, 12 models), 0 new failures; the same 3 excluded |
| M3 reach | PASS: 2 families, 12 evaluation shapes |
| M4 gain | PASS on speed: G = 1.538 (95% CI 1.384 to 1.732, n = 12). Capability 0 of 2: FAIL |
| M5 hard limit | PASS: worst 0.800 (nothing slower), 0 flags |
| M6 review | PASS: no model program changed |
| Decision | ELIGIBLE_FOR_HUMAN_REVIEW → not chosen by the user; not merged |

- On the expert-kernel workloads: 1.016× over all 47, 1.461× on its 2. XLA was already faster than both CUTLASS units,
  and c1 widens the margin (K0758 0.82 → 0.54, K0469 0.078 → 0.056).
- Cost: XLA's own compile of a changed program takes 3.5× v2's (new autotuning of the re-laid-out convolutions).

## 5. Worst per-workload ratio

- **c2 (now v3), against v_r and v1** (v1 and v2 compile it to the same program): the worst timed workload is
  `v2b_bwd_bf16/2x32x8x2048x64x0x50/normal`, at a time ratio of 1.035, i.e. 3.4% slower. It is within M5's limit of 1.05,
  and real: the same in both ABBA halves, 5 times the larger A/A floor. The other 15 timed workloads are 1.38× to 3.30×
  faster.
- **c1:** the worst is 0.800 (1.25× faster); nothing is slower.
- **Models:** neither candidate changes a model's program.

## 6. Integration (S9) and close (S10)

**S9, integration (2026-11-29):**
- **The version.**
  - v3 is commit `4b036b3` on `evolve/main`, with tag `v3` (local refs).
  - It was built from the tag in job 3621478.
  - The snapshot's `SHA256SUMS` are identical to the gate snapshot's (`r02-c2-gate`), so v3 is the binary the gate
    measured.
  - Registered as `versions/v3/manifest.json`.
- **The rerun.**
  - Scope: the full cumulative suite (139 workloads: round 1's training and evaluation sets) and the 12 models, on v1 and
    v3, with the oracle and timing.
  - Node steps `145_r02_s9_v3_rerun_s0` to `s3`: 9.03 A100 hours on the two node jobs.
  - The first attempt (steps 144) ran no workload: the step script iterated the suite document instead of its workload
    list. It is recorded as a harness mistake and was redone.
  - Summary: `versions/v3/s9_summary.json` (from `tacc/r02_s9_summary.py`).
- **Correctness.**
  - 137 of 139 cumulative workloads pass on v1 and on v3.
  - The 2 that fail do so on both versions with identical errors:
    - `v2_gather_gemm_f16/8192x4096x4096x2048/scaled`, at 1.70 × the bound;
    - `v2a_dec_f16/11x16x4x8x14892x32x0x0x22/normal`, at 1.03 ×.
  - Both already failed at v_r in this round's gates. They are v3's known failures (`versions/v3/known_failures.json`).
  - All 12 models pass.
- **Programs.**
  - All 151 of v3's programs are identical to the ones c2 was gated with.
  - Against v1: 120 cumulative programs and all 12 model programs are identical.
  - 19 changed, all from round 1's fused attention forward, in the prefill and paged families.
- **Speed against v1.**
  - On the 18 timed changed workloads: 2.31 × geomean (95% CI 1.91 to 2.81), from 1.30 × to 5.42 ×.
  - Over all 126 timed cumulative workloads, with unchanged ones counted as 1: 1.13 × (1.07 to 1.20).
  - No workload is slower than v1 beyond 1.05 in both ABBA halves.
  - The 12 scaled-kind workloads are not timed, by the protocol, and neither is the failing normal one.
  - The 18 changed workloads were timed before, at round 1's gate, with the same v1 and v2 programs. This rerun's ratios
    differ from those by a median of 0.37% and at most 2.9% (cross-session, base clock in both).
- **Compile time.**
  - v3 compiles as fast as c2 did at the gate: median ratio 1.00.
  - 3 outliers took 2.6 × to 12.5 × longer, among them 85 s for the first compile on one node.
  - That one is consistent with the first load of a new 330 MB plugin from `$WORK`, which once took 76 s. The cause is
    not established.
- **`known_regressions.json`:** no entry.
- **Usage checkpoint** "S9 v3" (09:04:36Z): 938.6 M tokens and 70.3 active hours of evolution work since the run began.

**S10, close (2026-11-29):**
- **`suite.py add-round r02`** added 205 workloads to `suite/cumulative.json`, which now has 344:
  - this round's 61 training workloads;
  - c1's and c2's evaluation sets, 72 each.
- **A known failure now in the suite.** One of the added workloads already fails on v1, v2 and v3:
  `v2b_bwd_f16/2x16x16x2048x192x0x0/normal`, gap r02-g4, the frontend's f16 constant. The next gate excludes it as
  failing at v_r.
- **This report** and the usage checkpoint "S10 r02".
- **Next:** round r03, corpus batch v2-B3 (convolution forward, 50 units).

## 7. Jobs, queue waits and service units

| Job | Queue | Purpose | Queue wait | Run time | SU |
|---|---|---|---|---|---|
| 3619330 | gpu-a100-small | first node job of the round | 4 h 31 min | 15 min 3 s (node failure) | at most 0.8 |
| 3619729 | gpu-a100-small | node steps: pairing, triage experiments, gates, probe, S9 rerun | 21 min | running since 2026-11-28T08:23Z (24 h 44 min at the close); it goes on serving round r03 | charged when it ends; at most 3 per hour |
| 3619831 | gpu-a100-small | node steps (the second node), including the S9 rerun | 14 min | running since 2026-11-28T10:07Z (22 h 59 min at the close); it goes on serving round r03 | charged when it ends; at most 3 per hour |
| 3620246, 3620303 | development | c1: development build; M1 | 1 s; 10 min | 3 min 6 s; 2 min 41 s | at that queue's rate |
| 3620503, 3620555, 3620571, 3620729, 3620767 | development | c2: 3 development build and test jobs; M1; the gate-side tests | 1 s to 9 min 34 s | 22 min 42 s in all | at that queue's rate |
| 3621478 | development | the v3 build | 46 min 18 s | 1 min 57 s | at that queue's rate |
| 3618424, 3618425, 3618426 | gpu-a100 | held nodes (48 h each) for the run | pending since 2026-11-27T19:15Z | not started | none yet; at most 432 |

- The node jobs are charged when they end, at most 3 SU per hour each (the full-node gpu-a100 rate).
- Allocation balance: 27,822 SU on 2026-11-29 at 09:05Z (shared with the v1 run's jobs).
- Node-step hours by purpose: `strategies.md` section 5, plus 9.03 A100 hours for the S9 rerun.

## 8. Not established

- **c2 (v3):**
  - the cause of its softcap slowdown, and where among softcap shapes the loss starts;
  - why its generated kernels trail the triage experiment's at padded head size ≤ 64;
  - more evidence on unseen shapes: its M4 rests on 5 shapes;
  - other equivalent forms of the backward (batch 1 is established as unmatched);
  - GPUs other than the A100 (the rule admits 8.0 and later, with the sm_80 code path);
  - any effect on whole models (no model of the suite has an attention backward);
  - its three latent fixes of round 1's forward matcher, shown by unit tests only.
- **c1:** bf16, forward and 16-bit-result 3-D convolutions; other 8.x GPUs; the compile-time cost in programs with many
  convolution shapes.
- **Both:** the A/A floor of the two gate nodes themselves; times at a free-running clock.
- **Transfer:** run v2's batches cover all 9 contract families of the v1 run, so the v1 run's held-out split is not an
  untouched test for run v2 (reported 2026-11-26).
