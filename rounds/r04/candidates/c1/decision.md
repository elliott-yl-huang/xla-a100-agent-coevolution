# Decision, r04/c1 (gate run 1)

```
Candidate: r04/c1  (v_r = v4 = f3d13caa018f870eee885ab8284d1e8a0fd6ca87, patch sha256 = be452c732db88721b217d169d32a35ce3dfa1416a4280d15028bbb33fe2ed943)
Mechanism: on compute capability 8.x, a grouped GEMM written as one f16/bf16 dot per group plus a concatenate (consecutive row slices of A, each group of B used once) becomes one batched dot of every row against every group, then slices and a concatenate; it fires only when XLA's GEMM cost model predicts the batched dot cheaper at the device's clock and at half of it; gap ids: r04-g2
M1 build/tests:   NEEDS_EVIDENCE   (5 of the plan's 6 gate steps pass, build_and_tests/summary.json; the 6th, gpu_compiler_test_a100 on an A100, was cancelled unstarted after M4 decided; it passed in S6 on the same commit, job 3632520. The evaluator prints PASS because it counts only the steps it has.)
M2 correctness:   PASS   (78 workloads, 0 new failures; excluded and reported: fam20/2x8x417x417x128/normal, v4's known failure, fails on all three sides)
M3 reach:         fam14, 5 of 6 eval shapes (9 changed workloads, 69 identical to v4)  -> PASS
M4 gain:          speed G = 1.218 (95% CI 0.820-1.655, n = 5; reduced-protocol 0, lower-bound 0) vs v_r -> FAIL;
                  capability 0 of 2 eval workloads newly pass -> FAIL;  M4 -> FAIL
M5 hard limit:    worst vs v_r 1.641 (fam14/520x5320x1x179x89x154x51x381x4/normal), worst vs v1 1.641 (same workload; v1 and v4 compile it to one program), flags 2 -> reproduced: pending (re-measurement job 3636047 queued, estimated start about 15 h after S8)
M6 review:        0 kernels to review (no model program changed); known regressions worsened: 0
Compile time:     candidate / v_r, median over the 9 changed workloads: 1.31 wall, 4.2 inside XLA   (reported, not gated; inside XLA the candidate autotunes its 2 new fusions, while v4 is fully seeded)
Autotuning:       decision reuse (the patch changes autotuning: no)
Design re-score:  final stage S = 2.75, REJECT_DESIGN (P2 and P7 lowered to 2; P7 is critical; all hard gates G0-G8 PASS)
Decision:         REJECT   (gate.json)
M7:               pending: the user confirms the REJECT and chooses what follows (end of this document)
Not established:  see the list at the end
```

**In one paragraph.** The rewrite is correct everywhere: 78 workloads pass the oracle and 69 programs are byte-identical to v4's. It fires exactly where the cost model predicted before the gate, on 5 of 6 evaluation shapes. It is fast on the three evaluation shapes with few rows per group (1.56× to 1.73×). But it gains nothing on 1208x280 (1.00×), and it makes 520x5320 1.64× *slower*. So the speed condition's confidence interval reaches down to 0.82, and M4 fails by the fixed rule.

The cause is visible in the gate's own records. The batched dot does G times the arithmetic, and the cost model prices it as a Triton GEMM with the broadcast fused in. At 520x5320 (G = 7, K = 5320), XLA's autotuner instead sent it to cuBLASLt, which cannot fuse the broadcast, so XLA writes a 7-fold copy of A first. The model's estimate of the batched dot was also 50% to 97% low on every evaluation shape with ≥ 859 rows.

Timing taken: 16 records, ncu backend, `ncu --clock-control base`, cold caches primary, warm also recorded, gpu-a100-small node v330-022 (A100-PCIE-40GB), as r01's gate. **A/A noise floor of v1 at this setting** (`versions/v1/timing_noise/timing_noise.json`): 0 false M5 flags in 12 comparisons; the largest deviation of an overall ratio from 1 is 0.42%, of one ABBA half 0.64%. In this gate the two halves' speed-ups of every changed workload agree within 0.022 (2120x1000: 2.351 and 2.329).

## Records

- **Freeze:** `freeze.json`, 2026-12-02T16:19:23Z.
  - Candidate commit `fa3eb73` on branch `r04/c1-grouped-dot-rewriter`, cut from v4, three commits: the pass; design revision 1 (the one-row form the pre-SPMD simplifier produces); a test-only fix.
  - Patch `c1.patch`: 6 files, 1422 insertions, 0 deletions. That is the pass (`grouped_dot_rewriter.{h,cc}`, 641 lines), 32 unit tests (711 lines), its registration in `gpu_compiler.cc` before the simplification pipeline, and build rules.
  - Build-fix attempts 1 of 3 (a test module named an instruction `s8`); design revisions 1 of 1.
- **Gate snapshot `r04-c1-gate`**, built from the frozen commit after the freeze (job 3633681, 115 s). Its plugin has the sha256 of the development snapshot `r04-c1-r1` (`81603906...`).
- **Evaluation set:** `../../eval_sets/seed20265124.json`, seed 20265124, 6 fam04 and 6 fam14 shapes, sha256 `f88ca4ed...`, opened at 16:20:48Z, after the freeze.
- **Pre-gate prediction:** ledger `model_prediction`, 17:01Z, before any gate result. It predicted which fam14 evaluation shapes fire and which are refused; all 6 came out as predicted.
- **Gate evaluator:** `gate.json`. Inputs: `workloads.json`, `correctness.json`, `timing/`, collected from `runs/` by `gate_collect.py` (78 workloads, 9 changed, 0 missing), and `build_and_tests/`.
- **Gate jobs**, three sides (v1, v_r = v4, candidate), autotune decisions reused from v4:
  - 3633681 (development: build and 4 unit-test targets, M1 part a);
  - 3632542 (gpu-a100-small, v330-011: check of the 67 workloads outside fam14);
  - 3633684 (gpu-a100-small, v330-022: check and timing of the 11 fam14 workloads);
  - 3633683 (M1 part b, cancelled unstarted);
  - 3636047 (M5 re-measurement, queued).
- **Design:** `proposal_final.json`, `proposal_final.review.json`. Integrity: `integrity_final.md`.

## M1

The plan's gate steps, after the freeze (`build_and_tests/summary.json`):
- **Build** of the frozen commit, 115.3 s, exit 0.
- **`//xla/backends/gpu/transforms:grouped_dot_rewriter_test`**, the 32 new unit tests (positive, negative, two-clock decision, HloEvaluator semantics with non-finite inputs), `--nocache_test_results`, PASSED.
  - Every test module is a `VerifiedHloModule`, whose destructor runs the HLO verifier (`xla/hlo/testlib/verified_hlo_module.h:49` at v4). So the plan's "verifier after every positive case" holds.
- **The existing targets the plan names:** `ragged_dot_rewriter_test`, `gpu_dot_fusion_cost_model_test` and `triton_configs_test` PASSED, not cached.
- **`//xla/service/gpu:gpu_compiler_test_a100` was not run at the gate.**
  - Its job (3633683, gpu-a100-dev) waited at Priority from 23:03Z until M4 had decided REJECT, and I cancelled it then (ledger `job_cancelled`).
  - It passed in S6 on the same commit (job 3632520, 85.9 s, not cached), but S6 steps are never gated. So M1 is NEEDS_EVIDENCE, which does not change the outcome.

## M2 and the identity check

| Group | Workloads | Oracle, v1, v_r and candidate | Program against v4 |
|---|---|---|---|
| fam14, evaluation shapes | 6 | pass on all sides | changed in 5; 3944x1264 identical (refused) |
| fam14, training shapes | 5 (4 normal, 1 scaled) | pass on all sides | changed in 4; 1928x728 (G = 6) identical (refused) |
| fam04, training and evaluation | 11 | pass on all sides | identical in all 11 |
| fam01, fam11, fam17 | 33 | pass on all sides | identical in all 33 |
| fam20 | 11 | 10 pass on all sides; 1 fails on all three | identical in all 11 |
| Model suite | 12 | pass on all sides | identical in all 12 |

- **Numerics:** error against the float64 oracle, as a share of the contract's bound, is equal to v4's on 10 of the 11 fam14 workloads (0.36 to 0.50). At 520x5320 it is 0.3178 against 0.3133.
- **The rule fired only where designed:** the 67 programs outside fam14 are byte-identical to v4's, in S6 and at the gate. The candidate tuned nothing outside fam14 (`autotune_tuned_here` 0); within fam14 it tuned only its 2 new fusions on each changed workload.
- **fam20/2x8x417x417x128/normal** fails the oracle with v1, v4 and the candidate (ratio 1.3198). This is v4's registered known failure, excluded from M2 by the gate's written rule and reported here.

## M3

9 changed workloads, all in fam14: 5 of the 6 evaluation shapes and 4 training workloads. M3 needs 5 changed evaluation shapes, and fam14 gives exactly 5. The refusal of 3944x1264 (G = 3, refused at the half clock) was predicted before the gate.

## M4: evaluation shapes (cold, three sides in the same ABBA runs, job 3633684)

| Shape (N x K x group rows) | G | Rows S | v4 µs | Candidate µs | Speed-up (ABBA halves) | Warm | Model's speed-up |
|---|---|---|---|---|---|---|---|
| 1208 x 280 x 18,313,5,666,8 | 5 | 1010 | 73.17 | 73.14 | 1.000 (1.002, 0.998) | 0.959 | 2.10 |
| 264 x 224 x 3,69,538 | 3 | 610 | 31.33 | 19.20 | 1.632 (1.634, 1.623) | 1.570 | 2.71 |
| 264 x 232 x 556,7,2,496,17,6,156 | 7 | 1240 | 70.42 | 40.70 | 1.730 (1.725, 1.735) | 1.681 | 4.42 |
| 520 x 5320 x 1,179,89,154,51,381,4 | 7 | 859 | 317.22 | 520.64 | **0.609** (0.611, 0.608) | 0.596 | 1.05 |
| 7192 x 360 x 1,3 | 2 | 4 | 37.04 | 23.79 | 1.557 (1.558, 1.554) | 1.437 | 1.64 |
| 3944 x 1264 x 5,1,469 (refused) | 3 | 475 | 203.82 | 203.82 | 1.000 (one program) | 1.000 | refused |

- **Speed condition:** geometric mean 1.218 over the 5 changed shapes. The bootstrap over workloads gives a 95% interval of 0.820 to 1.655. M4 needs at least 1.02 and an interval above 1.0, so it fails.
- **Capability condition:** 0 of 2. v4 already passes every fam14 shape, so this fails as expected.
- **Outcome:** M4 fails with n = 5 measured, so by MERGE_GATE §1 and §7 the outcome is REJECT.
- **Against v1:** v1 and v4 compile every fam14 shape to the same program (aliases in the timing records), so the ratios are the same.
- **Without 520x5320** the other four would give a geometric mean of 1.45. That is not the rule: M4 judges every changed evaluation shape.

Training shapes, timed again in the gate. They were seen during design, so they do not count for M4:

| Shape | v4 µs | Candidate µs | Speed-up (halves) | Warm | S6 dev timing | H2 (S4) |
|---|---|---|---|---|---|---|
| 2120 x 1000 x 1,5,1,25 | 104.45 | 44.67 | 2.338 (2.351, 2.329) | 2.061 | 2.33 | 2.34 |
| 528 x 2000 x 1,2,8,36 | 137.87 | 36.78 | 3.748 (3.747, 3.750) | 3.120 | 3.78 | 3.80 |
| 752 x 400 x 2,459 | 36.51 | 30.66 | 1.191 (1.193, 1.191) | 1.175 | 1.17 | 1.18 |
| 1928 x 728 x … (G = 6, refused) | 173.34 | 173.34 | 1.000 (one program) | 1.000 | 1.00 | — |

The training results reproduce S6 and H2 within 1%. The design was built and checked on these shapes. The failure appears only on shapes it had not seen.

## Why 520x5320 is slower, and why 1208x280 gains nothing (from the gate's records)

**Kernels at 520x5320** (ncu, `runs/fam14__520x5320…/t_cold_a_*.csv`, medians of 10 calls):

| Side | Kernels | Time |
|---|---|---|
| v4 | 22: four cuBLAS GEMMs, three Triton GEMMs, ten pad fusions, reduces, a concatenate | 317.2 µs |
| Candidate | `fusion_2` 91.9 µs, grid 62843 | 520.6 µs |
| | a cuBLAS `cutlass_80_tensorop_f16_s1688gemm` kernel, grid (28, 2, 7), 407.5 µs | |
| | `wrapped_slice` 13.6 µs | |
| | `loop_concatenate_fusion` 6.8 µs | |

**What the candidate's optimized HLO shows** (`artifacts/compile/707fd7fa…/program/optimized_hlo.txt` on the cluster):
- `fusion.2` writes `broadcast(A)` as an f16[7,864,5320] buffer, about 64 MB. A's 859 rows are padded to 864.
- The batched dot is a `custom-call` to `__cublas$lt$matmul`.
- So the autotuner chose cuBLASLt over the Triton GEMM fusion for this dot. Its new cache entry is a cuBLASLt algorithm with backend version 12.9.0 (decoded with `protoc --decode_raw`).
- cuBLAS cannot fuse a broadcast prologue, so the G-fold copy of A is materialized. Its cost (92 µs) is in no estimate of the pass.

**The arithmetic.** The batched dot computes 7 × 859 × 520 × 5320 × 2 = 33.3 GFLOP; the per-group dots compute 4.75. The pass's cost model predicted the batched dot at 254.0 µs, as a Triton GEMM with the broadcast fused. The broadcast plus the GEMM took 499.4 µs (+97%). v4's per-group program was predicted at 265.6 µs and took 317.2.

**The model's error on the other shapes.** Every other changed program has the designed 2 kernels: a Triton `gemm_fusion_dot` with the broadcast fused, plus a concatenate fusion. Even so, the batched GEMM kernel ran well above its estimate on shapes with many rows:

| Shape | GEMM kernel | Estimate | Over |
|---|---|---|---|
| 1208x280 (S = 1010) | 64.2 µs | 37.0 µs | +74% |
| 264x232 (S = 1240) | 34.4 µs | 22.9 µs | +50% |

The concatenate fusion (6 to 9 µs) is not priced at all.

At 1208x280 the batched kernel alone (5× the arithmetic) costs as much as v4's whole program. The S5 design knew the model's error on H2 (−28% to +48%). Its guard, the second estimate at half the clock, protects against a slower matrix unit. It does not protect against an underestimated GEMM or a different kernel choice.

**What the pre-gate prediction said** (ledger `model_prediction`, written before any gate result):
- 520x5320 fires on a modelled margin of 4.4% (7.9% at the half clock), "so a measured slowdown there is possible".
- The other fired evaluation shapes have margins of 1.6× to 4.4×.

The risk was named but not mitigated: the candidate was already frozen.

## M5

Two flags, one workload: 520x5320 against v4 and against v1 (one program on those two sides), both 1.641.
- The slowdown appears in both ABBA halves (1.636 and 1.645), cold and warm (1.678).
- The re-measurement MERGE_GATE §3 requires (fresh ABBA run, same programs, same backend and clock control) is job 3636047, queued on gpu-a100-small. Its estimated start was about 15 hours after S8, so M5 is NEEDS_EVIDENCE here.
- The outcome does not depend on it: M4 already rejects.
- I left the job queued so that the record is completed. It costs about 10 minutes of one node, and you can cancel it.

No other workload is flagged:
- 1208x280 is 1.043 slower warm (below the 1.05 limit).
- The 69 unchanged workloads keep their v4 ratios (MERGE_GATE §5).

## M6

Nothing to review: no model program changed. The fam14 kernels have no one-to-one counterpart in v4, since G GEMMs become one. `known_regressions.json` entries: none worsened. None is in fam14, and their programs are identical to v4's.

## Costs that the gate does not judge

- **Compile time.** Median candidate ÷ v4 over the 9 changed workloads:

  | Measure | Median | Range | Candidate absolute |
  |---|---|---|---|
  | Harness wall time | 1.31 | 0.89 to 1.41 | — |
  | Inside XLA | 4.2 | 0.98 to 5.8 | 1.8 to 7.5 s |

  The inside-XLA ratio mostly measures the candidate autotuning its 2 new fusions (`autotune_tuned_here` 2), while v4 ran fully seeded from its own cache. Under a cold cache both sides would tune.
- **Device memory:**
  - F is a temporary of G·S·N elements (design §10).
  - Where the autotuner picks cuBLAS, XLA also materializes the G·S·K broadcast of A, 64 MB at 520x5320. The design did not foresee this.
- **Code:** +1422/−0 in 6 files, 641 of them the pass. No new option, opcode or fusion kind.

## Design re-score (`proposal_final.json`, `proposal_final.review.json`)

Final stage S = 2.75, **REJECT_DESIGN**: P7, a critical principle, is below 3, and the weighted score is below 2.8. All hard gates pass. G2, G3, G5 and G6 were planned at S5 and have now run. The scores are my own; no independent review took place before M7.

| Principle | S5 | Final | Why |
|---|---|---|---|
| P2 performance-transparent | 3 | **2** | The estimate of the batched GEMM was 50% to 97% low on the three evaluation shapes with S ≥ 859; the consequential choice (Triton with the broadcast fused, or cuBLASLt with it materialized) is made after the pass, by the autotuner, out of the pass's sight; the estimates are only at VLOG(1) |
| P7 analysis-consistent | 3 | **2** | The consumers audit says GEMM fusion and the autotuner leave "no residual difference" (the dot becomes a Triton GEMM with the broadcast fused), generalised from 5 training shapes; the decision assumes that lowering; at 520x5320 the autotuner chose cuBLASLt and the broadcast was materialized. The differential regression held (69 programs identical) and every consumer handled the HLO correctly, so the defect is in the decision's model of its consumers, not in semantics |
| P6 test-gated | 3 | 3 | Every planned test ran except the gate's GPU test (cancelled after M4); the verifier now runs after every positive case. Not 4: no independent inspection, and the plan's decision tests covered training shapes only |
| P8 hardware-grounded | 3 | 3 | Capability gate held (cc 7.0, 9.0, ROCm refused), no new instructions; the two-clock guard covered a slower matrix unit, not a different kernel choice (counted under P2, P7) |
| P1, P3, P4, P5 | 3 | 3 | unchanged; P5 notes the unforeseen materialized broadcast |

## Expert comparison: training shapes only, reported, never gated

Time ÷ the CUTLASS grouped-GEMM expert (E1, sm_80), from the round's pairing session (`../../pairing/pairing_table.json`). The candidate rows divide the gate's candidate time by the pairing session's expert time, which comes from another session, so they are indicative. The gate's v4 times are 1.2% to 4.7% above the pairing session's on the same shapes.

| | 2120x1000 | 528x2000 | 752x400 | 1928x728 (refused) |
|---|---|---|---|---|
| XLA v4 ÷ expert (pairing) | 2.82 | 2.34 | 1.43 | 2.85 |
| With c1, ÷ expert | 1.25 | 0.63 | 1.26 | 2.93 (unchanged program) |

On 528x2000 the candidate is faster than the expert (36.8 µs against 58.3 µs). On the G = 6 training shape the rule refuses, and the gap to the expert (2.85×, its largest) is untouched. The expert runs one kernel on every shape and does no extra arithmetic, which is what this candidate does not do.

For the evaluation shapes: not established (the gate does not run the expert).

## Not established

- **Whether the M5 flag reproduces** (job 3636047 pending). It cannot change the outcome.
- **Why the autotuner chose cuBLASLt at 520x5320.** The cache entry records the choice, not the Triton candidates' times. A hypothesis, not tested: the Triton fusion's measured time includes the broadcast prologue's loads of A, while the cuBLAS option's does not include the separate broadcast fusion. That would bias the comparison toward cuBLAS for a fusion with a broadcast prologue.
- **Whether the cuBLAS choice repeats in another compile.** The candidate's 2 new fusions were tuned once (MEASUREMENT §9: one compile is one sample; rule 5 applies only to `changes_autotuning` candidates).
- **The GPU test at the gate** (cancelled). It passed in S6 on the same commit.
- **The fam14 shapes outside this suite:** bf16, B in [G, N, K] layout and permuted groups ran only in unit tests.
- **Timing at a free-running clock.** All times are at the A100's base clock, on an A100-PCIE-40GB.

## What M7 asks of the user

1. **Confirm the REJECT.** v4 stays the version. Branch `r04/c1-grouped-dot-rewriter`, the snapshots and every record stay as evidence.
2. **Choose what follows.** The round allows 2 more candidates, each with its own design review and a new evaluation set (PROTOCOL §2: the opened set is now validation data). The options are in my report.

## M7 (added 2026-12-03 after the user's answer; nothing above is changed)

- **The user's answer, 2026-12-03 18:35Z:** "reconnected, confirm REJECT and close r04" (`../../ledger.jsonl`, `user_decision`).
- **Decision: REJECT, confirmed.** c1 is not merged and the version stays **v4** (`f3d13caa018f`). Branch `r04/c1-grouped-dot-rewriter` (commit `fa3eb73`), snapshot `r04-c1-gate` and every record here stay as evidence.
- **No c2.** Round r04 closes with no accepted candidate, using 1 of its 3 candidates.
- **M5 re-measurement cancelled.** Job 3636047 was cancelled at 18:35Z without ever starting. No decision depends on it any more, and it would have taken a gpu-a100-small slot. M5 stays NEEDS_EVIDENCE: the 0.609× at 520x5320 rests on the gate's two ABBA halves (0.611, 0.608) and the warm run (0.596), not on a fresh re-measurement.
