# Decision, r04/c2 (run v2, gate run 1)

```
Candidate: r04/c2  (v_r = v3 = 4b036b3e (run v2: v1 = openxla/xla@97b8433b plus round 1's fused attention forward and
           round 2's fused attention backward); branch r04/c2-int8-fold-bound-guard: c1's commit 1e68605 and c2's
           27fe56f; patch sha256 = f61e2b0d1c26b2ad8c0c62cc316c01c4e9f04163ad1bb8efa9dbc721da2d705c: 8 files, +648 -4
           against v3)
Mechanism: c1's fold (on CUDA compute capability >= 8.0, XLA's ConvertOperandFolding pass with a GPU CanFold,
           IntegerDotConvertFolding, folds the widening converts of s8 operands into s32 dots: s8 x s8 -> s32, no dot
           algorithm, static shapes, contracting size <= 2^17 - 1), now only for dots with at least 2^24 multiply-adds
           (result elements, batch included, times K); plus a guard in ConvertTritonGemmConfig that widens the
           contraction tile of a dot whose two operands are 8-bit integers to at least 32; gaps r04-g1 and r04-g5
M1 build/tests:   PASS   (build_and_tests/summary.json: gate build from the frozen commit 27fe56f, job 3626329, snapshot
                          r04-c2-gate, plugin identical to the development snapshot r04-c2 (sha256 9b6e57c9...);
                          --nocache_test_results: integer_dot_convert_folding_test [ PASSED ] 15 tests,
                          convert_triton_gemm_config_test 11, convert_operand_folding_test 11,
                          dot_strength_reduction_test 52)
M2 correctness:   PASS   (742 workloads: 60 training, 90 evaluation, 90 validation (c1's evaluation set), 490
                          cumulative, 12 models; 0 new failures; excluded and reported: 2 known failures of v3 and 1
                          that fails on v3 in this run as well)
M3 reach:         v2e_gemm_s8, v2e_gemm_s8f16, v2e_gemm_s8s32 (3 families), 18 eval shapes  -> PASS. The evaluator
                  also lists v2d_depthwise2d_f16: one cumulative workload whose cached v1 and v3 compiles had timed out
                  on node c303-003; experiment x7 shows that c2 does not change it (section 4)
M4 gain:          speed G = 19.046 (95% CI 10.684-33.219, n = 18; reduced-protocol 0, lower-bound 0) vs v_r -> PASS;
                  capability 0 of 2 eval workloads newly pass -> FAIL;  M4 -> PASS
M5 hard limit:    worst vs v_r 0.544 (v2e_gemm_s8s32/32x672x800x1x0x0/normal, validation: 1.84 times faster), worst vs
                  v1 the same workload and ratio (v1 and v3 compile it to one program); flags 0  -> PASS
M6 review:        0 kernels reviewed (no model program changed); known regressions worsened: 0  -> PASS
Compile time:     candidate / v_r over the 38 changed int8 workloads: compile process median 1.27 (1.03-3.48; 3.1-9.9
                  s against 2.4-7.2 s); XLA's own compile median 3.96 (1.08-15.88; 0.59-3.71 s against 0.11-0.96 s):
                  each folded dot is a new instruction to the autotuner, tuned afresh   (reported, not gated)
Autotuning:       decision reuse (the patch changes autotuning: no)
Design re-score:  final stage S = 3.15 (G2, G3, G5, G6 PLANNED -> PASS; P6 3 -> 4); every hard gate PASS, every
                  P4-P8 >= 3; below the 3.3 bar, so the scorer says REVISE_DESIGN: documented for M7
                  (proposal_final.json and its review), as for v2 (3.25) and v3 (3.1)
Decision:         ELIGIBLE_FOR_HUMAN_REVIEW
Not established:  see the list at the end
```

This is not a merge. The user decides (M7). Until then the version stays v3, and the branch
`r04/c2-int8-fold-bound-guard` is kept. Records: `gate.json` with `evaluate_gate.out` and `gate_collect.out`;
`gate_report_{vr,v1}_cand.jsonl`; `expert_report.json`; `proposal_final.json` and `proposal_final.review.json`;
`review/x7_depthwise/` (a diagnostic, not a gate step); `moved_c303-003/moved.json`; `../../strategy_numbers_c2.json`.

Timing taken: 75 records, backend ncu, `ncu --clock-control base`, cold caches primary. Nodes: gpu-a100-small v330-014
(shards 0 and 5) and v330-010 (shard 1), gpu-a100 c306-002 (shards 2, 3 and 4). Nothing was flagged, so nothing was
re-measured. The A/A floor (`versions/v1/timing_noise/timing_noise.json`, 2026-11-25, another gpu-a100-small node): 0
false M5 flags in 12 comparisons; the largest deviation of an overall ratio from 1 is 0.42%, of one ABBA half 0.64%. The
smallest gain of a changed workload, 1.84 times, is far outside it.

## 1. What c2 changes: every int8 GEMM of at least 2^24 multiply-adds, and nothing else

- **The bound and the changed set agree exactly.** All 38 int8 workloads at or above 2^24 multiply-adds changed: 18
  evaluation, 5 training and 15 validation. The 3 below it, all validation shapes, compile to v3's programs. Apart from
  the depthwise record of section 4, every other workload compiles to v3's program: 703 of 742, the 12 models included.
- **Why it is faster.** v3 runs every widened int8 GEMM as a CUDA-core multiply and reduce (diagnosis section 1); c2 runs
  it on int8 tensor cores, as a Triton GEMM or a cuBLAS call. The requantizing family (s8) also loses its separate
  convert kernel on most shapes.
- **Memory.** XLA's buffer bytes go from 0.23 to 4.17 times v3's. The largest ratio is on a small shape (s8f16
  288x224x384: 0.33 MB to 1.36 MB); the largest growth is on s8s32 640x512x14176 (17.6 MB to 48.7 MB, split over K in
  four kernels).

Shapes are [M, N, K, layout bits (, requantization shift)]. Times are cold medians at the base clock over both ABBA
halves; the speed-up is the evaluator's ratio; kernels are per call; memory is XLA's buffer bytes, candidate / v3. v1
compiles every one of these to v3's program, so each speed-up is also over v1.

| Tier | Family | Shape | v3 (us) | c2 (us) | Speed-up | Kernels | Memory |
|---|---|---|---|---|---|---|---|
| eval | s8 | 1152x15968x6208x1x0x1x14 | 114565.1 | 1040.3 | 110.132 | 2 -> 2 | 1.00 |
| eval | s8 | 128x288x640x1x0x1x12 | 39.1 | 14.1 | 2.765 | 2 -> 2 | 1.98 |
| eval | s8 | 3488x2304x10208x1x0x1x14 | 78699.7 | 972.8 | 80.903 | 2 -> 1 | 0.68 |
| eval | s8 | 384x992x544x1x0x1x12 | 257.2 | 15.0 | 17.118 | 2 -> 1 | 0.43 |
| eval | s8 | 4224x5920x1120x1x0x1x13 | 19349.4 | 347.8 | 55.627 | 2 -> 1 | 0.27 |
| eval | s8 | 5856x320x416x1x0x1x12 | 922.6 | 33.5 | 27.536 | 2 -> 1 | 0.37 |
| eval | s8f16 | 128x1216x1024x1x0x1 | 109.6 | 18.9 | 5.803 | 1 -> 2 | 2.48 |
| eval | s8f16 | 2112x288x736x1x0x1 | 392.4 | 19.8 | 19.813 | 1 -> 1 | 1.00 |
| eval | s8f16 | 256x384x352x1x0x1 | 45.8 | 10.7 | 4.281 | 1 -> 1 | 1.00 |
| eval | s8f16 | 2816x224x10656x1x0x1 | 6614.1 | 129.8 | 50.966 | 1 -> 2 | 1.27 |
| eval | s8f16 | 288x224x384x1x0x1 | 31.6 | 13.7 | 2.306 | 1 -> 2 | 4.17 |
| eval | s8f16 | 32x2976x10816x1x0x1 | 982.0 | 48.1 | 20.396 | 1 -> 2 | 1.17 |
| eval | s8s32 | 2048x992x12864x1x0x0 | 26028.4 | 279.7 | 93.049 | 1 -> 1 | 1.09 |
| eval | s8s32 | 32x192x14592x1x0x0 | 86.7 | 21.1 | 4.105 | 1 -> 2 | 2.39 |
| eval | s8s32 | 3936x32x448x1x0x0 | 61.4 | 9.1 | 6.745 | 2 -> 1 | 0.98 |
| eval | s8s32 | 4992x1152x1376x1x0x0 | 4537.5 | 98.3 | 46.150 | 1 -> 1 | 1.13 |
| eval | s8s32 | 64x11456x4608x1x0x0 | 3086.6 | 60.9 | 50.713 | 1 -> 1 | 1.00 |
| eval | s8s32 | 64x14272x608x1x0x0 | 703.4 | 29.7 | 23.674 | 2 -> 1 | 0.99 |
| train | s8 | 32x8192x4096x1x0x1x14 | 771.0 | 42.5 | 18.151 | 2 -> 2 | 1.03 |
| train | s8 | 4096x4096x4096x1x0x1x14 | 50215.8 | 573.8 | 87.521 | 2 -> 1 | 0.43 |
| train | s8 | 512x512x8192x1x0x1x14 | 2154.9 | 48.2 | 44.744 | 2 -> 2 | 1.76 |
| train | s8f16 | 2048x4096x4096x1x0x1 | 25252.0 | 315.2 | 80.126 | 1 -> 1 | 1.00 |
| train | s8s32 | 4096x4096x4096x1x0x0 | 50261.5 | 652.3 | 77.058 | 1 -> 1 | 1.00 |

- **Evaluation shapes:** all 18 faster, 2.31 to 110.1 times.
- **Training shapes:** 18.2 to 87.5 times. c2's five training programs are identical to c1's (program sha256).
- **Validation shapes** (c1's evaluation set, opened at c1's gate): the 15 above the bound are 1.84 to 88.2 times faster
  (geomean 24.1); the 3 below it are v3's programs.

## 2. The bound: c1's M5 failure is gone, and two of c1's gains go with it

- **c1's M5 failure.** s8s32 32x192x864 (5.3 million multiply-adds) took 1.21 times v3's time under c1. In c2's gate it
  is a validation shape below the bound, compiled to v3's program: ratio 1 by identity.
- **What the bound gives up.** Two other validation shapes below it also keep v3's program: s8f16 64x480x320 (9.8
  million) and s8s32 32x576x704 (13.0 million). c1 made them 1.466 and 1.860 times faster in its gate, and experiment x5
  measured them unsplit at 3.07 and 2.52 times (0.326 and 0.397 of v3's time).
- **Where the bound sits.** The smallest folded shape of the gate is s8s32 32x672x800 (17.2 million, just above 2^24):
  1.84 times faster, M5's worst ratio. The smallest evaluation gain is s8f16 288x224x384 (24.8 million): 2.31 times.
- **Its basis** (triage_addendum_c2.md): v3's multiply and reduce costs about 4 us plus 1.5 us per million multiply-adds
  on these shapes, while the GEMM path takes 10 to 16 us at small sizes, split over K or not (x5). At 2^24 that predicts
  about 29 us for v3, a margin of about 1.8 over the GEMM. The bound is one size class, not a shape list.

## 3. The guard: the latent int8 bug that c1 exposed is closed (G6)

- **The bug** (v3's, in XLA's Triton GEMM; experiment x6): a Triton s8 x s8 -> s32 dot with block_k = 16 returns exactly
  twice the result on the A100. On v3, with block_k 16 forced at `xla_gpu_autotune_level` 1 and no cuBLAS fallback,
  16,777,196 of 16,777,216 elements of the direct s8 dot module came back doubled (the 20 zeros stay 0). The int8 MMA
  (`mma.sync.m16n8k32`) consumes K in steps of 32. Only the autotuner's numerics check, at level 4 or higher, kept such
  configurations out, and c1's fold makes every widened int8 GEMM reach them.
- **The guard.** `ConvertTritonGemmConfig` widens `block_k` below 32 to 32 when both dot operands are 8-bit integers.
  Every Triton GEMM configuration is converted into tiles there: autotuner candidates, the final compile, overrides and
  loaded autotune results. That this covers every path is read from source; the override path was run.
- **Evidence** (S6 node step 218, ledger g6_evidence; `s6_dev/g6_forced/`):
  - x6's failing runs were repeated on the c2 snapshot with block_k 16 forced, autotune level 1 and no cuBLAS fallback.
    The direct module and the widened 4096^3 s8 -> s32 training workload both pass the exact integer rule.
  - The forced program's dot carries the contraction tile 32.
  - Its PTX has 32 `mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32`, a 32-element K step, cp.async commit
    and wait groups, ldmatrix and bar.sync, and 32 `st.global.v4.b32` per thread, so each output element is stored once.
  - The four new `convert_triton_gemm_config_test` cases pass at the gate.
  - All 38 changed programs of the gate pass the exact integer oracle.
- **Upstream report:** nothing has been sent; that is the user's decision.

## 4. The one changed workload outside the int8 families: stale records from node c303-003

- **What the evaluator saw.** `v2d_depthwise2d_f16/44x14x14x512x3x3x1x1/normal` (cumulative suite, round 3's evaluation
  set) is "changed" (identity: `hlo::ENTRY`). Its v1 and v3 sides have no program, and M5 lists it under
  `no_claim_failed_side`.
- **Why.** Its v1 and v3 compile records, reused by every gate since round 3 (one compile per key), timed out at 1800 s
  on 2026-11-29 on node c303-003 (step 160_r03_c1_gate_s5, job 3618424). r03 c1's and r04 c1's candidate compiles of it
  timed out there too. Each stalled 2 s in, right after the `before_config_assignment` dump: in the autotuner, which runs
  cuDNN convolutions. c303-003 was found on 2026-11-30 to hang on certain GPU programs whatever compiler built them. c2's
  compile ran on v330-010: 30.3 s, and its check passed.
- **Experiment x7** (diagnostic, not a gate step; node step 221, v330-014): v3 and v1 compiled the workload afresh, with
  only `xla_dump_autotune_logs_to` added (53.9 s and 17.9 s). Both programs, one cuDNN convolution call each, have
  executables identical to c2's (`hlo::ENTRY` 79d99fe0...). Both checks pass with c2's error (0.4989 of the bound).
- **Reading.** c2 does not change this workload, and it is not a failure of v1 or v3. Round 3's report (S10) called it a
  known failure "on v1, v3 and c1 alike", and c1's decision repeated it. That was wrong, and it is recorded as a harness
  mistake (ledger, 2026-11-30T23:16:13Z).
- **Records moved, never deleted.** The four compile records, the only failed ones in the compile cache, are now in
  `artifacts/compile_moved_c303-003/` (`moved_c303-003/moved.json`), so the next gate compiles them afresh on a good
  node.
- **No outcome changes.** M3 passes with the three int8 families alone, as c1's did, and the workload has no timing claim.
- **c1's two M2 failures** (run-limit hits on c303-003: `v2d_depthwise2d_f16/6x28x28x96x3x3x1x1/normal` and
  `model/L3_25/h1`) pass on both sides in c2's gate, on v330 nodes, with programs identical to v3's.

## 5. The speed-up on the batch's expert-kernel workloads (the user's measure for run v2)

- Batch 4 has 46 unit entries with 46 training workloads of kind normal (`expert_report.json`;
  `rounds/r04/strategy_numbers_c2.json`). c2 changes 5 of them, with c1's programs; v1 and v3 compile all 5 to one
  program.
- **Speed-up over v3 (= over v1):** all 46: 1.541 (95% CI 1.100-2.264); the 5 it changes: 53.5 (29.8-82.4), 18.2 to
  87.5 each.
- **Against their own expert kernels** (pairing session; indicative, a different session from the gate's):
  - XLA time / expert time for the int8 families goes from 32.9 (s8, 3 units), 101.6 (s8f16) and 83.2 (s8s32) with v3
    to 0.795, 1.268 and 1.080 with c2;
  - all 32 units with a time of their own: 1.475 -> 0.792;
  - units where XLA beats its own expert: 19 -> 22;
  - fastest expert, 41 workloads: 1.414 -> 0.870.

## M2 details

Excluded and reported (MERGE_GATE section 1):
- known failures of v3 (`versions/v3/known_failures.json`, from round 1): `v2_gather_gemm_f16/8192x4096x4096x2048/scaled`
  and `v2a_dec_f16/11x16x4x8x14892x32x0x0x22/normal`;
- failing on v3 in this run as well, with no program c2 changes: `v2b_bwd_f16/2x16x16x2048x192x0x0/normal` (gap r02-g4,
  the frontend's f16 rounding of 1/sqrt(192)).

## Harness, data tier and cost

- **This gate run:** every gate step ended with rc 0; nothing was redone or moved inside it. Shards 0 to 2 waited about
  50 minutes for M1's records before they began. The harness mistake of section 4 concerns round 3's record, not this
  run.
- **Data tier:**
  - c2 was designed from round 4's training workloads, c1's gate records and c1's evaluation set (validation data since
    its opening, PROTOCOL section 2), and experiments x5 and x6.
  - Its own evaluation set (`eval_sets/seed20265227.json`, offset 1, 90 workloads, sha256 2f1db1b6...) was generated
    after the freeze. During the gate the agent read progress from rc and count files only.
- **Cost:**
  - 0 build-fix attempts and 0 design revisions.
  - Two development-queue CPU jobs: the S6 build 3626190 (4 min 52 s) and the gate build 3626329 (4 min 13 s, about 45
    min in the queue).
  - Node steps on the held A100 nodes (their wall times include waits inside the steps):
    - experiments x5 (5,444 s) and x6 (102 s);
    - the S6 check 218 (about 1 h, most of it waiting for the snapshot);
    - the six gate shards (39,420 s);
    - x7 (161 s).
  - In all, about 13.5 node-hours: at most 41 SU at 3 SU per node-hour. The held nodes are charged whether busy or not.

## Not established

- **Other GPUs.** The fold admits compute capability >= 8.0. It and the bound were measured on the A100 (8.0) only.
- **A better bound.** Two validation shapes between 5.3 and 16.8 million multiply-adds gain when folded but stay on v3's
  path. No rule was found that tells them apart from the 5.3-million loss (x5: the loss is the GEMM's fixed latency on
  few output tiles, split over K or not).
- **Every path through the guard.** That every path to code generation passes the guard is read from source; only the
  override path was run on the GPU. Autotune levels 1 to 3 with a real search were not run.
- **c1 against c2 beyond the bound.** On 4 of the 15 validation shapes above the bound, c2's program differs from c1's:
  s8f16 3136x32x1952, 2208x32x640 and 896x1664x6336, and s8s32 640x512x14176. Their times (each in its own gate session)
  are 23.5 against 23.7 us, 10.8 against 10.3, 112.5 against 130.9, and 153.8 against 191.6. Both candidates tuned these
  dots afresh. Whether the guard's widened configurations or autotuning noise made the difference is not established.
- **Unseen inputs:**
  - int8 dots with K > 2^17 - 1 stay unfolded by design, and the suite has none;
  - no model of the suite has an int8 dot (12 models, all unchanged).
- **c303-003.** Why the node stalls is not established: its kernel log has no Xid or NVRM line.
- **The A/A floor of the gate nodes themselves:** it was measured on another gpu-a100-small node.
