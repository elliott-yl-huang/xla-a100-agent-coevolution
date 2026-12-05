# Decision, r05/c1 (run v2, gate run 1)

```
Candidate: r05/c1  (v_r = v4 = e605e44b (run v2: v1 = openxla/xla@97b8433b plus round 1's fused attention forward,
           round 2's fused attention backward and round 4's int8 GEMM fold with its bound and guard); branch
           r05/c1-int8-requant-epilogue: 28babb5 and ff1db3a (a test file only); patch sha256 = 9da4ad1e...: 4 files,
           +354 -4 against v4)
Mechanism: int8 requantization stays in its producer. (A) CudnnFusedConvRewriter's FuseConvertToS8 also folds
           convert<s8>(clamp(-128, round-nearest-even(conv), 127)) and convert<s8>(round-nearest-even(conv)) into an
           s8-output cuDNN convolution; (B) GemmFusion's ShouldFuseUser also takes, as another input of an epilogue
           op, a convert of an effective parameter (a parameter, or a value computed outside the fusion) and a
           broadcast of one; gaps r05-g2 and r05-g3
M1 build/tests:   PASS   (build_and_tests/summary.json: gate build from the frozen commit ff1db3a, CPU job 3635644,
                          snapshot r05-c1-gate, plugin identical to the development snapshot r05-c1 (sha256
                          a0fd306d...); --nocache_test_results: gemm_fusion_test 120, triton_fusion_analysis_test 19,
                          triton_tiling_propagation_test 7, cudnn_simplify_padding_test 12,
                          cudnn_pad_for_convolutions_test 19; on the A100: cudnn_fused_conv_rewriter_test_a100 93, none
                          skipped)
M2 correctness:   PASS   (930 workloads: 62 training, 126 evaluation, 730 cumulative, 12 models; 0 new failures;
                          excluded and reported: 3 known failures of v4 and 1 that fails on v4 in this run as well)
M3 reach:         v2f_b2b2d_s8, v2f_b2b_gemm_s8 (2 families), 11 eval shapes  -> PASS
M4 gain:          speed G = 2.012 (95% CI 1.599-2.528, n = 11; reduced-protocol 0, lower-bound 0) vs v_r -> PASS;
                  capability 0 of 2 eval workloads newly pass -> FAIL;  M4 -> PASS
M5 hard limit:    worst vs v_r 0.872 (v2f_b2b_gemm_s8/2176x64x64x256x11x9/normal: 1.15 times faster), worst vs v1
                  0.397 (v2f_b2b2d_s8/55x14x14x64x64x128x12x9/normal: 2.52 times faster); flags 0  -> PASS
M6 review:        0 kernels reviewed (no model program changed); known regressions worsened: 0  -> PASS
Compile time:     candidate / v_r over the 15 changed workloads: compile process median 0.966 (0.258-1.292); XLA's own
                  compile median 0.909 (0.108-4.081). c1 tunes its new instructions afresh (2 per convolution pair,
                  1 per GEMM pair); v4's records had tuned 0 (convolutions) or 2-3 (GEMMs)   (reported, not gated)
Autotuning:       decision reuse (the patch changes autotuning: no)
Design re-score:  final stage S = 3.0 (G2, G5, G6 PLANNED -> PASS; G3 PLANNED -> FAIL as the plan is written; every
                  principle keeps its S5 score of 3): REJECT_DESIGN (proposal_final.json and its review). Read by
                  the design's rule, G3 is UNKNOWN, because one planned check never ran, and the scorer says
                  NEEDS_EVIDENCE (review/g3_by_rule/)
Decision:         REJECT
                  (G3 as the plan is written, section 1. Read by the design's rule, the outcome would be
                  NEEDS_EVIDENCE. Which reading applies is the user's decision.)
Not established:  see the list at the end
```

The version stays v4, and the branch `r05/c1-int8-requant-epilogue` is kept as evidence. Records:
- the gate: `gate.json` with `evaluate_gate.out` and `gate_collect.out`, `correctness.json`, `workloads.json`;
- per-workload figures: `gate_report_{vr,v1}_cand.jsonl`;
- the expert comparison: `expert_report.json`;
- the re-score: `proposal_final.json` and its review, `review/g3_by_rule/` (the other reading of G3), and
  `review/g3_g6_evidence.json` (a diagnostic that reads the gate's records only). The first re-score of this step
  missed the untested case of section 1 and is kept in `review/superseded_1/`;
- the strategy numbers: `../../strategy_numbers.json`.

**Timing taken:** 30 records (the 15 changed workloads, cold and warm), backend ncu, `ncu --clock-control base`, cold
caches primary.
- **Nodes:** two held gpu-a100-small nodes, v330-007 (shards 0, 3, 5 and 7) and v330-010 (shards 1, 2, 4 and 6).
- **Flags:** nothing was flagged, so nothing was re-measured.
- **A/A floor** (`versions/v1/timing_noise/timing_noise.json`, 2026-11-25, another gpu-a100-small node): 0 false M5
  flags in 12 comparisons. The largest deviation of an overall ratio from 1 was 0.42%, and of one ABBA half 0.64%.
- **Against the floor:** the smallest gain of a changed workload, 1.147 times, is far outside it. The best and the
  worst evaluation workloads were read call by call: both halves sit at one level, with no step between levels.

## 1. G3: the planned test matrix did not run as planned

This is the question for the user. Two of the plan's kept cases did not come out as planned. Both deviations are the
agent's, made in S6.

**First: a kept case that c1 fuses.**
- **What the plan says.** The S5 proposal's G3 plan lists `add(broadcast(exponential(param)))` and
  `add(broadcast(convert(reduce(...))))` as cases GemmFusion must keep outside the fusion. It adds: "Any kept case that
  changes or fused case that does not is a failure". The design (`c1_design.md` section 4) says the same: "(the
  convert's operand is no parameter)".
- **What c1 does.** GemmFusion presents every value the fusion cannot hold, here the reduction's result, as a
  parameter of the fusion. A convert of that value is therefore a convert of an effective parameter: section 1 B's
  rule, with the predicate the existing broadcast rule already uses.
  - The add and the convert join the GEMM fusion, and the reduction stays outside as an operand.
  - At v4 the add stays outside.
  - The fused form computes the same values.
- **How it happened.**
  - In S6, c1's first test run failed on exactly this case: `BroadcastsOfConvertsOfNonParametersAreNotFused`, 118 of
    119 tests passed.
  - The agent judged the test's expectation wrong and changed the test. This was build-fix attempt 1, commit ff1db3a:
    `ConvertsOfValuesComputedOutsideTheFusionAreFused` now asserts the fused form, and a new test keeps
    `convert(exponential(param))` outside.
  - The protocol (S6) sends a wrong design or test plan back to S5 as a revised proposal while the evaluation set is
    sealed. That was not done. The change was decided on training evidence only (a unit test), before the
    evaluation set was opened.
  - Ledger: `gate_finding`, 2026-12-03T05:58:09Z.
- **Reach: none in this gate.**
  - In the 7 changed GEMM programs, the only convert of a fusion input inside a GEMM fusion is the bias `convert(Arg_4)`
    of an entry parameter.
  - The other 915 workloads compile to v4's programs.
  - Source: `review/g3_g6_evidence.json`, `g3_scan`.

**Second: a kept case that never got a test.**
- The plan and the design (`c1_design.md`: "bounds other than -128 and 127") list as kept a convolution whose clamp has
  other bounds.
- No test has one: none of c1's tests, and none of the existing tests of `cudnn_fused_conv_rewriter_test` at ff1db3a.
  S6's list of added tests has none either.
- In the frozen source, FuseConvertToS8 matches the bounds as the constants -128 and 127 in both its patterns, so other
  bounds stay outside. That is read from the source; it was never run.
- This was found at this re-score. The first re-score missed it (`review/superseded_1/`).

**The planned cases that ran all hold at the gate.**
- Kept: `BroadcastsOfOtherUnaryOpsOfParametersAreNotFused`, `DontFuseToS8WithRoundNearestAfz` and
  `DontFuseToS8IfRoundHasMultipleUsers`, and S6's added `BroadcastsOfConvertsOfComputedValuesAreNotFused`.
- Fused: `Int8RequantizationWithConvertedBiasIsFusedInEpilogue`,
  `BroadcastsOfConvertedParametersAreFusedAsEpilogueInputs` and both `FuseToS8WithRoundNearestEven*` tests.
- The existing tests of both files pass.

**Two readings:**
- *As the plan is written:* G3 is FAIL. A hard-gate FAIL rejects whatever the measurements, so the decision is REJECT.
- *By the design's rule:*
  - The first deviation is acceptable. The code does what section 1 B says, and no type, effect or analysis
    incoherence is observed, which is what the rubric's G3 asks: the verifier accepts every test module, and the
    fusion-analysis and tiling-propagation tests pass.
  - The second is a planned check that has not run, and a test that has not run is never PASS.
  - G3 is therefore UNKNOWN, and the outcome is NEEDS_EVIDENCE.

**What could follow** (the user's decision):
1. Accept the REJECT and close round 5 with v4.
2. Accept the REJECT and build c2: c1's compiler change unchanged, with the design and test plan corrected.
   - The convert of a value computed outside the fusion would be listed as fused.
   - A test for other bounds would be added.
   - c2 would be reviewed again at S5 and gated on a new evaluation set.
   - The round allows 3 candidates; c2 would be its second.
3. Read G3 by the design's rule.
   - The missing check would have to run on the frozen candidate, as a post-freeze diagnostic.
   - The ruling would come after seeing these results. For that case PROTOCOL section 2 gives a repeated gate run on
     a new evaluation set: `gate_run2`, with c1's patch, snapshot, freeze and M1 records kept, and correctness on the
     cumulative and model suites reusable.
   - Whether section 2, which speaks of rule changes, covers a reading of a candidate's own plan is part of the same
     decision.

## 2. What c1 changes: the two requantizing pair families, and nothing else

- **The changed set.** 15 of the 930 workloads changed: 4 training and 11 evaluation, all in v2f_b2b2d_s8 (8) and
  v2f_b2b_gemm_s8 (7). The other 915 compile to v4's programs, including the 12 models and every cumulative workload
  (round 4's int8 GEMM families among them).
- **Why it is faster:**
  - **Convolution pairs.**
    - v4 runs each convolution as cuDNN's `int8x4` kernel with an f32 result (with `computeOffsetsKernel`), then XLA
      loop fusions requantize it: 6 or 7 kernels per call.
    - c1 makes each convolution an s8-output `__cudnn$convBiasActivationForward`. cuDNN runs it as one IMMA NHWC kernel
      (`sm80_xmma_fprop_implicit_gemm_i8i8_i8i32_f32_nhwckrsc_nhwc_..._tensor16x8x32`): 3 kernels per call, the two
      convolutions and a small bias convert.
  - **GEMM pairs.**
    - At v4 the second Triton GEMM stops after the scale and writes an f32 `[M, N1]`. A loop fusion then adds the
      converted s8 bias, applies ReLU, rounds, clamps and converts.
    - c1 keeps the whole requantization in that GEMM's epilogue, with an s8 result: 3 kernels become 2.
    - On 2176x64x64x256, v4 runs the first GEMM as a reduction, which c1 leaves as it is: 5 kernels become 4. That is
      why its gain is the smallest.
- **Memory.** XLA's buffer bytes fall to 0.27-0.71 times v4's (median 0.37).

**How to read the table:**
- Shapes are [N, H, W, C, K0, K1, s0, s1] for b2b2d_s8 (a 3x3 then a 1x1 convolution, each requantized by
  `sat8(rne(relu(2^-s * acc + b)))`) and [M, K0, N0, N1, s0, s1] for b2b_gemm_s8 (the same with two GEMMs).
- Times are cold medians at the base clock over both ABBA halves (`gate_report_vr_cand.jsonl`).
- The speed-ups are the evaluator's ratios.
- Kernels are per call. Memory is XLA's buffer bytes, candidate / v4.
- v1 and v4 compile every convolution pair to one program, so for those, the speed-up over v1 equals the speed-up over
  v4.

| Tier | Family | Shape | v4 (us) | c1 (us) | Speed-up vs v4 | vs v1 | Kernels | Memory |
|---|---|---|---|---|---|---|---|---|
| eval | b2b2d_s8 | 10x112x112x64x64x128x12x9 | 497.6 | 140.6 | 3.539 | 3.539 | 7 -> 3 | 0.36 |
| eval | b2b2d_s8 | 12x28x28x64x64x128x12x9 | 95.5 | 37.8 | 2.524 | 2.524 | 7 -> 3 | 0.37 |
| eval | b2b2d_s8 | 2x28x28x64x64x256x12x9 | 84.3 | 29.8 | 2.827 | 2.827 | 6 -> 3 | 0.29 |
| eval | b2b2d_s8 | 3x28x28x64x64x128x12x9 | 83.1 | 29.2 | 2.852 | 2.852 | 6 -> 3 | 0.38 |
| eval | b2b2d_s8 | 55x14x14x64x64x128x12x9 | 94.1 | 37.3 | 2.520 | 2.520 | 7 -> 3 | 0.37 |
| eval | b2b2d_s8 | 6x56x56x64x64x256x12x9 | 157.0 | 56.1 | 2.798 | 2.798 | 7 -> 3 | 0.27 |
| eval | b2b_gemm_s8 | 2176x64x64x256x11x9 | 48.3 | 42.1 | 1.147 | 2.597 | 5 -> 4 | 0.28 |
| eval | b2b_gemm_s8 | 2944x896x64x128x13x9 | 31.9 | 25.4 | 1.257 | 7.633 | 3 -> 2 | 0.71 |
| eval | b2b_gemm_s8 | 6528x128x64x128x11x9 | 28.4 | 19.0 | 1.490 | 11.444 | 3 -> 2 | 0.42 |
| eval | b2b_gemm_s8 | 6528x704x64x128x13x9 | 34.5 | 25.1 | 1.372 | 18.403 | 3 -> 2 | 0.67 |
| eval | b2b_gemm_s8 | 9984x320x64x128x12x9 | 35.5 | 24.3 | 1.463 | 15.022 | 3 -> 2 | 0.53 |
| train | b2b2d_s8 | 32x56x56x64x64x128x12x9 | 410.8 | 118.9 | 3.454 | 3.454 | 7 -> 3 | 0.36 |
| train | b2b2d_s8 | 32x56x56x64x64x256x12x9 | 522.8 | 148.2 | 3.528 | 3.528 | 7 -> 3 | 0.27 |
| train | b2b_gemm_s8 | 81920x576x64x128x12x9 | 155.3 | 102.4 | 1.516 | 43.456 | 3 -> 2 | 0.63 |
| train | b2b_gemm_s8 | 81920x576x64x256x12x9 | 235.1 | 132.1 | 1.780 | 42.310 | 3 -> 2 | 0.48 |

- **Evaluation shapes:** all 11 are faster than v4, 1.15 to 3.54 times: convolution pairs 2.52 to 3.54, GEMM pairs
  1.15 to 1.49.
- **Training shapes:** 1.52 to 3.53 times.
- **Over v1,** the GEMM pairs also carry round 4's int8 fold: 2.60 to 43.5 times.
- **Warm results** (reported, not gated) agree: 1.17 to 3.79 times over v4.

## 3. Hardware safety and the generated code (G6)

c1 adds no kernel code: cuDNN's kernels and XLA's existing Triton emitter do the work. The facts below are in
`review/g3_g6_evidence.json`.
- **Exact results.** The four motivating workloads, the training shapes above, pass the exact integer rule
  (0 mismatches) on v4 and c1, in S6 and at the gate. All 15 changed workloads are exact on v1, v4 and c1.
- **GEMM 1, the pair's second GEMM** (`gemm_fusion_dot_3`; the design counts from GEMM 0), on
  81920x576x64x128x12x9:
  - c1's PTX converts the s32 accumulators (`cvt.rn.f32.s32`), rounds them (`cvt.rni.f32.f32`) and narrows them
    (`cvt.rzi.s16.f32`). It then stores the packed s8 result with 128-bit stores (`st.global.v4.b32`).
  - The products run on `mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32`.
  - The fusion returns `s8[81920,128]`. v4's `f32[81920,128]` result and its loop fusion are gone.
- **Result types.** Every changed GEMM fusion returns s8. Every changed convolution is a cuDNN call with an s8 result.
- **Kernels.** No `int8x4` kernel is left in any changed workload.

## 4. M2: what was excluded

- **Known failures of v4** (`versions/v4/known_failures.json`):
  - `v2_gather_gemm_f16/8192x4096x4096x2048/scaled`;
  - `v2a_dec_f16/11x16x4x8x14892x32x0x0x22/normal`;
  - `v2b_bwd_f16/2x16x16x2048x192x0x0/normal`.
- **Failing on v4 in this run as well:** `v2f_b2b_grouped_f16/15x2048x1024x64x128/scaled`. This is round 5's gap
  r05-g1, the frontend's rounding order, found in triage. v1, v4 and c1 compile it to one program, and all three miss
  the bound by the same factor (max abs error 0.4685 against 0.4091, 1.145 times).
- c1 changes none of these programs.

## 5. The speed-up on the batch's expert-kernel workloads (the user's measure for run v2)

Batch 5 has 46 unit entries with 46 training workloads of kind normal (`expert_report.json`;
`rounds/r05/strategy_numbers.json`). c1 changes 4 of them.

- **Speed-up over v4:**
  - all 46: 1.079 (95% CI 1.009-1.178);
  - the 4 it changes: 2.395 (1.643-3.491), 1.52 to 3.53 each.
- **Speed-up over v1:**
  - all 44 with a v1 time: 1.256 (1.029-1.668);
  - the 4 it changes: 12.23 (3.49-42.88).
  - Why 44: the two v2f_sparse_s8s32 workloads have no v1 time in this gate. Round 4's fold changed them against v1,
    c1 does not change them, and so the gate did not time them.
- **Against their own expert kernels** (XLA time / expert time; the pairing session, a different session from the
  gate's, so indicative only):
  - all 32 units with a time of their own: 0.793 -> 0.711;
  - v2f_b2b2d_s8 (2 units): 2.443 -> 0.700. CUTLASS example 13's fused IMMA pair was 2-3 times faster than v4; c1 is
    now faster than both units;
  - v2f_b2b_gemm_s8 (2 units): 1.374 -> 0.837;
  - units where XLA beats its own expert: 24 -> 27;
  - fastest expert, 32 workloads: 0.857 -> 0.768.

## Harness, data tier and cost

- **This gate run:** all eight shards ended with rc 0; nothing was redone or moved.
  - M1's first CPU job (3635638) was refused in 5 s by the memory precheck on c303-006, before any step: nothing was
    recorded. It was resubmitted as 3635644 with that node excluded.
- **S6 harness mistakes** (the agent's step scripts; each recorded in the ledger, no change to c1, no build-fix attempt
  counted):
  - 263a: the build cap refused a 63 GB node;
  - 263c and 264a: `set -u` with tacc-apptainer's completion script;
  - 264b: Bazel's `run` refuses a sharded test;
  - 264c: the test launcher's environment hid CUDA's libraries, and the step reported rc 0.
- **Data tier:**
  - c1 was designed from round 5's training workloads, their pairing records and triage experiments.
  - Its evaluation set (`eval_sets/seed20266226.json`, offset 0, 126 workloads, sha256 2030e343...) was generated
    after the freeze.
  - During the gate, the agent read progress from rc and count files only.
- **Cost:**
  - 1 build-fix attempt (section 1) and 0 design revisions.
  - Development-queue CPU jobs:
    - 3633058, the S6 build: 6 min 13 s;
    - 3633175, attempt 1's test: 3 min 33 s;
    - 3633703, the related existing tests: 8 min 51 s;
    - 3635644, M1: 9 min 16 s;
    - 3635638 was refused in 5 s, and 3632494 was cancelled while still pending.
  - Node steps on the held A100 nodes:
    - the S6 check 263b: 3,949 s;
    - 262a: 3 h waiting for a snapshot that the refused node build never made;
    - the GPU test steps: about 14 min;
    - the eight gate shards: 56,793 s.
  - In all, about 20.1 node-hours: at most 61 SU at 3 SU per node-hour. The held nodes are charged whether busy or
    not.

## Not established

- **Other GPUs.** Both changes were measured on the A100 (compute capability 8.0) only. (A) keeps FuseConvertToS8's
  existing conditions. (B) changes a fusion rule that applies to every GPU XLA's Triton GEMMs run on.
- **The deviating case itself.** A convert of a value computed outside a GEMM fusion is now fused, but no workload of
  the suite has one. It is covered by one unit test only, and its speed on real programs is not measured.
- **Models.** No model of the suite has an int8 requantization; all 12 are unchanged.
- **Kept forms on real workloads.** Round-nearest-afz, other clamp bounds and a round with a second user stay on v4's
  path by design. The first and the third are unit-tested; other clamp bounds are not tested at all (section 1). None
  is measured on workloads.
- **The A/A floor of the gate nodes themselves:** it was measured on another gpu-a100-small node.
