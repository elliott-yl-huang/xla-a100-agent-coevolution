# Decision, r02/c1 (gate run 1)

```
Candidate: r02/c1  (v_r = v2 = 5ece36e69fb9c0ecd7afe2065d5ffdd567c113a0, patch sha256 = be431b281c0311bb250bfbcb58e4f6138955c5cd119c1b21740ca02d78ca9803)
Mechanism: on sm_80+, an F32 convolution whose operands are provably exact in TF32 (converts from F16 through value-preserving ops) is lowered from HIGHEST to HIGH, so cuDNN may use TF32 tensor cores, and those convolutions get NHWC; gap ids: r02-g1
M1 build/tests:   PASS   (build_and_tests/summary.json: build and 4 test targets after the freeze, executed, not cached)
M2 correctness:   PASS   (45 workloads, 0 new failures; excluded and reported: fam20/2x8x417x417x128/normal, v2's known failure, fails on all three sides)
M3 reach:         fam01, fam17, fam20, 6 eval shapes  -> PASS   (confirmed under rule 5: fam17 only; see M3)
M4 gain:          speed G = 2.168 (95% CI 1.514-3.044, n = 6; reduced-protocol 0, lower-bound 0) vs v_r -> PASS;
                  capability 0 of 2 eval workloads newly pass -> FAIL;  M4 -> PASS
M5 hard limit:    worst vs v_r 1.028 (fam01/8102x184x3000/normal), worst vs v1 1.003 (model/L3_45/h0), flags 0 -> reproduced 0
M6 review:        4 to review: 4 explained (autotune choices; L3_29 by the controlled sweep) -> PASS; known regressions worsened: 0
Compile time:     candidate / v_r, median over the 27 changed workloads: 1.00   (reported, not gated; fam17 0.99)
Autotuning:       fresh for every side (the patch changes autotuning: yes)
Design re-score:  final stage S = 3.25, REVISE_DESIGN (below the 3.3 bar; every P4-P8 >= 3; all hard gates G0-G8 PASS)
Decision:         ELIGIBLE_FOR_HUMAN_REVIEW   (gate_m6_review.json; gate.json is the evaluation before the M6 review)
M7:               approved by the user on 2026-11-29T02:40Z ("Approve c1 as v3, start batch 3"); integrated as v3 (S9)
Not established:  see the list at the end
```

**Finalized on 2026-11-29 at S9.** The copy that stood at S8 was the draft written before the M6 sweep finished (it said "NEEDS_EVIDENCE until M6 is settled"); the finishing edit was not saved, and the agent noticed only at S9 (ledger `correction`). The user decided M7 on the agent's report in the conversation, which gave the final evaluation (`gate_m6_review.json`, ELIGIBLE_FOR_HUMAN_REVIEW). The changes from the draft are the M6 result, the L3_29 and L3_10 rows, and the lines marked S9.

Timing taken: 46 records, backend ncu, `ncu --clock-control base`, cold caches primary, warm also recorded where the protocol asks. A/A noise floor of v1 at this setting (`versions/v1/timing_noise/timing_noise.json`): 0 false M5 flags in 12 comparisons; the largest deviation of an overall ratio from 1 is 0.42%, of one ABBA half 0.64%. In this gate the two halves' medians of every side agree within 0.41%.

## Records

- Freeze: `freeze.json`, 2026-11-28T08:36:53Z. Candidate commit `b2ac9ff59786eb179c93b8db2ea3e3ce595e8404` on branch `r02/c1-conv-tf32-exact`, cut from v2. Patch `c1.patch`, 8 files, 599 insertions, 0 deletions: the pass (`conv_tf32_exact_precision.{h,cc}`), one condition in `layout_assignment.cc`, its registration in `nvptx_compiler.cc`, build rules, and 13 new tests in two test files. Build-fix attempts 0, design revisions 0.
- Gate snapshot `r02-c1-gate`, built from the frozen commit after the freeze (job 3619775). Its plugin has the sha256 of the development snapshot (`841663f8...`).
- Evaluation set: `../../eval_sets/seed20263124.json`, seed 20263124, 6 fam17 shapes, sha256 `30b4db5c...`, opened at 08:37:51Z, after the freeze.
- Gate evaluator: `gate.json`. Inputs: `workloads.json`, `correctness.json`, `timing/`, collected from `runs_gate/` (symlinks: checks and identity from `runs/`, timing from `runs/`, `runs_t/`, `runs_t2/`; the timed programs are the gate's, by program sha256 of every side, 0 mismatches).
- Gate jobs on `gpu-a100-small`, three sides (v1, v_r = v2, candidate), `--fresh-autotune`: 3619778 (fam17 training, check and timing), 3619779 (fam17 evaluation, check and timing), 3619780 (fam01 and fam20, check), 3619781 (models, check). Rule-5 repeat compiles: 3619864, 3619865 (`runs_confirm2/`). Timing of the changed workloads outside fam17: 3619866, 3619867, 3619952. Repeatability: 3619897.
- Design: `proposal_final.json`, `proposal_final.review.json`, `integrity_final.md`. Evidence added at S7: `conv_hlo_gate.txt`, `kernels_gate.json`, `memory_fam17.json`, `m6_conv_algos.json`, `repeat_runs.json`.

## M1

Build of the frozen commit, exit 0 in 112 s. The four test targets of the test plan (`conv_tf32_exact_precision_test`, `layout_assignment_test`, `conv_rewriter_test`, `conv_canonicalizer_test`) ran after the freeze with `--nocache_test_results`, each as the first capped step of its own job (the memory precheck refused a second step on the same node), and all executed and passed.

## M2 and the identity check

| Group | Workloads | Oracle, v1, v_r and candidate | Program against v_r (fresh compiles) |
|---|---|---|---|
| fam17, evaluation shapes | 6 | pass on all sides | changed in all 6 |
| fam17, training shapes | 5 (4 normal, 1 scaled) | pass on all sides | changed in all 5 |
| fam01 | 11 | pass on all sides | changed in 4 (autotuner choices) |
| fam20 | 11 | 10 pass on all sides; 1 fails on all three | changed in 5 (autotuner choices) |
| Model suite | 12 | pass on all sides | changed in 7 (autotuner choices) |

- **Numerics of the changed fam17 programs:** relative Frobenius error 7.3e-7 to 8.2e-6 against the float64 oracle (v2: 1.6e-7 to 5.5e-7; tolerance 1e-4). The products are exact in TF32; the error grows because tensor-core accumulation is not IEEE round-to-nearest f32 and the summation order differs. The worst is 12 times below the tolerance.
- **The rule fired only where designed.** All 187 convolutions of the 12 candidate model programs keep `operand_precision={highest,highest}` and v2's `dim_labels` in every compile (`m6_conv_algos.json`). In development, with decision reuse, all 34 programs outside fam17 were byte-identical to v2's.
- **fam20/2x8x417x417x128/normal** fails the oracle with v1, v2 and the candidate: v2's registered known failure (from r01). Excluded from M2 by the gate's written rule, reported here.

## M3

The evaluator counts 27 changed workloads in 3 families. Under rule 5 of MEASUREMENT §9 (a difference from fresh autotuning counts only if a second pair of independent fresh compiles repeats it), the confirmed reach is **fam17 only**:

- fam17: 11 of 11 differ again in the repeat pair, by the designed change (HIGH precision, NHWC, TF32 kernels).
- fam01 and fam20: 8 of 9 do not repeat (in the repeat pair the candidate's program equals v2's). fam01/4096^3 differs again, but the candidate's first program equals v2's second: both draw from the same set of autotuner choices.
- Models: 6 of 7 differ again, but v2's own two fresh compiles also differ from each other on all 6, so rule 5 cannot separate these; the convolution check above excludes the rule as their cause.

M3 needs 5 changed evaluation shapes; fam17 gives 6 of 6. The family count (3, of which 1 confirmed) is not needed for M3 to pass.

## M4: evaluation shapes (cold, three sides in the same ABBA runs, job 3619779)

| Shape N x H x W x C x K x R | v2 µs | Candidate µs | Speed-up (ABBA halves) | Warm | vs v1 |
|---|---|---|---|---|---|
| 1 x 9 x 9 x 136 x 328 x 3 | 88.8 | 67.6 | 1.315 (1.314, 1.316) | 1.338 | 1.314 |
| 2 x 14 x 14 x 216 x 40 x 5 | 300.2 | 78.3 | 3.833 (3.834, 3.832) | 4.016 | 3.831 |
| 3 x 39 x 39 x 248 x 88 x 3 | 238.0 | 111.7 | 2.130 (2.131, 2.129) | 2.222 | 2.130 |
| 7 x 51 x 51 x 312 x 256 x 3 | 1902.5 | 579.9 | 3.280 (3.275, 3.286) | 3.256 | 3.280 |
| 6 x 197 x 197 x 96 x 16 x 3 | 924.9 | 787.0 | 1.175 (1.175, 1.175) | 1.166 | 1.175 |
| 3 x 242 x 242 x 120 x 104 x 3 | 2971.6 | 1183.6 | 2.511 (2.510, 2.511) | 2.489 | 2.511 |

- **Speed condition:** geometric mean 2.168; bootstrap over workloads (10,000 resamples) 95% interval 1.514 to 3.044. Needed: at least 1.02 and an interval above 1.0. Pass.
- **Capability condition:** 0 of 2. Fail, as expected: the candidate adds no capability. M4 passes through the speed condition.
- **Against v1, G(v):** 2.17 on the evaluation shapes (the ratios against v1 equal those against v2 within 0.2%).
- **What sets the size of the gain:** the share of the call that is convolution arithmetic. Every shape now runs one TF32 tensor-core implicit-GEMM kernel (`kernels_gate.json`); where v2's FP32 kernel dominated (2x14^2, 7x51^2, 3x242^2) the gain is 2.5 to 3.8 x, where the channel product is small (6x197^2: C x K = 1536) it is 1.18 x.

Training shapes, timed again in the gate (job 3619778; seen during design, they do not count for M4):

| Shape | v2 µs | Candidate µs | Speed-up (ABBA halves) | Warm | Development (X5) |
|---|---|---|---|---|---|
| 1 x 32 x 32 x 32 x 32 x 3 | 43.5 | 42.5 | 1.024 (1.023, 1.025) | 1.017 | 1.02 |
| 1 x 131 x 131 x 24 x 56 x 3 | 75.9 | 60.7 | 1.251 (1.253, 1.249) | 1.270 | 1.25 |
| 1 x 154 x 154 x 40 x 16 x 5 | 324.4 | 112.6 | 2.881 (2.880, 2.883) | 3.218 | 2.86 |
| 30 x 11 x 11 x 120 x 168 x 5 | 220.1 | 158.0 | 1.393 (1.392, 1.393) | 1.406 | 1.39 |

Geometric mean 1.50, the emulation's 1.50 reproduced by the compiler change.

## M5

No flag. Worst candidate ÷ v2 is 1.028 (fam01/8102x184x3000/normal, cold), worst candidate ÷ v1 is 1.003 (L3_45). Every changed, timed workload outside fam17 lies between 0.99 and 1.03 of v2 cold (fam01 1024^3: 0.93, faster), and these are autotuner choices: the candidate's fam01 8102 program is byte-identical to v1's, and in the repeat pair it equals v2's.

L3_45: cold timing complete; its warm timing was cut by the job's time limit and is not measured (M5 is decided on cold).

## M6

Four items. The rule is MERGE_GATE §4: a kernel more than 5% slower inside a model that is not slower must be explained by HLO or PTX plus a controlled experiment.

| Item | Candidate ÷ v2 | Candidate ÷ v1 | Whole program ÷ v2 | Finding |
|---|---|---|---|---|
| fam01/8102x184x3000, warm | 1.056 | 1.000 | 1.028 cold | explained: the candidate's program is v1's, byte for byte; in the independent repeat pair the candidate's program equals v2's |
| L3_19, `conv2d_c1_k1_nchw_hw_packed` | 1.595 | 1.000 | 0.999 | explained: conv.9 (3x3) gets algorithm 0 in v2's gate compile and algorithm 5 in v2's own repeat compile, as in both candidate compiles and in v1 |
| L3_10, `scudnn_128x64_relu_interior_nn` | 1.107 | 1.009 | 0.996 | explained: v1 is as slow as the candidate on this kernel. v1 and the candidate share a tuning variant of algorithm 34 on convs 13, 17, 20 and 23; over 5 independent fresh compiles each, v2 chooses it in 3 and the other variant in 2, the candidate in 5 of 5. (conv.1: v2 has algorithm 28 in 5 of 5, the candidate 34 in 3 and 28 in 2; v1 has 28 and is slow too, so conv.1 is not what makes this kernel slower) |
| L3_29, `implicit_convolve_sgemm<..., 1024, 5, 5, 3, 3, 3, 1, 0, 0, 1>` | 1.071 | 1.000 | 0.996-0.998 | explained by the controlled sweep: conv-bias-activation.14 (1x1), unchanged by the rule (precision and dim_labels equal in all 11 compiles). Over 5 independent fresh compiles each, v2 chooses cuDNN algorithm 20 four times and 11 once, the candidate 11 four times and 20 once, v1 11. Both binaries produce both choices: an autotuner near-tie, not a choice fixed per binary. The opposite lean (4:1 against 1:4) is not significant at 5 compiles per side (Fisher exact, two-sided p about 0.21); a small bias that follows the binary is not excluded |

Evidence: `m6_conv_algos.json` (the conv algorithm of every compile), `m6_sweep.json` (5 independent fresh compiles per side of L3_29 and L3_10: the gate pair, the rule-5 repeat pair and repeats 3 to 5 of job 3620876, all compile keys distinct, every compile tuned afresh), `runs_confirm2/`, `review.json`, `gate_m6_review.json`. **S9:** the three kernel entries (L3_19, L3_10, L3_29) go into `known_regressions.json` with their ratios when v3 is registered, so that a later version cannot make them more than 5% worse unnoticed. The fam01 warm item was not appended: it is not a kernel, and the evaluator would read its key as a kernel named "warm" that no record has (ledger `known_regressions_appended`).

## Raw-log review

- **Kernel names** of every timed fam17 workload were read from the candidate's gate profiles (`kernels_gate.json`): one TF32 tensor-core conv kernel per shape, cuDNN `sm80_xmma_fprop_implicit_gemm_*tf32f32*` or CUTLASS `tensorop_s1688fprop_optimized_tf32`; no Winograd, no FFT. 2x14^2, 3x242^2 and 7x51^2 use NCHW-output engines and add cuDNN's `nchwToNhwcKernel`.
- **Optimized HLO** of v2 and the candidate side by side (`conv_hlo_gate.txt`): v2 `{highest,highest}` NCHW, the candidate `{high,high}` NHWC on all 10 shapes.
- **Raw calls:** the 10 timed calls of a half lie within 0.4% to 2.9% of each other on every fam17 record, up to 8.2% on fam01 40x3776x656 (a 30 µs GEMM); the two halves' medians of every side agree within 0.41%. No half holds a step between two clock levels.
- **Repeatability (T4):** three fresh runs of the candidate's gate program on 1x154^2, 30x11^2 and 3x242^2 give byte-identical outputs (`repeat_runs.json`).

## Costs that the gate does not judge

- **Device memory.** The TF32 engines take larger cuDNN workspaces on some shapes, smaller on others. Total buffer bytes of the fam17 programs, candidate ÷ v2 (`memory_fam17.json`): 0.08 (2x14^2, v2's FP32 algorithm needed 40 MB of workspace), 0.18, 0.58, 0.93, 1.13, 1.17, 1.27, 1.31, 1.45 and 1.59 (7x51^2). The largest increase is +85 MB (3x242^2: 273 to 358 MB). The workspace is chosen by the autotuner at compile time; whether XLA bounds it against the memory a large program leaves free was not checked. The design's audit did not predict it.
- **Numerics.** Within HIGHEST's contract (exact products), but the accumulation differs from v2's: 5 to 30 times v2's error, at least 12 times below the tolerance.
- **Compile time.** Median candidate ÷ v2 over the 27 changed workloads 1.00 (fam17 0.99); the outliers go both ways (0.08 to 6.8: fam20 2048^2 v2 126 s against 10 s, L3_3 the candidate 114 s against 17 s), their cause is not established; fam17 32^2 takes 106 to 129 s on both sides.
- **Code.** +599/-0 in 8 files. One new pass, one layout condition reading the same predicate. No new option, opcode or fusion kind.
- **Cost of rule-5 confirmation** (MEASUREMENT §9 asks for it): the gate proper took about 1.8 node-hours (4 jobs). Confirming and timing the autotuner noise outside fam17 took about 7 more: 0.56 for the repeat compiles, 6.4 for timing 16 workloads whose differences are autotuner choices (two of those jobs ran out of time on the models and were resubmitted), plus the M6 sweep. Most of the round's GPU time went to noise, not to the candidate.

## Design re-score (`proposal_final.json`, `proposal_final.review.json`)

Final stage S = 3.25, REVISE_DESIGN: below the 3.3 bar, every P4 to P8 at least 3, all hard gates PASS. Per the gate's rules this goes to the user and does not change the gate's decision. The scores are the agent's own; no independent review has taken place before M7.

| Principle | S5 | Final | Why |
|---|---|---|---|
| P2 performance-transparent | 3 | 4 | HLO side by side, kernel names from the gate's own profiles, and a measured attribution (precision alone against precision plus NHWC, and gains that follow the arithmetic share) |
| P6 test-gated | 3 | 4 | every item of the test plan ran, after the freeze where the plan says so, and its record is kept |
| P4 statically type-checked | 3 | 3 | no test for a requested algorithm, the depth cap, a type-changing bitcast, or non-normal constants |
| P5 analysis-friendly | 3 | 3 | the audit did not predict the workspace growth |
| P7 analysis-consistent | 3 | 3 | one unchanged model convolution leans to a different algorithm per binary (4:1 against 1:4 over 5 compiles each, not significant); a small bias that follows the binary is not excluded (M6) |
| P8 hardware-grounded | 3 | 3 | the workspace growth has no guard; only sm_80 was run |
| P1, P3 | 3 | 3 | unchanged |

## Expert comparison: training shapes only, reported, never gated

XLA time ÷ CUTLASS sm80 time. The first row is the round's pairing measurement (`../../pairing/`); the second divides the gate's candidate time by the same CUTLASS time, which comes from another session, so it is indicative.

| | 32^2 | 131^2 | 154^2 | 30x11^2 |
|---|---|---|---|---|
| XLA v2 | 1.55 | 1.56 | 3.01 | 2.52 |
| With c1 | 1.50 | 1.23 | 1.04 | 1.79 |

What is left: launches and layout transposes at 32^2, and at 30x11^2 the expert's fp16 m16n8k16 math, which has twice TF32's rate (strategy B of `../../strategies.md`, not tried).

For the evaluation shapes: not established (the gate does not run the expert).

## Not established

- **Reach outside fam17.** The rule fired on no workload outside fam17; the models' convolutions take f32 parameters or converts from f64. Whether real frameworks' mixed-precision graphs produce the matched form (convert from f16 feeding an f32 HIGHEST convolution) is not measured here.
- **bf16 sources.** bf16 values are also exact in TF32, but the pass accepts only f16 (a unit test checks that bf16 is ignored). Widening it is a later candidate.
- **Behaviour at device-memory limits** (see Costs).
- **Other targets.** Hopper and newer take the pass (IsAtLeastAmpere) and already pick NHWC for f32; nothing was run there.
- **Whether the binary nudges L3_29's conv-bias-activation.14** (M6): 4:1 against 1:4 over 5 compiles per side is not significant; at 5 compiles per side a true 4:1 bias would be detected with about 38% power (about 87% at 15, 96% at 20).
- **L3_45 warm timing.**
- **Timing at a free-running clock.** All times are at the A100's base clock, which the timing protocol locks.
- **Expert comparison on the evaluation shapes.**

## What M7 asks of the user

1. Whether c1 enters the evolving branch as v3, at a design score of 3.25, with its workspace cost. **(S9: approved on 2026-11-29; v3 = commit `aea7e3a5cf6b` on `evolve/main`.)**
2. If yes: integration, a rerun of the full suite on v3 and the registration of the version follow (S9, S10).
3. If not as it is: what would raise the score is listed in `proposal_final.json` (negative tests for the untested refusal paths; a bound or guard for the workspace). A changed candidate is a new candidate with a new evaluation set.
