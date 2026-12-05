# Decision, r01/c1 (gate run 1)

```
Candidate: r01/c1  (v_r = v1 = openxla/xla@97b8433b3ed82b78b742f751d2c7f510e5d78d25, patch sha256 = 5e45be82890309b14d54759bec0c2313dfd26832dfb0d543e3bee624db2113c6)
Mechanism: sibling multi-output fusion of generic Triton fusions: the two softmax kernels of the attention backward pass become one kernel with two outputs; gap ids: r01-g1
M1 build/tests:   PASS   (build_and_tests/summary.json: 13 gate steps; build.log, test_*.log, test_*_executed.log)
M2 correctness:   PASS   (22 kernel workloads and 12 models, 0 new failures; excluded and reported: 1 evaluation shape that fails at v_r in this run too, with a bit-identical failing output on both sides)
M3 reach:         fam20 (1 family), 6 eval shapes  -> PASS
M4 gain:          speed G = 1.127 (95% CI 1.064-1.213, n = 5; reduced-protocol 0, lower-bound 0) vs v_r -> PASS;
                  capability 0 of 2 eval workloads newly pass -> FAIL;  M4 -> PASS
M5 hard limit:    worst vs v_r 0.967 (fam20/2x8x1381x1381x128/normal), worst vs v1 0.967 (the same workload; v_r is v1), flags 0 -> reproduced 0
M6 review:        0 kernels reviewed (no model program changed); known regressions worsened: 0
Compile time:     candidate / v_r, median over the changed workloads: 1.17   (reported, not gated; seeded compiles of about 1 s, see below)
Autotuning:       decision reuse (the patch changes autotuning: no)
Design re-score:  final stage S = 3.25, REVISE_DESIGN (below the 3.3 bar; every P4-P8 >= 3; all hard gates G0-G8 PASS)
Decision:         ELIGIBLE_FOR_HUMAN_REVIEW
Not established:  see the list at the end
```

This is not a merge. M7 (the user's approval) is open. The design re-score is below the 3.3 bar, and that is for the user to weigh (validation-gate skill, step 9). The candidate also has a cost that no gate condition judges: one more S x S buffer of device memory (section "Costs").

Timing taken: 18 records, backend ncu, `ncu --clock-control base`, cold caches primary, warm also recorded. A/A noise floor of v1 at this setting (`versions/v1/timing_noise/timing_noise.json`): 0 false M5 flags in 12 comparisons; the largest deviation of an overall ratio from 1 is 0.42%, of one ABBA half 0.64%. The smallest gain below (3.5%) is eight times that.

## Records

- Freeze: `freeze.json`, 2026-11-25T17:41:04Z. Candidate commit `8f93b5c96f37dfb6d25420ac135a62341be777fd` on branch `r01/c1-triton-sibling-mof`, cut from v1. Patch `c1.patch`, 8 files, +546/-15 (348 lines of compiler code and build rules, 198 lines of tests). Build-fix attempts 0, design revisions 0.
- Gate snapshot `r01-c1-gate`, built from the frozen commit after the freeze (job 3614176). Its plugin has the sha256 of the development snapshot (`ef227f21...91aa4`).
- Evaluation set: `../../eval_sets/seed20262124.json`, seed offset 0, 12 workloads (6 fam01, 6 fam20), sha256 `24275f2f...521b3a`, opened at 19:01:13Z, after the freeze and the gate build.
- Gate evaluator: `gate.json`. Inputs: `workloads.json`, `correctness.json`, `timing/`. Raw runs: `runs/` (per workload `run.json`, `identity.json`, the ncu files of every timed call).
- Gate jobs on `gpu-a100-small`, three sides (v1, v_r = v1, candidate) in every run: 3614422 (fam20 evaluation shapes, check and timing), 3614421 (fam20 training shapes, check and timing), 3614681 (fam01, check), 3614454 and 3614455 (model suite, check).
- Design: `proposal_final.json`, `proposal_final.review.json`, `integrity_final.md`. Development evidence: `s6_dev/findings.md`.

## M1

13 gate steps, all with exit code 0 (`build_and_tests/summary.json`): the build of the frozen commit, and the six test targets of the test plan twice. The first time Bazel reported all six from its cache ("(cached) PASSED"), which shows that the tests passed for this tree at some earlier time, not that they ran after the freeze. They were therefore run again with `--nocache_test_results` (job 3614419, steps `test_*_executed`): all six execute and pass, among them the five new tests of `multi_output_fusion_test`.

## M2 and the identity check

| Group | Workloads | Oracle, v_r and candidate | Program against v_r |
|---|---|---|---|
| fam20, evaluation shapes | 6 | 5 pass on both sides; 1 fails on both (below) | changed in all 6 |
| fam20, training shapes | 5 (4 normal, 1 scaled) | pass on both | changed in all 5 |
| fam01, evaluation and training shapes | 11 | pass on both | identical in all 11 |
| Model suite | 12 | pass on both | identical in all 12 |

- **Changed means what was designed:** v_r's two softmax kernels are one kernel with two outputs; 7 kernels per call become 6. Every GEMM kernel has v_r's code (`s6_dev/program_diff.jsonl`), and the candidate's compiles tuned nothing themselves (`autotune_tuned_here` 0 on every workload), so no GEMM configuration differs.
- **One evaluation shape fails the oracle with v_r and with the candidate: `fam20/2x8x417x417x128/normal`.** Its third output (the gradient with respect to the values) has a largest error of 0.00212 against a bound of 0.00160: 1.32 of the bound. The other two outputs are at 0.46 and 0.50.
  - The failing output is the same array on both sides, bit for bit (`compare_vr_cand_eval.json`, job 3614858). The failure is v1's own number; the candidate does not touch that output.
  - M2's rule excludes a failure that the v_r side shows in the same gate run, and requires it to be reported. The workload is not timed and does not enter M4 or M5.
  - It is a finding about v1, not about the candidate: on the other ten attention shapes of this gate v1's worst output is at 0.62 to 0.97 of its bound, so the tolerance rule (twice the error of the fp16 reference implementation) leaves XLA v1 little room, and 417 is the shape that crosses it. The cause in v1 is not established.
- **How close the candidate's outputs are to v_r's**, element by element (`s6_dev/compare_vr_cand.json`, `compare_vr_cand_eval.json`): the third output is bit-identical on all 11 attention workloads. The first two differ in at most 0.98% of their elements (in none at S = 571), by at most 0.17 of the oracle bound, in the pattern that a different summation order gives (the merged kernel sums one of the two paths with the other kernel's tile).
- **XLA's own check agrees.** With `xla_gpu_verify_triton_fusion_numerics=true` the compiler runs every generic Triton fusion through the Triton path and through its regular emitters on the device and compares the results. It reports no difference for the merged two-output kernel at S = 139 and S = 571, as for v1's two kernels (`flag_consumers/summary.json`, job 3614899; informative, run after the freeze).
- **Models:** 12 models in 7 architecture groups (`inputs/model_suite.json`, selected on v1 before and during this round by the fixed rule). In none of them does the pass find a pair to merge, so none changes.

## M3

The program changes on all 6 evaluation shapes of fam20 (5 needed) and on no fam01 workload: one family. The change is a different kernel structure, not a different autotuning choice.

## M4 and M5: evaluation shapes (cold, three sides in the same ABBA runs, job 3614422, node v330-022)

| Shape B x H x Sq x Sk x D | v_r µs | Candidate µs | Speed-up (ABBA halves) | Warm | Softmax part: v_r's two kernels → the merged kernel, µs |
|---|---|---|---|---|---|
| 1 x 8 x 129 x 129 x 128 | 67.9 | 61.7 | 1.099 (1.101, 1.098) | 1.101 | 8.1 + 8.6 → 10.2 |
| 2 x 8 x 130 x 130 x 128 | 73.7 | 68.1 | 1.083 (1.083, 1.084) | 1.087 | 9.3 + 10.5 → 14.0 |
| 2 x 8 x 417 x 417 x 128 | not timed (fails the oracle on both sides) | | | | |
| 4 x 6 x 1023 x 1024 x 128 | 670.6 | 590.0 | 1.137 (1.139, 1.134) | 1.133 | 120.2 + 131.6 → 171.9 |
| 4 x 6 x 1024 x 1024 x 128 | 709.1 | 547.2 | 1.296 (1.295, 1.296) | 1.291 | 204.5 + 129.4 → 171.8 |
| 2 x 8 x 1381 x 1381 x 128 | 1086.3 | 1050.0 | 1.035 (1.035, 1.034) | 1.040 | 163.4 + 149.2 → 276.2 |

- **M4, speed condition:** geometric mean 1.127 over the 5 timed shapes; bootstrap over workloads (10,000 resamples) 95% interval 1.064 to 1.213. Needed: at least 1.02 and an interval above 1.0. Pass. No side used the reduced protocol or a lower bound.
- **M4, capability condition:** 0 workloads that fail at v_r pass with the candidate (2 needed). Fail, as expected: the candidate adds no capability. M4 passes through the speed condition.
- **M5:** no workload is slower. The worst ratio candidate ÷ v_r is 0.967 (S = 1381); v_r is v1, so the ratio against v1 is the same. No flag, nothing to re-measure.
- **Against v1, G(v):** the same numbers (v_r = v1): 1.127 on the evaluation shapes.

Training shapes, timed again in the gate with the candidate's autotuning seeded from v_r (job 3614421, node v330-002; they were seen during design and do not count for M4):

| Shape | v_r µs | Candidate µs | Speed-up (ABBA halves) | Warm |
|---|---|---|---|---|
| 1 x 8 x 139 x 139 x 128 | 67.2 | 61.2 | 1.099 (1.099, 1.100) | 1.102 |
| 3 x 16 x 199 x 199 x 128 | 164.2 | 140.8 | 1.167 (1.167, 1.167) | 1.138 |
| 2 x 8 x 571 x 571 x 128 | 330.0 | 264.7 | 1.247 (1.244, 1.250) | 1.246 |
| 4 x 6 x 2048 x 2048 x 128 | 2617.5 | 2000.2 | 1.309 (1.308, 1.310) | 1.306 |

Geometric mean 1.203, the development timing's 1.201 reproduced.

## M6

No model's program changed, so there is no kernel inside a model to review. `known_regressions.json` has no entry.

## Raw-log review (step 9 of the gate)

- **Per-kernel times of every timed workload were read** (`tacc/gate_report.py --kernels .`). Every GEMM kernel is within about 1% of its v_r time (0.4 µs at most); the whole difference is in the softmax part. No GEMM got slower next to the merged kernel.
- **Raw calls:** in all 18 records the 10 timed calls of a half lie within 0.5% to 4.1% of each other (the widest on the smallest shapes, where 1 µs is 1.5%), so no half holds a step between two clock levels. The two halves' medians of a side agree within 0.4%, the two halves' speed-ups within 0.6%.
- **The gain depends on a tile choice that nothing ranks.** The merged kernel gets its tile from the cost model, which predicts the same time for all the tiles it considers (gap r01-g2). Where that tile is a good one the gain is large (S = 1024: 1.30 x); at S = 1381 the merged kernel is given an 8-warp tile and takes 276 µs, more than either of v_r's kernels alone, and the gain is 1.035 x. v_r is subject to the same lottery: its first softmax kernel takes 120 µs at Sq = 1023 and 205 µs at Sq = 1024. With measured tiles on both sides the fusion's own effect is 1.08 to 1.10 x on the training shapes (`s6_dev/findings.md` section 6).
- **Oracle outputs:** a sample of check records was read on both sides; each side ran its own compiled program. The oracle's largest-error figure is identical on both sides at every shape, which for fp16 outputs does not show that the outputs are equal (`s6_dev/findings.md` section 3); hence the element-wise comparison above.
- **The evaluator's verdict was not taken from an incomplete collection.** `tools/gate_collect.py` leaves a required workload without a run record out of `workloads.json`, and `tools/suite.py required` leaves the model suite out while its selection file does not exist; in both cases the evaluator then prints PASS for what it was given. `gate.json` was written once, when the selection had finished and the collection reported no missing workload. Both weaknesses are recorded for a fix outside this gate.

## Costs that the gate does not judge

- **Device memory.** The merged kernel has both operands and both outputs live. v_r writes its second softmax output into the buffer of an operand that is dead by then; the candidate cannot. The program needs one more S x S buffer: total buffer bytes x 1.10 at S = 129 and 130, x 1.11 at 139, x 1.13 at 199, x 1.19 at 417, x 1.22 at 571, x 1.26 at 1023 and 1024, x 1.27 at 1381, x 1.29 at 2048 (+192 MiB of 660 MiB). The design's audit did not predict it. A program whose three such buffers fit in device memory and whose four do not would run with v_r and fail with the candidate (for B x H = 24 on a 40 GiB A100: S between about 15,000 and 17,300).
- **Compile time.** Median candidate ÷ v_r over the 11 changed workloads: 1.17, on seeded compiles of about 1 s each (XLA's own compile time), where the candidate is between 0.3 s slower and 0.3 s faster in ten of them and the shared file system's noise is of that size; the eleventh is the first compile of its job on a cold node (11.9 s and 16.1 s). Unseeded compiles in S6: 4.8, 5.1, 5.4 s against 4.5, 4.7, 5.2 s for v1. The patch adds no autotuning.
- **Code.** +546/-15 lines in 8 files; one existing pass gains a step, two refusals are lifted for one fusion kind. No new option, opcode or fusion kind.

## Design re-score (`proposal_final.json`, `proposal_final.review.json`)

Final stage S = 3.25, REVISE_DESIGN: below the 3.3 bar, every P4 to P8 at least 3, all hard gates PASS. Per the gate's rules this goes to the user and does not change the gate's decision. One of the scores is a borderline call: P7 could be 3 or 4 on the evidence, which makes S 3.25 or 3.40 (below or above the bar). How the 3 was chosen, and why that choice is flawed, is in `integrity_final.md`, last section.

| Principle | S5 | Final | Why |
|---|---|---|---|
| P2 performance-transparent | 3 | 4 | HLO of both compilers side by side, the merged kernel's PTX read, and a measured attribution per kernel, with the fusion's effect separated from the tile's |
| P6 test-gated | 3 | 4 | every item of the test plan ran, after the freeze where the plan says so, and its record is kept |
| P4 statically type-checked | 3 | 3 | the negative tests cover 4 of the pass's 8 refusal paths |
| P5 analysis-friendly | 3 | 3 | the audit missed the lifetime consequence that costs the extra buffer |
| P7 analysis-consistent | 3 | 3 | all consumers read and, after the freeze, the two debug-option consumers run; one path the candidate newly opens under a default-off option is exercised by no workload |
| P8 hardware-grounded | 3 | 3 | the memory cost was not predicted and has no guard |
| P1, P3 | 3 | 3 | unchanged |

G2, G3, G5 and G6, planned at S5, are PASS with the records named in the file. The scores are the agent's own: no independent review has taken place before M7.

## Expert comparison: training shapes only, reported, never gated

XLA time ÷ FlashAttention-2 time. The first row is the round's pairing measurement (`../../pairing/`); the second divides it by the gate's speed-ups on the same shapes, which come from another session, so it is indicative.

| | S = 139 | 199 | 571 | 2048 |
|---|---|---|---|---|
| XLA v1 | 0.69 | 1.29 | 1.43 | 1.33 |
| With c1 | 0.63 | 1.11 | 1.15 | 1.02 |

For the evaluation shapes: not established (the gate does not run the expert).

## Not established

- **Anything outside one family.** Reach is fam20 only. In no model of the suite does the pass find a pair to merge, so the suite says that the candidate leaves other programs alone, not that it helps them.
- **The gain on shapes where the cost model's tile for the merged kernel is worse than at S = 1381.** Nine timed shapes show gains from 1.035 to 1.31 x and none shows a loss; nothing bounds it from below except M5 on these shapes.
- **Whether a workload near its tolerance can flip.** The candidate changes the first two outputs by up to 0.17 of the bound in a few elements. On the shapes measured the worst element stayed the same (for example S = 129, output 2: 0.968 of the bound on both sides). A shape where v1 passes narrowly on one of those outputs could fail with the candidate, or the reverse.
- **The cause of v1's failure at S = 417.**
- **The path under `xla_gpu_unsupported_enable_triton_multi_output_fusion`** (default off): a producer-consumer Triton fusion with same-shape outputs is tiled by the candidate where v1 reports an error. No workload of the round builds one; with the option on, the candidate's fam20 programs are its default programs.
- **Behaviour at device-memory limits** (see Costs).
- **Timing at a free-running clock.** All times are at the A100's base clock, which the timing protocol locks.
- **Expert comparison on the evaluation shapes.**

## What M7 asks of the user

1. Whether c1 enters the evolving branch as v2, with its memory cost, at a design score of 3.25.
2. If yes: integration, a rerun of the full suite on v2 and the registration of the version follow (S9, S10).
3. If not as it is: what would raise the score is listed in `proposal_final.json` (negative tests for the four untested refusal paths; a test of the default-off path; a guard or an accepted bound for the extra buffer). A changed candidate is a new candidate with a new evaluation set.
