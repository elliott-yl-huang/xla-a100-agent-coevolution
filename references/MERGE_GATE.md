# Merge gate

The gate is the IREE part's merge gate v2 (decided there on 2026-11-23 and 2026-11-24), taken over unchanged in its conditions and thresholds. The user of the XLA part must confirm it before round 1 (`config/experiment.json` → `merge_gate.status`). What differs on XLA is only what the words refer to:
- a **kernel** is one fusion or one library call of the optimized HLO. The tools and records keep the IREE part's field name `dispatches` for per-kernel data;
- a workload's **generated program** is its optimized HLO computations plus its PTX kernel entries (`identity.json`); "identical" means all of their hashes are equal;
- XLA autotunes while compiling, so identity and timing follow `MEASUREMENT.md` §9.

Every candidate is judged against **both** the previous accepted version v_r and the frozen v1:
- against v_r, so that each patch must add its own gain and may not erode gains already accepted;
- against v1, so that small slowdowns cannot pile up across rounds.

Thresholds come from `config/experiment.json` → `merge_gate`.

## 1. Conditions

| # | Condition | Failing it means |
|---|---|---|
| M1 | The compiler builds (the PJRT GPU plugin and its tools, from the candidate commit); the new tests, the affected existing Bazel test targets and the negative tests pass. Only the gate steps run after the freeze count (`build_and_test.py --phase gate`); S6 development steps are reported, never gated. A failed gate step stays failed: a fix is a new candidate | REJECT |
| M2 | Every required workload passes its external oracle: current batch, cumulative suite, model suite (`MODEL_SUITE.md`). Failures already listed for v_r, and failures that the v_r side of the same gate run shows too (newly opened evaluation shapes have no list yet), are excluded and reported | REJECT |
| M3 | **Reach:** the generated program changes for workloads in ≥ 2 families, or on ≥ 5 round-evaluation shapes. A change that is only a different autotuning choice between two compiles of unchanged instructions does not count (`MEASUREMENT.md` §9) | Not compiler evolution; record as tuning |
| M4 | **Gain,** by a fixed rule with two conditions, both always computed (§7). Passes when either holds: **speed:** on the changed workloads of the round evaluation set, geomean vs v_r ≥ 1.02 **and** bootstrap 95% CI lower bound > 1.0; **capability:** ≥ 2 round-evaluation workloads that fail at v_r now pass the oracle | REJECT if the speed condition was measured (n ≥ 5) and failed and the capability condition failed; NEEDS_EVIDENCE if neither holds and the speed condition has fewer than 5 workloads |
| M5 | **Hard limit,** for every standalone kernel and every whole model: t_cand / t_vr ≤ 1.05 **and** t_cand / t_v1 ≤ 1.05 | REJECT, if reproduced (§3) |
| M6 | **Kernel review** (§4) | REJECT |
| M7 | The user approves | Not merged |

M1 and M2 come before any timing. M3 is computed from the identity check (§5).

## 2. Statistics for M4

- Speedup per workload: S_i = median(t_vr) / median(t_cand), with medians over the timed calls of both ABBA halves.
  - A side timed with the reduced protocol (MEASUREMENT §7) enters with the median of its 3 samples. The decision lists these workloads.
  - When v_r hit the run limit and has only a lower bound (MEASUREMENT §8), S_i = lower bound / median(t_cand) is a **lower bound** on the speedup. G and its CI are then conservative. The decision lists these workloads and writes their speedups as "at least S_i×".
  - A workload that fails at v_r in another way (compile failure, wrong output) has no v_r time and no S_i. It is left out of M4 and listed. Any capability claim for it goes through §7.
- Geomean: G = exp(mean_i log S_i).
- Bootstrap: resample **workloads**, not GPU iterations, with replacement. Use 10,000 resamples and seed 20261123, and report the percentile 95% CI.
- With fewer than 5 changed evaluation workloads the CI is not meaningful: the speed condition is then `NEEDS_EVIDENCE`, not a pass. M4 can still pass through the capability condition (§7).

## 3. Noise rule for M5

1. **Flag:** a workload is flagged when its ratio exceeds 1.05 **in both ABBA halves**, measured against v_r or against v1.
2. **Resolution floor:** for kernels whose median is under 10 µs, the slowdown must also exceed the measurement resolution. That is the larger of 0.5 µs and twice the half-to-half spread of that workload.
3. **Confirm:** re-measure every flagged workload in a fresh ABBA run. The candidate is rejected only if the flag reproduces.
4. **Warm:** a slowdown seen only in the warm protocol goes to review (§4), not to automatic rejection.
5. **Reduced protocol** (MEASUREMENT §7): when the candidate or the reference was timed with 3 samples, there are no two halves. The flag uses the overall ratio of medians. Re-measurement repeats the same protocol.
6. **Reference with a lower bound only** (MEASUREMENT §8): t_cand / bound is an **upper** bound on the ratio. If it is ≤ the limit, the condition holds. Otherwise nothing is decided, and the result is `NEEDS_EVIDENCE`, not a flag.
7. **Reference that failed in another way:** no time, so no ratio against it (as in §7). The decision lists these comparisons.

**How well this rule holds on the A100 nodes is measured, not assumed** (MEASUREMENT §11). The A/A test applies rule 1 and rule 2 to two identical sides and counts the flags that noise alone produces:
- with ncu's clocks left free, as the IREE part measures, identical programs timed up to 1.5 × apart and the test produced 1 false flag in 6 comparisons;
- with the clocks locked to base (`timing.ncu_clock_control: base`, the setting here), it produced none, and no overall ratio was further than 0.33% from 1.

Every decision states the A/A result of its version (`versions/v1/timing_noise/timing_noise.json`). One gate run has one timing condition: `tools/evaluate_gate.py` stops when the timing and remeasure records of a run name different backends or clock settings, and prints the condition with the decision. The rule and its thresholds are unchanged from the IREE part; changing them is the user's decision.

## 4. Kernel review (M6)

- A kernel more than 5% slower, inside a whole model that is not slower (M5), passes only if all of these hold:
  - the slowdown is explained by HLO or PTX plus a controlled experiment, such as a sweep of one factor;
  - it is appended to `known_regressions.json` with its ratio against v1 and against v_r, the mechanism and the evidence paths.
- An entry already in `known_regressions.json` may not get more than 5% worse than its recorded ratio.
- An unexplained kernel regression means `NEEDS_EVIDENCE`.

## 5. Identity skip

- A workload whose generated program is identical to v_r's (every optimized-HLO computation and every PTX kernel entry, by sha256) is `unchanged`. It is not re-timed, and its earlier ratios carry over.
- A workload that fails to compile both with the candidate and with v_r is `unchanged` too: neither side generated code. (A candidate that makes it compile changes it.)
- The evaluator records the changed and unchanged sets, plus the hashes that prove identity.

## 6. Decision template (`decision.md`)

```
Candidate: rNN/cK  (v_r = <sha>, patch sha256 = <...>)
Mechanism: <one line>, gap ids: <...>
M1 build/tests:   PASS | FAIL | NEEDS_EVIDENCE   (<log paths>)
M2 correctness:   PASS | FAIL                     (<n> workloads, <failures>)
M3 reach:         <families>, <eval shapes>  -> PASS | TUNING_ONLY
M4 gain:          speed G = <x> (95% CI <lo>-<hi>, n = <k>; reduced-protocol <n>, lower-bound <n>) vs v_r -> PASS | FAIL | NEEDS_EVIDENCE;
                  capability <n> of 2 eval workloads newly pass -> PASS | FAIL;  M4 -> PASS | FAIL | NEEDS_EVIDENCE
M5 hard limit:    worst vs v_r <x> (<workload>), worst vs v1 <x> (<workload>), flags <n> -> reproduced <n>
M6 review:        <n> kernels reviewed; known regressions worsened: <n>
Compile time:     candidate / v_r, median over the changed workloads: <x>   (reported, not gated)
Autotuning:       decision reuse | fresh for every side (the patch changes autotuning: yes | no)
Design re-score:  final stage S = <x>, <DESIGN_CONFIRMED | REVISE_DESIGN | NEEDS_EVIDENCE | REJECT_DESIGN>
Decision:         REJECT | NEEDS_EVIDENCE | ELIGIBLE_FOR_HUMAN_REVIEW
Not established:  <...>
```

## 7. The capability condition and the M4 rule (inherited: decided for the IREE part on 2026-11-24, after its round-1 top-k candidate)

- M4 computes the **speed condition** (§2) and the **capability condition** for every candidate. Nobody chooses a path, and nothing is registered in advance. (Before 2026-11-24 the agent chose one path before the freeze; a candidate that chose the capability path was rejected when it fell short, while a speed path short of 5 workloads was only `NEEDS_EVIDENCE`.)
- **Capability condition:** ≥ 2 round-evaluation workloads that fail at v_r, in the same gate run, for any reason (compile failure, wrong output, run limit), now pass the oracle. Training workloads never count: they were seen during design.
- **M4 passes when either condition holds.** Otherwise it is `FAIL` when the speed condition was measured on ≥ 5 workloads, and `NEEDS_EVIDENCE` when it was not.
- Two conditions are slightly more lenient than one. Both thresholds are fixed in advance, and M1, M2, M5 and M6 still apply to every workload.
- The new workloads have no v_r time, so no speed claim against v_r is made for them. One exception: when v_r failed by hitting the run limit, the lower bound of MEASUREMENT §8 gives an "at least S_i×" speedup, which is reported.
- **Expert comparison:** the gate does not run the experts, and newly drawn evaluation shapes have no expert time. Report the candidate against the expert time in the round's pairing records (`rounds/rNN/pairing/`) on **training** shapes only, labelled as measured in different sessions and indicative. For evaluation shapes, write "not established".

## 8. Bundled correctness fixes

The gate has no path for a pure correctness fix: M3 needs reach, and a latent bug that no suite workload triggers changes nothing. Such a fix enters only together with the candidate that needs it, as a thread-mapping fix did in the IREE part's round 1. The report lists it as a separate finding, with the paths it affects that the suite does not cover.

## 9. Reported, never gated

- G(v) against v1.
- Each workload's loss from its best accepted version.
- Warm results.
- Compile-time change (always reported: XLA compiles, and autotunes, at run time for its users).
- Added LOC.
