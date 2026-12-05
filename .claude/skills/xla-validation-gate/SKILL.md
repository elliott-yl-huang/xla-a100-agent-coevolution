---
name: xla-validation-gate
description: Independently validate a candidate XLA patch against the merge gate (M1–M7). Builds and tests the patch, checks correctness on the cumulative suite against the float64 oracle, opens the sealed round evaluation set, times the candidate against v_r and v1 with cold-cache ABBA runs on the A100, and writes an auditable decision. Use before any candidate can enter the evolving branch.
---

# Validation gate

Read `references/MERGE_GATE.md`, `references/MEASUREMENT.md` and `references/TOOLS.md` (the exact command of each step). This gate cannot be bypassed:
- never mark a step passed without running it;
- never edit the oracle, inputs, harness, thresholds or tests to fit the patch;
- a step that was not run is `NEEDS_EVIDENCE`.

## Order of execution

1. **Freeze the candidate.**
   - Record in `rounds/rNN/candidates/cK/freeze.json`:
     - v_r's SHA;
     - the candidate commit and the patch sha256;
     - the changed files;
     - whether the patch changes autotuning (from the proposal);
     - the hashes of `config/experiment.json` and the inputs.
   - From here on the candidate does not change. A fix means a new candidate, and that new candidate needs a new round evaluation set.
   - There is no gate path to register: M4 computes both conditions (MERGE_GATE §7).
   - **Repeated gate run** of an unchanged candidate after a recorded rule change (PROTOCOL §2): keep `freeze.json` and the M1 records, write `candidates/cK/gate_runN/gate_run.json`, and put every record of the steps below under `gate_runN/`. Pass `--gate-run N` to `suite.py make-eval`, `gate_collect.py collect` and `evaluate_gate.py`.
2. **Build and test (M1).**
   - Build the candidate's plugin and tools from its commit in a build job (`tacc/build_xla.slurm` with `XLA_REF=<candidate commit>` and `SNAP_NAME=rNN-cK`), then record the build log and the snapshot's `SHA256SUMS` with `tools/build_and_test.py --phase gate`.
   - Run the new tests, the affected existing Bazel test targets, and the negative tests, each one through `tools/build_and_test.py --phase gate`, which saves the command, its exit code and its log under `candidates/cK/build_and_tests/`. It refuses before the freeze. Every gate step must pass; a failed one is not retried into a pass.
   - Measure the candidate only from its read-only snapshot, never from the live Bazel output tree.
3. **Open the round evaluation set.**
   - Run `python3 tools/suite.py make-eval rNN --candidate cK` (add `--gate-run N` for a repeated gate run). It generates the round's evaluation shapes from the frozen seed and contracts, with the exclusion check.
   - Do not pass `--seed-offset`. The tool uses the next offset: the number of evaluation sets already opened in the round.
   - Record their sha256.
   - From now on, `rounds/rNN` must not feed back into this candidate.
4. **Correctness (M2).** Run `tools/run_workload.py` with the three sides (v1, v_r, candidate) for every workload in `tools/suite.py required rNN`. It compiles each side once and checks it against the oracle:
   - the current batch (training and evaluation);
   - `suite/cumulative.json`;
   - the model suite.
   Add `--fresh-autotune` to every run of this gate if the freeze record says the patch changes autotuning. Failures already listed in `versions/v_r/known_failures.json` are reported but excluded. Any new failure is REJECT.
5. **Identity check.**
   - For each workload, compare the candidate's generated program with v_r's: every computation of the optimized HLO and every PTX kernel entry, by sha256 (`identity.json`).
   - Identical ones are `unchanged`: they are not timed, and their v_r ratios carry over.
   - Record the changed set.
   - A workload that changed only because the autotuner chose differently in two independent compiles is noise, not reach: with the default decision reuse this cannot happen for instructions XLA fingerprints as identical; under `--fresh-autotune`, confirm a change with a second fresh compile before counting it (MEASUREMENT §9).
6. **Reach (M3).** From the changed set, count the families and the round-evaluation shapes.
7. **Timing.** Time every changed workload and every model containing a changed kernel:
   - three sides in one session: candidate, v_r, v1;
   - symmetric ABBA order (`references/MEASUREMENT.md`);
   - cold is primary; warm where the timing rule requires it;
   - a side whose check run took more than 60 s gets the reduced protocol (3 samples, MEASUREMENT §7), and a side that hit the run limit gets a lower bound (MEASUREMENT §8); `run_workload.py` does both.
8. **Evaluate.** Collect with `tools/gate_collect.py collect rNN cK --runs <runs dir> --vr v<r>`, then run:
   ```
   python3 tools/evaluate_gate.py rounds/rNN/candidates/cK --config config/experiment.json \
       --known-regressions known_regressions.json --json rounds/rNN/candidates/cK/gate.json
   ```
   It computes M3–M6 from the raw timing files, including:
   - M4's speed condition with its bootstrap, and its capability condition;
   - the noise rule for M5, with flagged cases listed for re-measurement;
   - the known-regression check (create `known_regressions.json` as `{"entries": []}` before the first gate: a missing file is read as empty without a warning).
   Re-measure flagged cases in a fresh run (`--remeasure`), then re-run the evaluator.
   - State the timing noise floor of `versions/v1/timing_noise/timing_noise.json` in the decision (false M5 flags and the largest deviation of an overall ratio in the A/A runs, `references/MEASUREMENT.md` §11), and the evaluator's `Timing taken` line. The evaluator stops when the records of one gate run name different timing backends or `ncu_clock_control` values; re-time the affected workloads under the configured value, never edit a record.
   - Before a flagged workload or a single-workload gain is cited, read its raw calls in `timing_raw.jsonl` and the per-half lists of the record: a step between two levels inside one half is a clock change on this node, not the candidate.
   - When `changed_vs_vr` is true for a workload the patch should not touch, read `run.json` → `sides.cand.autotune.autotune_tuned_here` before anything else: above 0, the candidate tuned an instruction afresh (`references/MEASUREMENT.md` §9), and the difference may be that choice alone.
9. **Review the raw logs yourself.** The evaluator checks numbers, not truth. Read the build logs, a sample of oracle outputs, and every flagged and reviewed case.
   - **Design re-score:** copy the S5 proposal to `candidates/cK/proposal_final.json` (under `gate_runN/` for a repeated gate run). Set every `PLANNED` gate to `PASS` or `FAIL` with the gate's logs, or `UNKNOWN` if its plan did not run. Re-score a principle only where the finished implementation and its test logs now substantiate the new score; a 4 needs a specific, inspected artifact (rubric, review-stage interpretation). Keep the S5 score otherwise, and list every change with its artifact. Run `tools/score_ir_change.py ... --stage final`.
   - A hard-gate `FAIL` there is `REJECT`, and a gate still `UNKNOWN` is `NEEDS_EVIDENCE`. A score below 3.3 goes into the decision for the user (M7).
   - **Expert comparison:** on training shapes only, against the round's pairing records and labelled cross-session; "not established" for evaluation shapes (MERGE_GATE §7).
   - **Compile time:** report the candidate's compile wall time against v_r's per workload (`compile_wall_s` in `run.json`). XLA compiles at run time for its users, so a patch that multiplies autotuning time is a cost the user must see (reported, not gated).
10. **Decide.** Write `candidates/cK/decision.md` from the template in MERGE_GATE §6, as exactly one of:
    - `REJECT`;
    - `NEEDS_EVIDENCE`;
    - `ELIGIBLE_FOR_HUMAN_REVIEW`.
    Performance or design scores never override a correctness or safety failure. Even `ELIGIBLE` is not a merge; the user decides.

## Stop with a blocker if

- the compiler build or the GPU is unavailable;
- a required test cannot run;
- the oracle disagrees beyond tolerance;
- a target or resource safety violation is observed;
- the harness was changed to mask a failure;
- held-out or evaluation data leaked into candidate construction.

Never delete a failed test and re-run it.
