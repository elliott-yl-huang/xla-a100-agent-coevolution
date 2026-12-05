---
name: xla-coevolution
description: Orchestrate progressive XLA compiler co-evolution on the A100 from batches of expert kernels written for sm_80. Runs rounds of pairing, expert triage, design review, isolated implementation, the merge gate and versioning (v1 → v2 → ...). Use when starting, resuming or closing a round, or when asked about the experiment's state.
---

# Progressive co-evolution: orchestrator

One agent, sequential stages; no parallel agents, no parallel builds and no detached processes on a node. Before the first round, read `CLAUDE.md`, `references/PROTOCOL.md`, `references/TACC.md`, `references/CAKE_TO_XLA_MAPPING.md`, `references/XLA_INTEGRATION.md` and `references/TOOLS.md`. Read other references when their stage begins.

Every measurement, oracle check and gate step uses the fixed tools in `references/TOOLS.md`. Do not write your own timing or oracle code; if a tool cannot do what a stage needs, stop and tell the user.

Heavy steps run in Slurm jobs (`references/TACC.md`): say which queue, how long and why before you submit, wait for the job with a monitor, and read its log before the next step. A queued job is not a result.

## The model being executed (1117 deck, with the 2026-11-24 filter)

- Expert kernels K_i come from the A100 corpus (`inputs/expert_corpus_a100/`): 1,000 units written for sm_80, cut into 10 batches. Kernels tuned for other GPUs are not evidence.
- XLA output K'_i(v) comes from the current version, for the same workload contract.
- Each round consumes one corpus batch: Pair → Inspect → Diagnose → Attribute → Implement and validate → Merge or reject.
- A rejected candidate leaves the version unchanged, so a round may add no revision.
- Every accepted revision must stay correct and not regress on all previously seen workloads (the cumulative suite).
- The hidden held-out set is used once, at the very end.

## State

- `STATE.json` holds `{round, stage, version, candidate, updated_utc}`.
- Update it before leaving a stage, and append one line to `rounds/rNN/ledger.jsonl` for every transition. S0 has no round: its lines go to `versions/ledger.jsonl` with `"round": "r00"`.
- When resuming, read `STATE.json` and the round ledger first. Never redo a stage that already has a recorded result unless you record why.

## Stages

**S0 SETUP (once, before round 1)**
0. Run the tool unit tests: `python3 -m unittest discover -s tools/tests`.
1. Run `python3 tools/preflight.py --json versions/v1/preflight.json` on a GPU node. Record:
   - GPU (must be an A100, compute capability 8.0), driver and CUDA;
   - the XLA source SHA (`xla_source` in `config/environment.json`), which must equal `config/experiment.json` → `xla_v1.commit`;
   - the frontend versions, which must equal `config/experiment.json` → `frontend`.
2. Verify the input hashes: `inputs/*.json`, `inputs/expert_corpus_a100/*.json` and `config/experiment.json`. Write them to `versions/v1/inputs_manifest.json` (`versions/v1/manifest.json` is written once, by `register_version.py` in step 3).
3. Build v1 from source and snapshot it (`tacc/build_xla.slurm`; `references/XLA_INTEGRATION.md` §4), then register it: `python3 tools/register_version.py v1 --build-dir <snapshots>/v1 --xla-source <xla_source>`. The refs that `references/PROTOCOL.md` §1 names (`evolve/main` and the tag `v1` at the v1 commit, local, never pushed) are made by `tacc/setup_env.sh`; check that they exist.
   - Cross-check: snapshot the stock wheel (`snapshot_build.py wheel <snapshots>/v1-stock`) and compare one GEMM, one convolution and one model against the source-built v1 with `run_workload.py <wid> --side vr=<v1> --side cand=<v1-stock> --out versions/v1/stock_crosscheck`. The stock plugin stands in the candidate's place so that its compile starts from the source build's autotune cache; `changed_vs_vr` in `identity.json` is then a statement about the two builds, not about autotuning. Report any difference in generated kernels to the user; the experiment uses the source build.
4. Model suite: select it under `references/MODEL_SUITE.md`:
   - `python3 tools/models.py select --build <v1 snapshot>` runs eligibility E1–E5 on v1, walks the fixed group order until each group has 2 models, and writes `inputs/model_suite.json`;
   - record its sha256 in `versions/v1/model_suite_manifest.json`;
   - then run the timing-shortcut check in `references/MEASUREMENT.md` §6 and report it to the user. Until the user approves the shortcut, time whole forward passes.
5. Baseline:
   - freeze the round-1 manifest now with `python3 tools/suite.py intake r01` (S1 then only verifies it);
   - compile and run every round-1 training workload and the model suite on v1 with `tools/run_workload.py` (`--side v1=<v1 snapshot> --out versions/v1/baseline`);
   - it checks each against the oracle and times it under `references/MEASUREMENT.md`.
   - A workload that already fails at v1 is listed in `versions/v1/known_failures.json` (`tools/gate_collect.py known-failures`). It is not silently dropped.
6. Noise floors, both reported to the user before round 1:
   - **Timing** (`references/MEASUREMENT.md` §11): `sbatch tacc/timing_noise.slurm` with `XLA_SNAP=v1` and `NOISE_OUT=<repo>/versions/v1/timing_noise`, on one small, one medium and one large round-1 workload, with at least one that launches several kernels per call. Its `timing_noise.json` says how far identical programs measure apart on this node, under each `ncu --clock-control` value, and what the gate's M5 rule would have concluded from them. The value in `config/experiment.json` → `timing.ncu_clock_control` (`base`, confirmed on 2026-11-25) is frozen with the config; do not change it yourself. If the probe on v1 disagrees with `references/MEASUREMENT.md` §11 (a false M5 flag under `base`, or an A/A deviation above 1%), STOP and report.
   - **Autotuning** (`references/MEASUREMENT.md` §9, rule 6): three compiles of the round-1 GEMM, convolution and attention workloads from empty caches; record whether the programs are identical. Then one seeded compile of each: it must reproduce its seed's program with `autotune_tuned_here` 0. If it does not, decision reuse is broken and no identity result can be trusted: STOP and report.
7. If the target or build is unsupported, STOP (CLAUDE.md stop conditions).

**For each round r (with current version v_r):**

**S1 INTAKE**
- Freeze `rounds/rNN/manifest.json` from `inputs/batches.json` with `python3 tools/suite.py intake rNN` (round 1: already done in S0). It holds:
  - the training families and shapes of the round's corpus batch, with pairing-table entries and contract sha256;
  - the round-evaluation spec: families, seed and shape count.
- Do **not** generate or read the evaluation shapes yet. `tools/suite.py make-eval` generates them later, at freeze time.

**S1b PAIR (when a round family has no A100 measurement yet)**
- A family whose pairing-table `status` is `unpaired` has a contract and shapes but no numbers. Pair it on the A100 before triage, with `tools/pair.py` (`references/EXPERT_EVIDENCE.md` §4, commands in `references/TOOLS.md`):
  1. G1: build the family's expert wrapper for sm_80, out of tree, with no source change to the expert;
  2. G2–G5: for every training shape, check the expert, the fast references and XLA v_r against the oracle, and time them all in one ABBA session;
  3. write `rounds/rNN/pairing/<family>.json` and the round's `rounds/rNN/pairing/pairing_table.json` with ratios and outcome labels.
- `inputs/` stays frozen; pairing results are round records.
- A family that fails G1 or G2 with its first expert unit gets one more corpus unit of the same family, after a ledger record that says why. Do not build every unit to pick the fastest.
- Show the pairing table to the user before triage. Families labelled `parity` or `XLA fastest` are regression checks, not training material.

**S2–S4 TRIAGE**
- Run `/xla-expert-triage` on the round's training families. It writes:
  - `rounds/rNN/diagnosis.md`;
  - `rounds/rNN/gaps.json`;
  - `rounds/rNN/tuning_opportunities.md`.
- If `config` → `checkpoints.after_triage_before_implement` is true, stop. Show the user the gaps and the proposed interventions, and wait.
- If it is false (the XLA part since 2026-11-25, on the user's instruction), show them the same things in a progress message and go on to S5 without waiting.

**S5 AUDIT**
- Run `/xla-ir-review` for any proposal that changes HLO, op semantics, verifiers, serialized protos or a compiler policy beyond a local heuristic. The scorer runs with `--stage design`.
- `REJECT_DESIGN` ends that proposal.

**S6 IMPLEMENT**
- One active patch at a time, in an isolated branch `rNN/cK-<slug>` of the XLA clone, cut from the v_r commit. Follow `xla/AGENTS.md`.
- At most `max_candidate_patches_per_round` candidates per round, and at most `max_build_fix_attempts_per_candidate` build-fix attempts each.
  - **A build-fix attempt** is a change made because a dev build or dev test of the candidate failed (a compile error, a failing Bazel test), followed by a new build.
  - These do not count: the first build; commits that add planned tests, comments or documentation with no failure before them; and reruns of an unchanged tree after an environment problem (record those in the ledger).
  - Record the count, and the failed step that started each attempt, in the S6 ledger record.
- Run every build and test of this stage with `tools/build_and_test.py --phase dev`. It records them under `candidates/cK/s6_dev/`, where the build-fix attempts are counted. M1 never reads them.
- Add positive and negative tests next to the change (`xla_cc_test` with HLO in `R"hlo(...)hlo"` strings; `xla_test` when a GPU is needed).
- Never change the oracle, the inputs, the harness or other tests to make a patch pass.
- State in the proposal whether the patch **changes autotuning** (backends, configuration tables, search space, cost model, autotuner code). If it does, every gate measurement of this candidate uses `--fresh-autotune` (`references/MEASUREMENT.md` §9).
- **Development check before the freeze (required):** run `tools/run_workload.py --steps check` with the v_r and candidate sides on every training workload of the gap's families, normal and scaled kinds. Write the records under `candidates/cK/s6_dev/`. This is correctness only, on training data only; the evaluation set stays sealed. A failure is fixed (one build-fix attempt) or sent back to S5.
- **A design defect found here** (the design is wrong, not just the code): go back to S5 with a revised proposal `<id>_revN` and review it again. This is allowed only while the evaluation set is sealed, and only on training evidence. At most `max_design_revisions_per_candidate` revisions; a revision is not a build-fix attempt.
- **A latent bug** that the patch exposes in v_r and needs fixed goes into the same candidate. The report lists it as a separate finding (`references/MERGE_GATE.md` §8).
- Record the patch sha256 and the changed files.

**S7 VALIDATE**
- Run `/xla-validation-gate`. It freezes the candidate, opens the round evaluation set, and evaluates M1–M7.
- M4 computes both its speed and its capability condition by a fixed rule (`references/MERGE_GATE.md` §7). There is no path to choose.

**S8 DECIDE**
- The outcome is exactly one of `REJECT`, `NEEDS_EVIDENCE` or `ELIGIBLE_FOR_HUMAN_REVIEW`.
- Report it to the user with the decision template in `references/MERGE_GATE.md` §6.
- Only an explicit approval moves on to S9. Otherwise the version stays v_r and the branch is kept as evidence.
- **What the user is given to choose from** (their instruction of 2026-11-25). When the round's candidates are decided, or its limits are reached, put them side by side before asking for a merge decision. For each candidate:
  - the strategy in one or two plain sentences, and the gap it answers;
  - the modification: the files changed, the size of the diff, the rung of `references/XLA_INTEGRATION.md` §9, and whether it changes autotuning;
  - the speed-ups: the M4 geomean with its interval on the round-evaluation set, the best and the worst workload, and the ratios against v_r and against v1 on the cumulative suite and the model suite;
  - M1 to M6, each with its result, and the decision;
  - what it costs: build-fix attempts, jobs, GPU hours and service units;
  - what is not established.
  Say which candidates exclude each other (all are cut from v_r, so merging two needs a rebase and a new gate run), and give a recommendation with its reason. The user chooses; nothing is merged before.
- After a `REJECT`, a revised candidate needs a new round evaluation set, because the opened one has become validation data (PROTOCOL §2).
- After a recorded rule change, the user may ask for an unchanged candidate to be judged again: a repeated gate run under `candidates/cK/gate_runN/` with a new evaluation set (PROTOCOL §2).
- Usage checkpoint: `python3 tools/usage.py checkpoint --event "S8 rNN cK <outcome>"` (`references/USAGE_ACCOUNTING.md` §4).

**S9 INTEGRATE (only on approval)**
1. Create v_(r+1) = v_r + patch as a new commit on the evolving branch `evolve/main`, and tag it `v<r+1>` (local refs).
2. Rebuild from that tag and snapshot (`tacc/build_xla.slurm` with `XLA_REF=v<r+1>`).
3. Rerun the **full cumulative suite** (oracle and timing).
4. Run `tools/register_version.py v<r+1>`.
5. Append any reviewed kernel regressions to `known_regressions.json`.
6. Usage checkpoint: `python3 tools/usage.py checkpoint --event "S9 v<r+1>"`.

**S10 CLOSE**
1. Add the round's training workloads and the opened round evaluation set to `suite/cumulative.json`, whatever the outcome.
2. Write `rounds/rNN/report.md`.
3. Usage checkpoint: `python3 tools/usage.py checkpoint --event "S10 rNN"`.
4. Move to the next round, or stop when the batches run out or the user says so.

**FINAL**
- Freeze the last version.
- Run `/xla-generalization-eval`.
- Usage checkpoint: `python3 tools/usage.py checkpoint --event FINAL`.

## Token and time accounting

The final plots need cumulative tokens and active evolve time at each version and candidate (`references/USAGE_ACCOUNTING.md`).
- **Never estimate or hand-write token counts or durations.** `tools/usage.py` derives them from the session transcripts.
- **Checkpoints:** after S8, S9, S10 and FINAL, as listed in those stages.
- **Labels:** whoever works in the main session runs `python3 tools/usage.py label <review_qa|admin|framework>` before work that is not part of a stage, and `label evolution` before stage work resumes. A run agent's own transcript always counts as evolution.
- **Retention:** keep every version and candidate snapshot, rejected ones included, until FINAL. Experiment 1 measures them.
- Time spent waiting in the Slurm queue is not agent work; record each job's queue wait and run time in the ledger so that it can be reported separately.

## Evidence routing

| Symptom | Default route |
|---|---|
| XLA slower, expert mechanism readable, an existing option closes it | Tuning opportunity: record it, no patch |
| XLA slower, expert mechanism readable, no option closes it | Compiler policy, analysis, pass or emitter change (smallest rung) |
| XLA cannot compile, or produces wrong results | Legality or lowering fix; minimized reproducer first |
| XLA already calls the vendor library and matches the expert | Not a gap: regression check |
| Only a vendor library is fast (unreadable gap) | No mechanism claim; at most a hypothesis to test |
| More kernels or materialized intermediates than the expert | Fusion policy hypothesis (P3), not tile tuning |
| The expert fuses what XLA sends to a library call | Backend-selection or fusion-kind hypothesis (P4), not the emitter |
| Gap appears only at some shapes | Look for a shape-class rule (alignment, size); never a shape table |
| A difference between two compiles of the same module | Autotune noise until `--fresh-autotune` repeats show otherwise |
| A time difference inside the A/A deviation of this node | Timing noise until a re-measurement repeats it (`references/MEASUREMENT.md` §11) |
| A correctness failure that is already in the StableHLO (a frontend rounding order, a dtype choice) | Frontend: record it and report it to the user; no compiler patch (`references/XLA_INTEGRATION.md` §2) |

## Budget and stopping

- Respect the per-round limits in `config/experiment.json`.
- Stop a round early, and say so, when no gap reaches the M3 reach bar or every candidate is rejected.
- A round with zero accepted patches is a valid result.

## Completion report (each round)

The round report covers:
- the round, its corpus batch and the families;
- v_r's SHA;
- the pairing outcome per family;
- the gaps found, with their evidence class;
- tuning opportunities;
- each candidate's mechanism, diff summary, M1–M7 results and decision;
- the worst per-workload ratio against v_r and against v1;
- build and search effort, with Slurm job ids, queue waits and service units used;
- what is not established.

Label negative and inconclusive outcomes plainly.
