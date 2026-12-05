# How the IREE skills were designed: from CAKE and the 1117 deck to skills v2

This note explains how we turned two sources into the Claude Code skills in this repository:
- the CAKE paper;
- the 1117 project-meeting deck (`decks/1117_project_meeting_v2_Boris.pptx`).

It covers what each skill does, why it is set up that way, and how the merge gate is defined. It is written for teammates who will build the same kind of skills for Triton and XLA.

The skills themselves are the authority. If this note and a skill disagree, the skill wins, and this note should be fixed.

---

## 1. Starting points

### 1.1 CAKE (Ye et al., arXiv 2608.12629)

CAKE co-evolves kernels and a kernel compiler. The ideas we adopted:

| CAKE idea | Where it is in CAKE | What we took |
|---|---|---|
| Two nested loops: candidate kernels evolve inside; the compiler harness evolves outside, driven by capability gaps | Figure 1 | Rounds of evidence, then a gated compiler patch |
| Bottom-up evolution: production kernels → recurring gap → revise compiler → port and validate → repeat | Figure 2, Appendix A | Expert kernels are the evidence; one change must cover a recurring gap, not one kernel |
| Two evidence paths: kernels and hardware specs show missing primitives; failed candidates show missing checks or cost-model errors | §3.2, Figure 4 | Evidence routing in the orchestrator |
| The workload reference is the authority. Fast vendor code can serve as a black-box timing baseline | §4, §5 | External float64 oracle; "readable" vs "unreadable" gaps |
| Compiler changes go through corpus tests and **human merge gates** | §3.2 | The user approves every merge |
| Design principles P1–P8 for new IR | Appendix B.1 | The `/iree-ir-review` rubric |
| Static checks are coverage-bounded | Appendix C | "Not run" means `NEEDS_EVIDENCE`, never a pass |

**The key difference.** CAKE builds a specialized IR bottom-up. We evolve a mature, multi-layer compiler (IREE) and prefer the smallest sufficient change, in this order:
1. tuning spec;
2. narrow heuristic or analysis;
3. pass;
4. existing dialect extension;
5. new dialect.

A new op needs evidence of reuse beyond one workload.

### 1.2 The 1117 deck

The deck defines the framework, independent of IREE:

- **Slide 1, hypothesis.** Expert GPU kernels encode optimization patterns. An agent can distill them into reusable compiler transformations that improve a compiler step by step.
- **Slide 2, evidence.**
  - Each expert kernel K_i has a provenance and is aligned with an operator **workload contract**: semantics, shape, dtype and tolerance.
  - The compiler is frozen at **v1**. Its output for the same PyTorch workload is K'_i(v1).
  - Expert kernels tuned on other GPUs are design evidence. Their timings are never compared across devices.
- **Slide 3, five stages:** Inspect → Diagnose → Attribute → Implement and validate → Merge or reject. The notes add: *"If the gap is achievable through existing tuning knobs, classify it as a tuning opportunity rather than a missing compiler capability."*
- **Slide 4, progressive batches.**
  - Kernel batches K_1, K_2, … drive gated revisions v1 → v2 → v3. A rejected candidate leaves the version unchanged.
  - Tests before a merge are the current batch plus the **cumulative regression suite**.
  - The merge gate has four parts: correctness, aggregate gain beyond noise, a hard per-workload slowdown limit, and review of slower dispatches inside faster models.
  - The notes say all limits are measured against frozen v1.
- **Slide 5, experiments.**
  1. Progressive gains G(v) over v1 on a fixed suite.
  2. Retention and regressions.
  3. Generalization to held-out shapes and operator families.

### 1.3 The 1031 skills

The first skills were written on 2026-10-31 and are kept in tag `snapshot-1117`, folder `skills_1031/`:
- one agent, run as a sequential state machine;
- four skills: orchestrator, evidence triage, IR review, validation gate;
- an external oracle and an append-only ledger;
- `REJECT` vs `NEEDS_EVIDENCE`;
- human approval before merge.

They were built around **one experiment and one candidate patch**, with IREE's own IR and profiler output as the evidence. They predate the deck's expert-kernel and batch framing.

---

## 2. What three rounds with the 1031 skills taught us

All three rounds ran on IREE v1 = upstream `5f72e26ac2`, on an RTX 5060 Ti (sm_120). Numbers are from the 1117 deck (slide 6 and its notes).

| Round | Change | Result | Lesson for v2 |
|---|---|---|---|
| 1 (exp002) | sm_120 K-tile seed in the GEMM config table | 1.13× on 5 sealed shapes. **Rejected:** one standalone f8 GEMM (1000³) ran at 0.81× | An aggregate gain can hide a large single-workload loss. A hard per-workload limit is needed |
| 2 (exp004) | A pass that guards masked loads | 1.65× on 24 sealed shapes. **Rejected:** a standalone f16 GEMM ran at 0.70×, and a whole class of shapes was slower | The rules behind it came from synthetic shapes. Evidence should come from real kernels |
| 3 (exp005) | A fixed-width fast path for the thread loop of f32 contractions whose N is not a tile multiple | 3.04× geomean on 24 sealed shapes (95% CI 2.05–4.69), none slower. Whole models up to 1.64×. But 4 of 79 rewritten 1×1-conv dispatches were slower inside faster models | A slower dispatch inside a faster model needs a review path, not automatic rejection |

**A process lesson from round 3.**
- `results/experiment_005/fast_path/decision.md` records REJECT under the gate registered before measurement.
- The deck shows ACCEPT under a two-level gate decided on 2026-11-17, **after** the measurements existed.
- The patch was never merged.
- Lesson: the gate must be fixed **before** any candidate is measured. In v2 the gate parameters sit in `config/experiment.json`, frozen before round 1.

**Infrastructure lessons:**
- Two parallel CUDA builds exhausted the 48 GB host and crashed WSL. Every heavy step now runs in a memory-capped scope, one at a time.
- A whole-model workload can fail on v1 itself: in round 3, one model failed to compile on v1 and another disagreed with PyTorch on v1. Known v1 failures must be listed, not silently dropped.

---

## 3. From the deck and the lessons to the v2 design

| Topic | 1031 skills | v2 skills | Why |
|---|---|---|---|
| Unit of work | One experiment, one candidate | One **round** r: batch K_r → triage → 0 to 3 candidates → gate → v_(r+1) or unchanged | Deck slide 4 |
| Evidence | IREE's IR and counters | The **expert kernel side by side with IREE's output** under one contract (the pairing table) | Deck slides 1–2; CAKE Figure 2 |
| Stages | preflight, corpus freeze, triage, proposal, audit, implement, validate, decide | Inspect, Diagnose, Attribute, Implement and validate, Merge or reject | Deck slide 3 |
| Tests before merge | The experiment's train and holdout cases | Current batch + cumulative regression suite + model suite | Deck slide 4 |
| Gate | Per-case rule, later a two-level gate vs v1 | M1–M7, against **both** the previous version v_r and v1 (§6) | Rounds 1–3; discussion on 2026-11-23 |
| Versions | One candidate branch | A registry of frozen versions v1, v2, … with source SHA and binary hashes | Experiment 1 needs every version re-measurable |
| Held-out | Per-experiment holdout | Three data tiers (§5); the hidden held-out lives outside the repository | Deck slide 5, Experiment 3 |
| Final claims | Not defined | Experiments 1–3 in their own skill, run once after the final freeze | Deck slide 5 |

**Kept from 1031:**
- one agent and a serialized state machine;
- the external oracle;
- the append-only ledger;
- `NEEDS_EVIDENCE` vs `REJECT`;
- the smallest-change ladder;
- the P1–P8 audit;
- human approval;
- "opening an evaluation set freezes the candidate".

---

## 4. The skills one by one

| Skill | Role | Main rules |
|---|---|---|
| `iree-coevolution` | Orchestrator. `S0 SETUP` once, then rounds `S1 INTAKE` … `S10 CLOSE`, then `FINAL`. State in `STATE.json`; every transition is a ledger record | One active patch at a time. At most 3 candidates per round. An evidence-routing table decides where each symptom goes |
| `iree-expert-triage` | Inspect, Diagnose, Attribute | See below |
| `iree-ir-review` | Design audit before any implementation that changes IR or compiler-policy semantics | P1–P8 scores with linked evidence. Hard gates. A new section for capability additions, such as a missing lowering. Ends in `REJECT_DESIGN`, `REVISE_DESIGN` or `READY_FOR_IMPLEMENTATION`, never "merge" |
| `iree-validation-gate` | Evaluates a frozen candidate | Freeze → build and tests → open the round evaluation set → oracle → identity check → ABBA timing vs v_r and v1 → `tools/evaluate_gate.py` → raw-log review → `decision.md` |
| `iree-generalization-eval` | Experiments 1–3 | Refuses to run until the final version is frozen. The held-out set is copied in only after the user releases it |

**`iree-expert-triage` in detail:**
- **Inspect:**
  - read the expert source and write mechanism notes: tiling, staging, pipelining, layout, fusion, launch configuration, special instructions;
  - dump IREE's phases for the same contract.
- **Diagnose:** a gap qualifies only if it recurs on ≥ 2 workloads, or is one severe capability gap. It must be located at the **first IREE phase whose output diverges** from what the expert does.
- **Attribute:**
  - try existing knobs first; a knob that closes the gap is recorded as a **tuning opportunity**, not patched;
  - otherwise choose the lowest rung of the ladder and name one experiment that could disprove the diagnosis.

**Why the first-divergent-phase rule.** IREE decides in several places: dispatch formation, configuration, and codegen. A difference seen in the final PTX may have been decided much earlier. Fixing it at the last layer gives a patch that is fragile and does not transfer.

**Why tuning opportunities are not patched.** Deck slide 3 says so, and a patch that only sets a value the compiler already exposes is per-workload tuning, not compiler evolution.

**Human checkpoints.**
- Before every merge: always.
- After triage, before building: on by default, so the user can stop a wrong diagnosis before compute is spent.
- Release of the held-out set: by the user.

---

## 5. Data tiers and the hidden held-out set

| Tier | Content | Visible to the agent | Used for |
|---|---|---|---|
| Training | Families and shapes of batch K_r, from the pairing table | From round r on | Triage and design |
| Round evaluation | New shapes of the round's families, generated by a fixed seed from each contract | Only after the candidate is frozen; opening it freezes the candidate | Gate conditions M3 and M4 |
| Hidden held-out | Whole families plus new shapes, never in any batch | Only after the final freeze, when the user releases it | Experiment 3 only |

**How the held-out families were drawn.**
- The draw was made on 2026-11-23, before any Phase 2 pairing result was read.
- It is stratified: the B and F families were grouped into five coarse operator categories, and one family was drawn per category with a fixed seed. That holds out 5 of 27 families, about 19%.
  - The user chose 15–20%. 25% would have left too little training material.
  - Stratification keeps every operator category represented.
- **Replacement rule:** if a drawn family fails to compile or fails the oracle on IREE v1, it cannot measure a speedup. It is replaced by the next family in its category's recorded draw order.
- The split file lives outside this repository.
- Held-out families are removed from the pairing table before it is given to an agent session.
- **This repository does not say which families are held out.**

**Why three tiers and not two.** The round evaluation set protects each merge decision from overfitting to the training shapes. Over many rounds, though, the agent sees the evaluation sets of earlier rounds; they join the cumulative suite. So only a set that was never seen, including whole operator families, can support a generalization claim.

---

## 6. The merge gate

### 6.1 Conditions (`references/MERGE_GATE.md`, accepted by the user on 2026-11-23)

| # | Condition | Failing it means |
|---|---|---|
| M1 | The compiler builds; lit tests, new tests for the patch, and negative tests pass | REJECT |
| M2 | Every required workload passes its external oracle: current batch, cumulative suite, model suite. Failures already listed for v_r are excluded and reported | REJECT |
| M3 | **Reach:** generated code changes for workloads in ≥ 2 families, or on ≥ 5 round-evaluation shapes | Recorded as tuning, not compiler evolution |
| M4 | **Aggregate gain vs v_r** on the changed workloads of the round evaluation set: geomean ≥ 1.02, and bootstrap 95% CI lower bound > 1.0 | REJECT |
| M5 | **Hard limit** for every standalone kernel and every whole model: t_cand / t_vr ≤ 1.05 **and** t_cand / t_v1 ≤ 1.05 | REJECT, if it reproduces |
| M6 | **Dispatch review:** a dispatch more than 5% slower inside a model that is not slower passes only if IR plus a controlled experiment explain it and it is entered in `known_regressions.json`. A listed regression may not get more than 5% worse | REJECT |
| M7 | The user approves | Not merged |

**Supporting rules:**
- **Noise rule for M5:**
  - a workload is flagged only when both ABBA halves exceed the limit;
  - a flagged workload is re-measured in a fresh run and rejects only if the slowdown reproduces;
  - for kernels under 10 µs, the difference must also exceed a resolution floor.
- **Identity skip:** a workload whose generated executables are byte-identical to v_r cannot have regressed, and is not re-timed.
- **Capability path:** when a patch exists to make failing workloads work, M4 is replaced by "≥ 2 round-evaluation workloads that failed at v_r now pass the oracle". M5 and M6 still apply.
- **Timing:**
  - cold-cache kernel time is primary;
  - warm is also measured where it matters (§7);
  - a warm-only regression goes to review, not to automatic rejection.
- **Decision precedence:**
  1. any failure → `REJECT`;
  2. otherwise reach below M3 → `TUNING_ONLY`;
  3. otherwise missing evidence → `NEEDS_EVIDENCE`;
  4. otherwise `ELIGIBLE_FOR_HUMAN_REVIEW`.

`tools/evaluate_gate.py` computes M1–M6 from the candidate's records and has unit tests. M7 is never automated.

### 6.2 Why the limit is checked against both v_r and v1

The deck's notes measure all limits against v1, so that small slowdowns cannot compound across rounds. On 2026-11-23 the user asked whether v3 should instead be compared with v2. The answer was: compare with both, because each reference alone leaves a hole.

Example, one kernel, v1 = 100 µs.

| Gate reference | What it lets through |
|---|---|
| v1 only | v2 makes the kernel 50 µs (accepted). v3 makes it 105 µs: 2.1× slower than v2, but within 1.05 × v1, so it passes. **The gain of an accepted revision is silently given back** |
| v_r only | Every round may lose up to 5%. After five rounds the kernel can be 1.05⁵ ≈ 1.28× slower than v1. **Slowdowns compound** |
| Both | Neither can happen |

The aggregate (M4) is measured against v_r, because the question there is whether *this* patch adds a gain. G(v) against v1 is still reported for Experiment 1, but it does not gate.

The user also asked whether "compare with the previous version" limits how much a version may improve. It does not. The 5% bound limits **regression** only.

### 6.3 Why each other condition exists

- **M3, reach:** separates compiler evolution from per-workload tuning. This is the project's core distinction (A vs B in the project contract).
- **M4, CI over workloads:** the gain must exceed noise and must not come from one outlier. The CI is computed over workloads, the unit we want to generalize over.
- **M5, hard limit:** rounds 1 and 2 were rejected for single-kernel losses that the aggregate hid.
- **M6, review path:** round 3 showed that a real, explainable trade-off can exist: slower conv dispatches in models that were faster overall. Rejecting it automatically would block good patches. Accepting it silently would hide debt. The known-regressions list makes the debt explicit and stops it from growing.
- **Identity skip:** most workloads are untouched by a narrow patch. Re-timing them only adds noise and time.
- **Capability path:** some gaps are failures, not slowness. An example is FP8 block-scaled GEMM, which fails to compile on IREE v1. Making it work has no speedup to measure.

---

## 7. Measurement choices (`references/MEASUREMENT.md`)

- **Kernel time** comes from `ncu` (`gpu__time_duration.sum`). It is the sum of the kernels one call launches; a model's time is the sum over one forward pass.
- **Cold is primary:** `--cache-control all` flushes caches before every kernel, which is stable and reproducible. Its known bias is that it penalizes workloads made of several kernels.
- **Warm is also measured** when either side launches more than one kernel per call, or when the data is ≤ 32 MiB (it fits in the L2). A result that differs between cold and warm is marked `depends on cache state`.
- **ABBA order.**
  - Half A is v1, v_r, candidate; half B is the reverse.
  - Each half has 3 warm-up and 10 timed calls.
  - Per-half ratios feed the noise rule.
- **GPU idle check** before every timing step. Nothing is ever timed during a build.

---

## 8. The model suite (`references/MODEL_SUITE.md`)

The gate also checks whole networks. We first considered the 14 models of the round 3 check, and **rejected that set**:
- 13 of them were chosen because the round 3 patch changed them, so the set is biased toward that patch;
- two of them already fail on v1.

**The rule the user accepted on 2026-11-23:**
- **Source:** KernelBench level 3, problems 1–50, at a pinned commit.
- **Eligibility,** checked once on v1 before any candidate exists:
  - imports with the fixed pipeline;
  - v1 compiles it within 1800 s;
  - v1 passes the oracle;
  - fits 8 GiB host and device, halving the batch at most 3 times;
  - ≤ 2000 kernels per forward pass.
- **Selection:**
  - the 50 problems are in 7 fixed architecture groups, each in a seeded order drawn before any check;
  - take the first 2 eligible models per group, so at most 14;
  - the suite never changes during the experiment.
- **No operator-based exclusion.** Some models contain operators of held-out families. Excluding them would tell the agent which families are held out, and would leave regressions on those operators unguarded.
- **Usage restriction:**
  - model-suite data may block a merge or explain a regression;
  - it is never training evidence for triage or proposals;
  - models have no expert reference, so the suite shows a change's effect, never a gap.
- **Exposure audit:** after the held-out release, every accepted patch's motivating workloads and changed model dispatches are listed. The user marks those that touch held-out families, and they are reported with Experiment 3.
- **Timing shortcut, not yet validated.** Under cold timing, reusing earlier times for byte-identical dispatches may be valid. It is checked on two models in S0 before the user decides; until then whole forward passes are timed.

---

## 9. Inputs from the expert pairing study

The agent does not search for or pair expert kernels itself. That was done once, outside the agent loop. The process is in `docs/KERNEL_CORPUS_TO_WORKLOAD_CONTRACTS.md`.

The agent receives `inputs/pairing_table.json`, with training families only. Per family it holds:
- the contract and oracle;
- the expert source and its provenance and `tuned_for`;
- per-shape gate results;
- cold and warm times;
- ratios and an outcome label.

**Outcome labels and why they matter for triage:**
- **`gap, readable`:** IREE is ≥ 1.25× slower than the fastest reference, and the expert itself is not weak there. This is training material, because the expert source shows a way to close the gap.
- **`gap, unreadable`:** only a black-box reference (cuBLAS, cuDNN) is fast. No mechanism claim can be made from it.
- **`parity`, `IREE fastest`, and the flag `IREE beats expert`:** these are not gaps. They are still useful as regression checks.
- **IREE v1 compile or oracle failures** are listed as capability-gap evidence.

The user decided that the new session uses this table directly and does not redo the pairing.

---

## 10. Experiment settings (confirmed)

These were proposed as defaults and confirmed by the user on 2026-11-23. They are in `config/experiment.json`:

| Setting | Default |
|---|---|
| Families per round | 4 |
| Round order | Fixed-seed shuffle, stratified by category |
| Evaluation shapes per family | 6 |
| Candidate patches per round | At most 3 |
| Build-fix attempts per candidate | At most 3 |
| Checkpoint after triage | On |
| Tuning opportunities | Recorded only, no patch |

The merge gate, the timing rules and the model-suite rule are fixed.

---

## 11. What carries over to Triton and XLA

The skills stay IREE-specific on purpose. Mixing stacks would cost accuracy and efficiency in our own experiment. This table marks what transfers:

| Part | Transfers as is | Needs your stack's version |
|---|---|---|
| Project contract: one agent, external oracle, append-only ledger, `NEEDS_EVIDENCE` vs `REJECT`, human merge approval | ✓ | |
| Round structure, three data tiers, held-out procedure | ✓ | |
| Merge gate M1–M7, noise rule, identity skip, capability path | ✓ (re-tune thresholds for your GPU's noise) | |
| P1–P8 design audit | ✓ | |
| Workload contracts and pairing method | ✓ | Expert builds for your GPU (see the corpus doc) |
| Triage procedure (mechanism notes, first divergent phase, tuning-knob check) | The procedure | The phase names, dump flags and tuning mechanisms of your compiler |
| `references/IREE_INTEGRATION.md`, compile and run commands, `third_party/iree` | | ✓ |
| Measurement with ncu | ✓ on NVIDIA GPUs | Cache sizes and the warm-timing threshold for your GPU |
| Model suite rule | ✓ | Its eligibility checks use your stack's import path |

---

## 12. Status (2026-11-23)

- **Written:**
  - the 5 skills;
  - references for protocol, merge gate, model suite, measurement, expert evidence, IREE integration, CAKE mapping, the rubric and the tools (`references/TOOLS.md`);
  - config, with every setting confirmed;
  - the training-only `inputs/`: 22 families with opaque IDs, of which 2 are capability-gap families (IREE v1 fails to compile them, or fails to finish within the run limit), and 5 batches;
  - the fixed tools: `run_workload.py` (compile, oracle, kernel count, ABBA timing under ncu, identity), `gate_collect.py`, `build_and_test.py`, `models.py`, `snapshot_build.py`, `preflight.py`, `suite.py`, `evaluate_gate.py` and `register_version.py`, with 56 unit tests.
- **Dry run** (2026-11-23, on a scratch copy, two training families, a no-op candidate whose binaries equal v1):
  - S0 steps, the v1 baseline, a model-suite selection on a shortened order, two candidates with two evaluation sets, collect and evaluate all ran;
  - baseline times reproduced the pairing study within about 1%;
  - `iree-compile` output was byte-identical across repeated compiles and across copies of the same binaries;
  - the first candidate exposed three harness faults, fixed before any real round:
    1. a workload that failed to compile on both sides counted as changed;
    2. an evaluation shape failing at v_r in the same gate run counted as a new M2 failure;
    3. evaluation sets opened for earlier candidates still counted as the current evaluation set;
  - after the fixes the gate returned `TUNING_ONLY`, the expected decision for a no-op candidate.
- **First run** (2026-11-23, a fresh agent that read only this repository, in a separate clone): S0 and round r01 intake and triage, stopped at the `after_triage_before_implement` checkpoint for the user's review.
  - It met four tool problems: the model-suite selection mislabelled out-of-memory kills and import errors (two problems), there was no tool for the §6 per-dispatch check, and there was no way to time a knob or an edited IR. All four are fixed (`tools/models.py`, `tools/dispatch_timing.py`, the `exp` side of `run_workload.py`).
  - The §6 timing-shortcut check failed for one of the two models, so whole forward passes are timed.
  - Its unclear points in the skill text that had one obvious reading were fixed: where the S0 records go, the `evolve/main` branch and version tags, the `exp`-only experiment for capability gaps, and git for phase dumps. The rest are open questions for the user.
- **Round 1, first candidate** (2026-11-24): the topk lowering went through review, implementation and the gate. The gate said `REJECT`.
  - Under the capability path, none of the six drawn evaluation shapes failed at v1.
  - Most of its gains could not be timed against v1, because v1's check runs took 64 to 1637 s, beyond the 60 s timing rule.
  - The candidate passed the oracle everywhere. Where it could be timed, it was 2× to about 20,000× faster.
  - It also exposed a v1 code-generation race in the GPU topk configuration.
  - Afterwards the user added the reduced protocol and the run-limit lower bound (`MEASUREMENT.md` §7, §8), so that such gains can be measured.
  - The run also showed problems in the skills, and the user accepted a fix for each:
    - **M4:** it chose its gate path itself, and the two paths failed asymmetrically. M4 now computes both conditions by a fixed rule.
    - **Re-evaluation:** an unchanged candidate could not be judged again after a rule change; PROTOCOL §2 now allows a repeated gate run.
    - **Snapshots:** they still loaded the live build's libraries (HP-5).
    - **M1:** it counted development build failures.
    - **Design review:** the scorer's bar could not be met before implementation, so the agent overrode it twice.
    - **S6:** there was no rule for a design defect found during implementation, and no required development check on training data.
    - **Triage:** its experiment had no hardware-safety check, which let a racy kernel through.
    - **Wording:** background builds, the counterexample rule, and the expert comparison.

## 13. Decision log

| Date | Decision (by the user unless noted) |
|---|---|
| 2026-10-31 | First skills (1031) written |
| 2026-11-17 | Two-level gate vs v1 decided for the deck, after the round 3 measurements |
| 2026-11-23 | Overhaul the skills toward the deck and CAKE; restart from IREE v1 = `5f72e26ac2` in a new session |
| 2026-11-23 | The new session uses the pairing table as expert evidence and does not re-pair |
| 2026-11-23 | Merge gate M1–M7, against both v_r and v1, accepted |
| 2026-11-23 | Hidden held-out: stratified, 15–20% of families, one per category; drawn before the Phase 2 results were read |
| 2026-11-23 | Model suite by fixed rule (§8); timing shortcut must be validated first |
| 2026-11-23 | Repository layout: `main` holds the v2 skills; the 1117 state is tag `snapshot-1117` |
| 2026-11-23 | Experiment settings confirmed; families that fail at IREE v1 enter the batches as capability-gap material |
| 2026-11-23 | Families may share shapes; the skills are run by a fresh agent that reads only this repository |
| 2026-11-23 | Round 1 checkpoint: candidates in the order c1 = topk lowering, c2 = fp8 conversion on CUDA, c3 = warp reductions for lengths not a multiple of 32 (one family); the reach threshold stays; triage may read model-suite v1 records and compile model-suite workloads to predict reach |
| 2026-11-23 | The attention-backward family is retimed with every reference computing its own forward pass, so that its ratios do not overstate the gap |
| 2026-11-24 | Slow programs are timed with a reduced protocol: a program whose check run took more than 60 s gets 3 one-call samples, with no warm-up, no kernel count and cold only. A program that hit the 1800 s run limit gets a lower bound: its wall minus the longest passing check-run wall. Decided after the round-1 topk candidate, whose gains could not be timed against v1 |
| 2026-11-24 | After round 1's first candidate:<br>- M4 computes its speed and capability conditions by a fixed rule and passes when either holds; the capability condition never counts training workloads.<br>- An unchanged candidate may get a repeated gate run, with a new evaluation set, after a recorded rule change.<br>- Snapshots load their own libraries.<br>- M1 reads gate steps only.<br>- Design review is staged: before implementation the bar is 3.0, with planned execution gates allowed; after the tests it is 3.3.<br>- One design revision is allowed per candidate.<br>- A development check on training data is required before the freeze.<br>- Triage experiments must check hardware safety.<br>- Latent-bug fixes ride with the candidate that needs them.<br>- The expert comparison covers training shapes only.<br>- Also: the three extensions of the timing change (exemptions for failed sides, no timing for a failed candidate, no two-half dispatch split when a side is reduced). |
