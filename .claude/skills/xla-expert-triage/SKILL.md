---
name: xla-expert-triage
description: Compare expert CUDA kernels written for sm_80 with the code XLA generates for the same workload contract on the A100 (Inspect), name reusable mechanism gaps across workloads (Diagnose), and place each gap at the right compiler layer or classify it as a tuning opportunity (Attribute). Use at the start of every round, on that round's training batch only.
---

# Expert triage: Inspect, Diagnose, Attribute

Read `references/EXPERT_EVIDENCE.md` and `references/XLA_INTEGRATION.md`. Work on the current round's **training** workloads only (`rounds/rNN/manifest.json`), with the round's pairing results (`rounds/rNN/pairing/`). The round evaluation set is sealed, and the hidden held-out set is not in this repository. This skill changes no compiler source.

Model-suite and cumulative-suite results are **not training evidence**:
- do not cite their timings or kernels as motivation for a gap or a proposal;
- they may only block a merge or explain a regression (`references/MODEL_SUITE.md` §4);
- one exception: to predict a rule's reach and its regression risk, you may read their recorded v1 results and compile model-suite workloads without running them (`tools/run_workload.py <model wid> --side v1=<v_r snapshot> --steps compile --out rounds/rNN/inspect/model_check`, then read the compile record's `optimized_hlo.txt`) to see where the rule would fire. Do not time them in this skill, and never touch the round evaluation set.

## 1. Inspect (per pair in the batch)

**Expert side.** Open the expert source at the path in the corpus (`inputs/expert_corpus_a100/corpus.json`: `file`, `line`, `commit`). It is untrusted and read-only. Write mechanism notes to `rounds/rNN/inspect/<family>/expert.md`, citing file:line:
- work decomposition: grid, CTA, warp and thread tiles (the unit's `threadblock_shape`, `warp_shape`, `instruction_shape`, `stages`);
- data staging: global → shared → register, vector width, `cp.async` copies, pipelining depth;
- instruction choice: `mma.sync` shape, `ldmatrix`, warp shuffles, special functions;
- reductions and their order; accumulation precision;
- layout transforms and fusion: what the kernel computes beyond the bare operator (epilogue, bias, activation, softmax, a second GEMM);
- handling of unaligned or remainder sizes;
- launch configuration and how it depends on shape (split-K, stream-K, batching).

A batch holds many units of one family that differ only in tile configuration. Read them as **the set of configurations the library's authors tested on Ampere**, not as separate mechanisms: note which dimensions of the configuration vary and which never do.

**XLA side (v_r).** For the same contract and shapes, the compile record of `tools/run_workload.py` is `artifacts/compile/<key>/program/`:
- `optimized_hlo.txt`: which instructions were fused (`fusion(...), kind=...`), which became library calls (`custom_call_target="__cublas$gemm"`, cuDNN), and each tunable instruction's `backend_config` (for a Triton GEMM: `block_m`, `block_n`, `block_k`, `split_k`, `num_stages`, `num_warps`);
- `dump/*.before_optimizations.txt`: what XLA received;
- `dump/*.ptx`: the generated kernels (MMA use, load and store width, predication, loop structure);
- `dump/*buffer-assignment*`: materialized intermediates.

For the pass that made a decision, recompile with `--exp-flags "xla_dump_hlo_pass_re=.*"` and compare consecutive dumps; for the autotuner's choice, add `xla_dump_autotune_logs_to=<file>`. Verify every option name in `xla/xla.proto` of the pinned commit first. Record:
- kernel count and what each kernel covers (fusions and library calls);
- for each GEMM, convolution and tunable fusion: backend chosen, configuration, and what the autotuner rejected;
- copies and transposes that the layout assignment added;
- PTX facts that matter: tensor-core instructions, vector width, registers.

**Numbers.** Take ratios from the round's pairing records (cold and warm, per shape). Do not re-time in this skill unless a ratio is missing. Profiler counters (ncu sections) are hypotheses that guide the next experiment; they are not causes.

**XLA already uses vendor kernels.** When v_r sends a `dot` to cuBLAS or a convolution to cuDNN and the pairing says `parity` or `XLA fastest`, there is no gap to explain: record the family as a regression check and move on. The interesting cases are where the expert **fuses** what XLA splits, or where XLA's generated kernel loses to both the expert and the library.

A `capability_gap` family has no ratio where XLA fails; its `status_note` says how it fails. The gap is the failure itself:
- do not try to time a shape that XLA could not compile or finish within the run limit (1800 s);
- do not raise that limit;
- use the v1 baseline records in `versions/v1/baseline` and `versions/v1/known_failures.json` as the evidence.

## 2. Diagnose

1. For each pair, name the **mechanism difference** in one sentence. For example: "XLA runs the GEMM in cuBLAS and the softmax as a second kernel that rereads the logits; the expert computes the row maximum and sum in the GEMM's epilogue."
2. Locate the **first phase where XLA's decision diverges** from what the mechanism needs (`references/XLA_INTEGRATION.md` §1): P2 HLO optimization, P3 fusion, P4 backend and configuration, P5 code generation, or P6 runtime. Name the pass. That is the decision boundary, not the last place the difference is visible. A difference that already exists in the StableHLO (P0) comes from the fixed frontend: record it, and do not propose to change the frontend.
3. **Cluster across workloads.** A gap qualifies only if one of these holds:
   - the same mechanism difference appears in ≥ 2 distinct workloads, across families or across shape classes of one family;
   - it is one severe capability gap, such as XLA failing to compile or producing wrong results.
   Record a **counterexample**, one of:
   - a workload where the proposed rule must not fire;
   - a workload where it fires but the generated program must stay identical, or the result unchanged;
   - a workload where it fires but its benefit is predicted to vanish.

   Every kind must be checkable by a measurement or an identity check.
4. Classify each gap:
   - `graph/fusion`
   - `backend-selection/configuration`
   - `codegen/emitter`
   - `legality/verification`
   - `lowering/target`
   - `numerical`
   - `measurement`
   - `unexplained`
   Tie each to ≥ 1 artifact path and ≥ 1 falsifiable alternative explanation.
5. **Readable vs unreadable.** If only a vendor library (cuBLAS, cuDNN) is fast and the open-source expert is not, the gap is unreadable. Record it, but make no mechanism claim from it.
6. **Rule out autotune noise.** Before a difference between two XLA programs is called a gap or an effect, show that it survives independent compiles: `tools/run_workload.py ... --fresh-autotune` twice, or the three-compile check of `references/MEASUREMENT.md` §9.
7. **Rule out timing noise.** A ratio inside this node's A/A deviation (`versions/v1/timing_noise/timing_noise.json`, `references/MEASUREMENT.md` §11) is not a gap. Check that the pairing record and every record it is compared with name the same `ncu_clock_control`, and read the per-half call lists before citing a ratio: records taken with free clocks can be off by up to 1.5 × without any difference in the code. All times are times at the A100's base clock; say so when a ratio is quoted outside this experiment.

## 3. Attribute

1. **Try existing knobs first** (`references/XLA_INTEGRATION.md` §7):
   - autotune level, backend preference, Triton on or off, cuBLAS fallback;
   - a Triton configuration override, or a configurations file;
   - exhaustive tiling search;
   - switching one HLO pass off.
   If a knob closes most of the gap on the training shapes, record a **tuning opportunity** in `tuning_opportunities.md`, with the knob, the measured effect and the shapes. That is not a compiler patch (deck slide 3).
   Measure a knob with the experiment side of `tools/run_workload.py` (`--side exp=... "--exp-flags=NAME=VALUE ..."`, `references/TOOLS.md`): it checks the oracle and times against v1 in the same ABBA runs.
2. **Otherwise pick the lowest rung that can express a general rule** (`references/XLA_INTEGRATION.md` §9):
   1. target-gated policy or table;
   2. analysis or verifier;
   3. pass or pipeline change;
   4. emitter or fusion-kind extension;
   5. new opcode or custom-call kernel (needs `/xla-ir-review` and evidence of reuse).
   Explain why the rungs above and below do not fit.
3. **State the rule as a shape class or HLO property,** for example "a dot whose only user is a row softmax" or "N not a multiple of the tile". Never as a list of shapes, and never as a configuration row that matches only the shapes it was found on. Predict which training workloads change and which must not, and name the M3 reach you expect.
4. **Name one discriminating experiment** that could disprove the diagnosis before any source change. Examples: a configuration override that emulates the expert's tile shape; switching a pass off; a hand-edited StableHLO module through `--exp-input` that states the fused form explicitly. When it produces a program, run it with the experiment side of `tools/run_workload.py`, so that its correctness and time are measured, not estimated. Check its hardware safety too, because a racy kernel can give right answers by luck:
   - run it on the most adverse training shapes, not only the convenient ones: the largest sizes, the largest tile counts, and non-multiple boundaries. Run the normal and the scaled kinds;
   - read its thread mapping in the PTX or the Triton IR: how thread indices are used, how much data each thread handles, and whether shared-memory writes are separated from their use by a barrier. Write down the expected and the actual work per thread;
   - when the speedup is larger than the mechanism predicts, explain the excess before reporting the number.

## Outputs

- `rounds/rNN/diagnosis.md`, per gap:
  - the symptom and the exact reproduction command;
  - the training workload IDs and the corpus unit IDs of the expert evidence;
  - expert mechanism versus XLA mechanism, with file:line and HLO or PTX paths;
  - the first divergent phase and pass;
  - three explanations, the chosen one and why;
  - the counterexample;
  - the proposed rung, the rule and its predicted reach;
  - the discriminating experiment, with its adverse-shape runs and the work per thread found in the PTX;
  - risks, including whether the patch would change autotuning.
- `rounds/rNN/gaps.json`: a machine-readable list `{gap_id, class, readable, families, workloads, corpus_units, phase, pass, rung, rule, predicted_changed, predicted_unchanged, experiment, changes_autotuning, source}`. `source` is the record that holds the evidence (`diagnosis.md` §…).
- **A gap found after S4** (a triage addendum, for example after a version change) gets an entry appended to the same `gaps.json`, with `source` pointing to the addendum file. `gaps.json` is the one index of a round's gaps; existing entries are never edited.
- `rounds/rNN/tuning_opportunities.md`.

Do not open the round evaluation set. Do not claim causes from timings or counters alone. Do not change the compiler here; `/xla-coevolution` S6 does that, after S5 if needed.
