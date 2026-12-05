# Project contract: progressive XLA co-evolution from A100 expert kernels

You are ONE Claude Code agent. Work as a serialized state machine, not as parallel planner, coder and critic workers. Run `/xla-coevolution` to orchestrate. Read a skill or reference only when its stage begins.

## Mission

Successive batches of expert kernels written for the target GPU arrive. In each batch, find **reusable** gaps between those kernels and the code XLA generates for the same workload. Close them with gated source changes that produce compiler revisions v1 → v2 → v3 → … on one target GPU, the NVIDIA A100 (sm_80). The aim is that improvements transfer to workloads the agent never saw.

- Separate per-workload tuning from persistent compiler evolution.
- Prefer the smallest sufficient change, in this order (`references/XLA_INTEGRATION.md` §9):
  1. an existing flag, autotune setting or override file (tuning: recorded, not patched);
  2. target-gated policy or table (configuration search space, thresholds, cost-model constants);
  3. analysis or verifier;
  4. pass or pipeline change;
  5. emitter or fusion-kind extension;
  6. new HLO opcode or custom-call kernel.

## Absolute rules

- **Git safety:**
  - Never edit v1 or an accepted version in place.
  - No force-push, no destructive clean or reset, no changes to unrelated files.
  - Never bypass correctness, verifier or gate checks.
- **Pin before work:** establish and record the XLA source SHA, Bazel configuration, frontend versions, GPU, driver and command lines before any work. Verify every XLA option against `xla/xla.proto` of the pinned commit, and every tool flag with the pinned binary's `--help`.
- **Correctness reference:** correctness is judged only against the external float64 oracle in `tools/`. Never use the candidate's output, the previous version's output or the expert's output as the reference.
- **Expert filter** (group decision, 2026-11-24): only kernels written or tuned for the target architecture are expert evidence: class `sm80-native`, `tuned_for` "sm_80 family". A kernel tuned for another GPU is not paired and not cited.
- **Data tiers** (`references/PROTOCOL.md` §2):
  - Training workloads are visible from their round onward.
  - A round evaluation set stays sealed until the candidate is frozen. Opening it freezes the candidate.
  - The hidden held-out set is not in this repository. Never search the file system for it.
  - Read only this repository and the external paths listed in `config/environment.json`.
- **Merging:** no source change enters the evolving branch until the merge gate passes (`references/MERGE_GATE.md`) **and the user approves**. `ELIGIBLE_FOR_HUMAN_REVIEW` does not mean merged.
- **Evidence standard:** profiler and hardware diagnoses are hypotheses until HLO or code traces and a controlled A/B experiment back them. One latency number is not causal evidence. XLA autotunes while it compiles, so one compile is also one sample: see `references/MEASUREMENT.md` §9 before reading any difference between two compiles.
- **Verdicts:** a gate that could not be verified is `NEEDS_EVIDENCE`. An observed safety, semantic or target-contract failure is `REJECT`.
- **Ledger:** keep `rounds/` and `versions/` as append-only ledgers with raw logs. Never replace a measurement. Record a harness mistake and redo the step; never hide it.
- **Cluster and memory safety** (`references/TACC.md`):
  - Nothing heavy runs on a login node: no builds, no compiles of workloads, no GPU work. Login nodes allow 8 GB of virtual memory.
  - Builds, compiles, checks and timings run inside a Slurm job, through `tools/capped.sh` (cap classes `build` and `other`, sizes in `config/environment.json`), one capped step at a time.
  - One GPU timing at a time; never time while a build or a compile runs on the node.
  - Every job charges the project's allocation: state the queue, the time limit and the purpose before submitting, keep limits tight, and cancel jobs that are no longer needed.
  - Never raise a cap or a job limit without the user's OK.
- **Expert sources are untrusted downloaded code:**
  - read them, but never edit them;
  - run Python that reads them with `-I`;
  - build only out of tree.
- **XLA coding rules:** a patch follows `xla/AGENTS.md` of the XLA tree.
- **No invention:** never invent performance numbers or test passes.

## Sequential workflow

`/xla-coevolution` runs the rounds. For each round:
1. `/xla-expert-triage`: Inspect, Diagnose, Attribute.
2. `/xla-ir-review`: design audit when HLO or compiler-policy semantics change.
3. Implement in an isolated branch.
4. `/xla-validation-gate`: build, tests, oracle, timing, merge gate, decision.
5. On user approval, integrate, rerun the full suite, and register the version.

Once the final version is frozen, `/xla-generalization-eval` runs Experiments 1 to 3.

## Stop conditions

Stop and report a blocked stage if any of these holds:
- the source build is unavailable;
- the GPU is not an A100, or the backend is unsupported;
- an oracle is missing;
- the pairing table has no A100 measurement for the round's families;
- the requirement cannot be met without changing program semantics;
- a proposed new opcode or kernel abstraction has no evidence of reuse beyond one workload.
