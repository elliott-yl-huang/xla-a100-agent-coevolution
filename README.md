# Agent-driven evolution of the XLA compiler on an NVIDIA A100

A coding agent (Claude Code) reads expert CUDA kernels written for the A100 (CUTLASS, FlashAttention), compares them
with the code XLA generates for the same workload, names the gaps that recur across workloads, and closes them with
source patches to XLA itself. Every patch has to pass a statistical merge gate and a human review before it becomes the
next compiler version: v1 → v2 → v3 → v4.

This is the XLA part of a group final project for CS 395T (Foundations of Machine Learning for Systems Researchers),
UT Austin, Fall 2026. The method is inspired by CAKE, which co-evolves a kernel agent with its compiler
([Ye et al., 2026](https://arxiv.org/abs/2608.12629)). This repository covers only the XLA part.

**You are on branch `v2`: the second run** (250 kernels picked from the 1,000, five themed batches of 50). This is the run in the course report and the final presentation. The first run is on branch [`v1`](https://github.com/elliott-yl-huang/xla-a100-agent-coevolution/tree/v1).

> **Note.** A few records cited by the round reports of this run (the r02 and r03 gate decisions, the r03 and r04
> pairing tables, and the v3 and v4 version manifests) are still on the cluster and will be added in a follow-up commit.

## Two runs, two branches

| Branch | Expert corpus | Rounds | Versions merged into XLA |
|---|---|---|---|
| [`v1`](https://github.com/elliott-yl-huang/xla-a100-agent-coevolution/tree/v1) | 1,000 kernel units written for sm_80, mapped to 9 workload families. 7 families are trained on over 5 rounds, and 2 are a hidden held-out set | r01 to r04 closed, r05 in progress (2026-12-03) | **v2** sibling softmax fusion, **v3** TF32 + NHWC convolutions, **v4** cuDNN fused attention |
| [`v2`](https://github.com/elliott-yl-huang/xla-a100-agent-coevolution/tree/v2) | 250 of those units, chosen for likely gains, in 5 themed batches of 50 (transformer forward, training backward, convolution forward, dense GEMM, beyond dense GEMM) | r01 to r04 closed, r05 at the merge decision (2026-12-03) | **v2** fused attention forward, **v3** fused attention backward, **v4** int8 GEMMs on tensor cores |

Both runs start from the same XLA v1, `openxla/xla@97b8433b` (the commit that jax 0.12.1 ships), and run on an
NVIDIA A100-PCIE-40GB of TACC Lonestar6.

## Results

### Run v2 (branch `v2`)

| Round | Batch | What the agent changed in XLA | Merge gate (speed, geomean over the sealed evaluation shapes, 95% CI) | Outcome |
|---|---|---|---|---|
| r01 | transformer forward | attention compiled into one Triton kernel with an online softmax (a new fusion kind) instead of three kernels that pass the S × S scores through DRAM | 1.71× [1.53, 1.95], n = 10 | merged as **v2** |
| r02 | training backward | a fused attention backward | 2.26× [1.75, 2.92], n = 5 | merged as **v3** |
| r03 | convolution forward | 16-bit 3-D convolutions in channels-last layout | 1.70× [1.58, 1.84], but one earlier workload 7.2% slower | rejected (no-regression rule) |
| r04 | dense GEMM | int8 GEMMs folded onto int8 tensor cores, with a size bound and a K-tile guard | 14.6× [7.3, 27.6], n = 18 | merged as **v4** |
| r05 | beyond dense GEMM | int8 requantization kept inside its producer (s8-output cuDNN convolution, GEMM epilogue) | 2.01× [1.60, 2.53], n = 11 | gate checks pass, rejected on a design-plan check, waiting for the owner's decision |

On the fixed suite of 670 timed workloads (730 in total), the geometric-mean speedup over v1 is 1.023 at v2, 1.039 at
v3 and **1.244 [1.175, 1.325] at v4**. On the 72 workloads the changes actually reach it is **7.65× [5.48, 10.81]**,
and none of them is more than 4.4% slower. 727 of 730 workloads pass the float64 oracle, and the 3 failures already
failed at v1.

### Run v1 (branch `v1`)

| Round | Families | What the agent changed in XLA | Merge gate (speed, 95% CI) | Outcome |
|---|---|---|---|---|
| r01 | fp16 GEMM, attention forward and backward | the two softmax kernels of attention backward, which read the same scores, merged into one multi-output Triton fusion | 1.13× [1.06, 1.21] | merged as **v2** |
| r02 | fp16 Conv2d forward | TF32 tensor cores for convolutions whose operands are exact in TF32, in NHWC layout (XLA was upcasting fp16 to f32 and running FP32 SIMT kernels) | 2.17× [1.51, 3.04] | merged as **v3** |
| r03 | attention prefill forward | softmax attention rewritten into XLA's existing cuDNN flash-attention call instead of three kernels | 1.98× [1.80, 2.19] | merged as **v4** |
| r04 | f32 GEMM, grouped fp16 GEMM | a grouped-dot rewriter for per-group matmuls followed by a concatenate | 1.22× [0.82, 1.66] | rejected (the interval crosses 1.0) |
| r05 | transposed Conv2d | in progress | | |

Against v1, v4 runs the attention forward-and-backward family 1.16× faster, the convolution family 1.87× faster and
the attention prefill family 2.03× faster (geometric means over each family's timed shapes).

Every number above comes from a record in `rounds/` or `versions/`. Each round has a full write-up in
`rounds/rNN/report.md`, the strategies that were weighed in `rounds/rNN/strategies.md`, and the gate record of each
candidate in `rounds/rNN/candidates/cK/decision.md`.

## How it works

```mermaid
flowchart LR
  A["Batch of expert kernels<br/>(CUTLASS, FlashAttention, sm_80)"] --> B["Pair: time expert and XLA<br/>on the same workload"]
  B --> C["Triage: read HLO, PTX, Nsight<br/>and name reusable gaps"]
  C --> D["Design review<br/>(8 principles, layer placement)"]
  D --> E["Patch XLA in an isolated branch<br/>with Bazel tests"]
  E --> F["Merge gate M1 to M6"]
  F --> G{"Human approval (M7)"}
  G -- yes --> H["New version: rebuild,<br/>rerun every earlier workload"]
  G -- no --> I["Version unchanged,<br/>branch kept as evidence"]
```

- **Workloads.** Each expert kernel is tied to a PyTorch workload contract (a GEMM, an attention, a convolution, ...),
  plus 12 KernelBench level-3 models as a regression suite. A fixed frontend (torchax → JAX) turns each into one
  StableHLO module.
- **A compiler version** is a snapshot of XLA's PJRT GPU plugin built from source. The pinned JAX loads whichever
  plugin a tool names, compiles the module once, saves the executable, and replays it for checks and timings.
- **Correctness** is judged only against a float64 oracle, never against another compiler's output.
- **Timing** is GPU kernel time from Nsight Compute, with the clock locked to base (free clocks moved identical
  programs up to 1.5× apart), cold caches and ABBA ordering. XLA autotunes while it compiles, so one compile is treated
  as one sample (`references/MEASUREMENT.md` §9).
- **Data tiers.** Training shapes are visible from their round on. Each round's evaluation shapes stay sealed until the
  candidate patch is frozen, and opening them freezes it. The hidden held-out families are not in this repository.

The merge gate (`references/MERGE_GATE.md`):

| Check | Passes when |
|---|---|
| M1 build and tests | the XLA plugin builds from the frozen commit, and the new and affected Bazel tests pass |
| M2 correctness | every workload seen so far, plus the model suite, passes the float64 oracle |
| M3 reach | the generated program changes in at least 2 families or on at least 5 evaluation shapes |
| M4 gain | geomean speedup ≥ 1.02 on the changed evaluation shapes, with a bootstrap 95% interval above 1.0 |
| M5 hard limit | no kernel or model is more than 5% slower than the previous version or v1 (if reproduced) |
| M6 kernel review | any kernel more than 5% slower inside a model that is not slower is explained by HLO or PTX and a controlled experiment, and recorded |
| M7 | the project owner approves |

The agent prefers the smallest change that works, in this order: an existing flag or autotune setting, a target-gated
policy or cost-model constant, an analysis, a pass change, an emitter extension, and only then a new op or custom kernel.

## What is in the repository

| Path | What it is |
|---|---|
| `CLAUDE.md` | The project contract the agent follows: mission, absolute rules, stop conditions |
| `.claude/skills/` | The five Claude Code skills that run the experiment (below) |
| `references/` | The specs the skills read: `PROTOCOL`, `MERGE_GATE`, `MEASUREMENT`, `MODEL_SUITE`, `EXPERT_EVIDENCE`, `XLA_INTEGRATION`, `TACC`, `TOOLS`, `IR_MODIFICATION_RUBRIC`, `CAKE_TO_XLA_MAPPING`, `USAGE_ACCOUNTING` |
| `config/experiment.json` | Target GPU, XLA v1 pin, frontend pins, gate thresholds, timing rules |
| `inputs/expert_corpus_a100/` | The A100 expert corpus: an inventory of 6,597 kernel units, the 1,000 written for sm_80, 67 families, 10 batches (`docs/A100_EXPERT_CORPUS.md`) |
| `inputs/expert_wrappers/` | Wrappers that build the sm_80 expert kernels for a workload contract |
| `inputs/expert_corpus_a100/top250/` | The 250-unit selection of this run, its 5 batches and the unit-to-workload map |
| `tools/harness/*_v2.py` | Workload contracts, expert references and shapes added for this run's batches |
| `history/v1_at_copy/` | Run v1's records at the moment run v2 was copied from it (kept, not used) |
| `tools/` | Harness, oracle, timing, gate and ledger tools, with unit tests (`tools/tests/`) |
| `tacc/` | Slurm jobs and helpers for Lonestar6: setup, XLA build, pairing, gate runs, profiling, `sync.sh` |
| `rounds/rNN/` | Everything a round produced: manifest, pairing, diagnosis, gaps, proposals, candidate patches, gate records, report, and an append-only ledger |
| `versions/` | The registered compiler versions, their suite runs, and token and time accounting (`versions/usage/`) |
| `suite/` | The cumulative suite: every workload seen so far |
| `STATE.json` | Where the run stands (round, stage, version, candidate) |
| `docs/` | Port notes (`XLA_PORT_NOTES.md`), the corpus write-up, and A100 validation results |
| `third_party/` | Pinned CUTLASS, FlashAttention and KernelBench (submodules, `third_party/SOURCES.lock.json`) |

**The compiler changes themselves** are in `rounds/rNN/candidates/cK/*.patch`. They apply to `openxla/xla@97b8433b`
plus the earlier merged versions. During the run, the evolved XLA lived as local branches and tags (`evolve/main`,
`v2`, `v3`, `v4`) in a clone on the cluster.

## Running it

You need a Slurm cluster with NVIDIA A100 GPUs, CUDA 12.8, Apptainer (XLA's hermetic clang build needs a newer glibc
than Lonestar6 has), and a node with about 200 GB of memory for the XLA build. The scripts are written for TACC
Lonestar6, and the paths in `config/environment.example.json` show its layout.

1. **Set up the cluster** (once, on a login node): `bash tacc/setup_env.sh`. It creates the Python environments, clones
   the pinned sources and writes `config/environment.json`.
   Run v2 then gets its own tree next to run v1's: `bash tacc/setup_v2.sh` creates `$WORK/xla_a100_v2/` with its own
   XLA clone, logs and snapshots, and links the read-only parts (Python environments, sources, v1 build) from run v1.
2. **Check the node:** `sbatch tacc/validate_a100.slurm`.
3. **Build XLA v1 from source:** `sbatch tacc/build_xla.slurm` (about 20 minutes on a 128-core node; the flags are in
   `config/experiment.json` → `xla_v1.bazel_flags`).
4. **Measure timing noise with v1:** `sbatch --export=ALL,XLA_SNAP=v1 tacc/timing_noise.slurm`.
5. **Run the experiment with Claude Code** (next section). The agent does setup stage S0, then the rounds.

The unit tests need no GPU: `python3 -m unittest discover -s tools/tests`.

## Operating it with Claude Code

The whole experiment is run by one Claude Code agent, working as a state machine with sequential stages, from
`CLAUDE.md` and five skills. The human sets the rules, approves merges and chooses among strategies.

**Start or resume a run.** Open Claude Code in this folder and type `/xla-coevolution`. The agent reads `CLAUDE.md`,
`STATE.json` and the current round's ledger, and continues from the last recorded stage. It never redoes a stage that
already has a recorded result.

| Skill | What it does |
|---|---|
| `/xla-coevolution` | The orchestrator: S0 setup, then for each round S1 intake, S1b pairing, S2 to S4 triage, S5 design review, S6 implementation, S7 gate, S8 decision, S9 integration, S10 close |
| `/xla-expert-triage` | Inspect, Diagnose, Attribute: compares the expert kernels with XLA's HLO, PTX and Nsight profiles and names reusable gaps |
| `/xla-ir-review` | Scores a proposed compiler change against eight design principles before any code is written |
| `/xla-validation-gate` | Freezes the candidate, opens the sealed evaluation set, runs M1 to M6 and writes `decision.md` |
| `/xla-generalization-eval` | At the very end: gains of every version against v1, and the held-out test once the owner releases it |

**Where the human comes in.**
- At S8 the agent puts the round's candidates side by side: the strategy, the diff, the M4 speedup with its interval,
  the worst workload, M1 to M6, the cost in jobs and GPU hours, and what is not established. It recommends one. Nothing
  is merged until you approve (M7), for example "approve c1 as v3" or "confirm REJECT and close r04".
- `config/experiment.json` → `checkpoints.after_triage_before_implement` decides whether the agent also stops after
  triage. It was `false` in these runs, so the agent reported the gaps and went on.
- Asking "status?" at any time gets the current stage, the running jobs and what comes next.

**How the agent reaches the cluster.** The agent runs on your own machine and reaches Lonestar6 through an SSH
connection that you open, because login needs a password and a token code. Open it with `ssh -fN ls6` (with connection
sharing in `~/.ssh/config`) so it survives the terminal. Jobs keep running if the connection drops. When it is gone,
the agent stops cluster work and says so. Its wait loops check the local socket before every remote command, so a
dropped connection never turns into repeated login attempts (`references/TACC.md` §6).

**Two copies of the repository.** Code, skills and documents are edited on your machine and sent with
`tacc/sync.sh push`. The tools write the records (`STATE.json`, `rounds/`, `versions/`, `suite/`) on the cluster, and
`tacc/sync.sh pull` brings them back. Never `rsync --delete` the whole tree by hand: that would delete the cluster's
records (`references/TACC.md` §7).

In run v2 most GPU work goes through a held node: `tacc/v2_node.slurm` keeps an A100 node for up to 48 hours and runs
the step scripts the agent drops into `$WORK/xla_a100_v2/node_queue/pending/`, one at a time (the step scripts are in
`tacc/steps/`). Several node jobs can share one queue.

**Rules the agent keeps** (`CLAUDE.md`): nothing heavy on a login node, every build and compile under a memory cap,
one GPU timing at a time, the queue and time limit stated before every job, expert sources treated as untrusted code,
append-only ledgers (a harness mistake is recorded and redone, never hidden), and no invented numbers.

**Token and time accounting.** `tools/usage.py` reads the Claude Code session transcripts on your machine and records
tokens and active time per stage (`versions/usage/`), so the cost of each compiler version is measured as well as its
speed.

## Notes

- The hidden held-out split is not in this repository.
- Records keep the absolute cluster paths of the runs.
- Nsight Systems reports (`.nsys-rep` and their `.sqlite` exports) are left out because they embed the profiled
  process's environment. Nsight Compute binaries stay on the cluster. The CSV and JSON summaries exported from both are
  included.
- None of these patches has been sent upstream to XLA.

## Credits

Group project of Chen-Tao Lee, Jeffery Chen and Elliott Huang. The framework (protocol, merge gate, skills, workload
contracts) was first written for the IREE part of the project and ported here to XLA on the A100. Third-party code is
pinned, not vendored: [XLA](https://github.com/openxla/xla), [CUTLASS](https://github.com/NVIDIA/cutlass),
[FlashAttention](https://github.com/Dao-AILab/flash-attention) and
[KernelBench](https://github.com/ScalingIntelligence/KernelBench).
