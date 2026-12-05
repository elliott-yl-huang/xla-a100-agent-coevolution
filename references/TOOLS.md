# Tools: which command each stage runs

Run every tool from the repository root, with the Python of the `xla` environment (`config/environment.json` → `python_envs.xla`); the tools start their own subprocesses in the right environment. The harness under `tools/` is fixed: never edit it, the oracle or the inputs to make a candidate pass (CLAUDE.md). If a tool is wrong, stop, record a `harness_fix` in the ledger, and tell the user.

Everything that compiles, runs or times belongs in a Slurm job (`references/TACC.md`). On a login node only the light tools run: `suite.py`, `evaluate_gate.py`, `gate_collect.py`, `score_ir_change.py`, `register_version.py`, `usage.py`, the unit tests.

Heavy artifacts (cases, StableHLO, compiled programs, dumps, ncu logs) go under `artifacts/`, which git ignores. Compile, oracle and kernel-count results there are content-addressed: they are reused only for identical inputs, so re-running a step is cheap and never changes a recorded result. A result recorded under a harness mistake is not reused: move its directory aside (`*_attemptN/`) with a `harness_fix` record.

## Builds and snapshots

- The XLA source is `xla_source` in `config/environment.json`: one clone, with the local tag `v1`, the branch `evolve/main` and the candidate branches.
- A build is a job: `sbatch --export=ALL,XLA_REF=<ref>,SNAP_NAME=<name> tacc/build_xla.slurm`. It builds `//xla/pjrt/c:pjrt_c_api_gpu_plugin.so` and the tools `hlo-opt`, `hlo_runner_main`, `run_hlo_module` with the flags of `config/experiment.json` → `xla_v1.bazel_flags` (`references/XLA_INTEGRATION.md` §4), inside XLA's build container (the hermetic compiler needs a newer glibc than the cluster has), and snapshots the result.
- Every version and every candidate is measured from a **read-only snapshot**:
  `python3 tools/snapshot_build.py bazel <bazel-bin> <snapshots>/<name>` copies the plugin to `lib/xla_cuda_plugin.so` and the tools to `bin/`, and records the source commit, whether the tree was clean, and every file's sha256.
  `python3 tools/snapshot_build.py wheel <snapshots>/v1-stock` snapshots the stock jax plugin (same commit, built by the jax release process): for environment checks and cross-checks only.
- Sides of `run_workload.py` and `--build-dir` of `register_version.py` always point to snapshots, never to the Bazel output tree.
- Candidate build: `git -C <xla_source> switch -c rNN/cK-<slug> v<r>`, edit, commit, then the build job with `XLA_REF=rNN/cK-<slug>`; record the job with `build_and_test.py`.
- Never rebuild into an existing snapshot, and never edit v1 or an accepted version in place.

## Workload ids

- Kernel workload: `<family>/<d0>x<d1>.../<kind>`, for example `fam01/2048x2048x2048/normal`.
  - `normal` workloads are checked and timed.
  - `scaled` workloads (adverse inputs) are checked only.
- Model workload: `model/L3_<N>/h<H>`: KernelBench level-3 problem N, batch halved H times.

## S0 setup

| Step | Command |
|---|---|
| Unit tests | `python3 -m unittest discover -s tools/tests` |
| Preflight (GPU node) | `python3 tools/preflight.py --json versions/v1/preflight.json` |
| Build and snapshot v1 | `sbatch tacc/build_xla.slurm` → `<snapshots>/v1` |
| Register v1 | `python3 tools/register_version.py v1 --build-dir <snapshots>/v1 --xla-source <xla_source>` |
| Stock cross-check | `python3 tools/snapshot_build.py wheel <snapshots>/v1-stock`, then `python3 tools/run_workload.py <wid> --side vr=<snapshots>/v1 --side cand=<snapshots>/v1-stock --out versions/v1/stock_crosscheck`; `identity.json` → `changed_vs_vr` says whether the two builds generated the same program. The stock plugin takes the candidate's place here so that its compile is seeded from the source build's autotune cache: two fresh compiles differ by autotuning alone (`MEASUREMENT.md` §9), which would hide what the check is for. Several workloads in one job: `sbatch --export=ALL,WIDS="...",SIDES="vr=v1 cand=v1-stock",RUN_OUT=$PWD/versions/v1/stock_crosscheck tacc/run_workloads.slurm` |
| Model suite | `python3 tools/models.py select --build <snapshots>/v1`: E1–E5, the walk in fixed group order, `inputs/model_suite.json`. Long. Resumable: rerun the same command after an interruption. Its E4 memory check measures the peak of the whole prepare process (import, export and oracle together), so it is conservative |
| Baseline, one workload | `python3 tools/run_workload.py <wid> --side v1=<snapshots>/v1 --out versions/v1/baseline` (models: add `--dispatches`) |
| Known failures | `python3 tools/gate_collect.py known-failures v1 --runs versions/v1/baseline --side v1` |
| Timing noise floor (MEASUREMENT §11) | `sbatch --export=ALL,XLA_SNAP=v1,NOISE_OUT=$PWD/versions/v1/timing_noise tacc/timing_noise.slurm`: for both `ncu --clock-control` values, a clock trace, the spread between identical processes, and an A/A run of the real protocol; `timing_noise.json` is rewritten after every stage. One workload by hand: `python3 tools/run_workload.py <wid> --side v1=<v1> --side vr=<v1> --aa --out <dir>`, then `python3 tools/noise_floor.py <dir>` |
| Autotune noise floor (MEASUREMENT §9) | three `tools/harness/xla_side.py compile` runs of one module into empty directories, compared with `run_workload.executables` (as in `tacc/validate_a100.slurm` step 8) |
| Shortcut check (MEASUREMENT §6) | for each of the two models: `python3 tools/run_workload.py <model wid> --side v1=<v1> --out versions/v1/shortcut_check --dispatches`, then `python3 tools/dispatch_timing.py <model wid> --build <v1> --out versions/v1/shortcut_check --compare versions/v1/shortcut_check/timing/<wid>__cold.json` |

## Rounds

| Stage | Command |
|---|---|
| S1 intake | `python3 tools/suite.py intake rNN`: freezes `rounds/rNN/manifest.json` from `inputs/batches.json` |
| S1b expert wrapper (G1) | `bash tools/capped.sh <other cap> rounds/rNN/pairing/build_<family>.log -- bash inputs/expert_wrappers/build_sm80.sh <family>` with `EXPERT_SOURCES` and `EXPERT_BUILDS` set (`expert_sources_readonly` and `expert_builds` of `config/environment.json`). The log keeps the command, the exit code, the library's sha256 and the tensor-core instructions found in it |
| S1b pair one workload (G2–G5) | `python3 tools/pair.py run <wid> --xla <v_r snapshot> --out rounds/rNN/pairing` for every training shape and kind. Or the whole round in one job: `sbatch --export=ALL,FAMILIES="famA famB",XLA_SNAP=<name>,PAIR_OUT=$PWD/rounds/rNN/pairing tacc/pair_families.slurm` |
| S1b table | `python3 tools/pair.py table rNN` → `rounds/rNN/pairing/pairing_table.json` |
| S2–S4 knob or module experiment | `python3 tools/run_workload.py <wid> --side v1=<v1> --side exp=<v_r> "--exp-flags=NAME=VALUE NAME=VALUE" [--exp-input <edited.mlir>] [--exp-seed] --out rounds/rNN/inspect/experiments/<name>`<br>Checks the experiment's program against the float64 oracle and times it against v1 in the same ABBA runs. The exp side compiles from an empty autotune cache, so a difference from v1 can be the autotuner's choice alone (`MEASUREMENT.md` §9); `--exp-seed` starts it from v1's cache instead, for options and inputs that do not change what the autotuner considers (added 2026-11-27, run v2). Option names are `DebugOptions` fields of `xla/xla.proto`; verify them there. When v1 cannot compile or finish the workload (a capability gap), use `--side exp=<v_r>` alone. Never a gate run. |
| S2–S4 inspect | `python3 tools/run_workload.py <wid> --side v1=<v1> --side vr=<v_r> --out rounds/rNN/inspect/runs`<br>Each side's compile record is `artifacts/compile/<key>/program/` (`optimized_hlo.txt`, `dump/`, `autotune/`); the key is in `run.json`. For the module after every pass: an `exp` side with `--exp-flags=xla_dump_hlo_pass_re=.*`. For a stage or a single pass without a GPU: `<snapshot>/bin/hlo-opt` (`XLA_INTEGRATION.md` §5). |
| S5 design review | `python3 tools/score_ir_change.py rounds/rNN/proposals/<id>.json --stage design --evidence-root rounds/rNN --json rounds/rNN/proposals/<id>.review.json` |
| S6 build and tests | the build job for the candidate branch; then `python3 tools/build_and_test.py rounds/rNN/candidates/cK <name> --phase dev --cap build -- <bazel test command>` for each test. Records go to `candidates/cK/s6_dev/build_and_tests/`. |
| S6 development check | `python3 tools/run_workload.py <wid> --side vr=<v_r> --side cand=<cand> --steps check --out rounds/rNN/candidates/cK/s6_dev/runs` for every training workload of the gap's families, normal and scaled |
| S7 M1 | the S6 build and test commands with `--phase gate`, after `freeze.json` exists; records go to `candidates/cK/build_and_tests/` |
| S7 open the evaluation set | `python3 tools/suite.py make-eval rNN --candidate cK`: only after `freeze.json` exists. The seed offset is automatic. Repeated gate run N (PROTOCOL §2): add `--gate-run N` |
| S7 required workloads | `python3 tools/suite.py required rNN` |
| S7 run one workload | `python3 tools/run_workload.py <wid> --side v1=<v1> --side vr=<v_r> --side cand=<cand> --out rounds/rNN/candidates/cK/runs`<br>Models: add `--dispatches`. A candidate that changes autotuning: add `--fresh-autotune` to every run. |
| S7 re-measure flagged | the same command with `--remeasure` |
| S7 collect | `python3 tools/gate_collect.py collect rNN cK --runs rounds/rNN/candidates/cK/runs --vr v<r>` |
| S7 evaluate | `python3 tools/evaluate_gate.py rounds/rNN/candidates/cK --config config/experiment.json --known-regressions known_regressions.json --json rounds/rNN/candidates/cK/gate.json`<br>Repeated gate run N: `collect` and `evaluate_gate.py` take `--gate-run N`, and the outputs go under `candidates/cK/gate_runN/`. |
| S7 design re-score | `python3 tools/score_ir_change.py rounds/rNN/candidates/cK/proposal_final.json --stage final --evidence-root rounds/rNN --json rounds/rNN/candidates/cK/proposal_final.review.json` |
| S9 register | tag and build `v<r+1>`, snapshot, then `python3 tools/register_version.py v<r+1> --build-dir <snapshots>/v<r+1> --xla-source <xla_source>` |
| S9 rerun | `python3 tools/run_workload.py <wid> --side v1=<v1> --side vr=<snapshots>/v<r+1> --out versions/v<r+1>/cumulative` for every cumulative and model-suite workload |
| S9 known failures | `python3 tools/gate_collect.py known-failures v<r+1> --runs versions/v<r+1>/cumulative --side vr` |
| S10 cumulative | `python3 tools/suite.py add-round rNN` |
| Usage label (main session) | `python3 tools/usage.py label <evolution|framework|review_qa|admin>` at each switch of activity (`references/USAGE_ACCOUNTING.md` §3) |
| Usage checkpoint (after S8, S9, S10, FINAL) | `python3 tools/usage.py checkpoint --event "<name>"` |
| Usage report (FINAL) | `python3 tools/usage.py report --json final/usage.json` |

## What `run_workload.py` does

1. Prepares the case once: inputs and the float64 oracle (`harness/make_case.py`, `main` environment), then the StableHLO module (`harness/export.py`, `xla` environment, on the CPU).
2. Compiles per side, once, in a capped step: `harness/xla_side.py compile` loads the side's plugin, compiles the module with XLA's dumps on and writes `program/`: the serialized executable `m.xla`, `optimized_hlo.txt`, `dump/` (PTX among it) and the compile's `autotune/` cache. A later side starts from a copy of the cache of the side before it unless `--fresh-autotune` is given (`MEASUREMENT.md` §9), except the exp side, which starts from an empty cache unless `--exp-seed` is given; `run.json` → `sides.<side>.autotune.autotune_tuned_here` counts the instructions that side tuned itself all the same, 0 for an unchanged compiler.
3. Checks every side: loads `m.xla`, one call, then `harness/check.py` against the oracle.
   - A run over `--run-timeout` (1800 s) is a failed check with `needs_evidence`.
   - The GPU memory peak is recorded.
4. Writes `identity.json`:
   - `changed_vs_vr` and `changed_vs_v1` compare the whole generated program; a workload that fails to compile on both sides is unchanged (`both_failed_compile_vs_*`);
   - `changed_dispatches_vs_*` lists the units whose hash differs: `hlo::<computation>` and `ptx::<kernel entry>`.
5. Times a workload when at least one side passed and the kind is not `scaled`. Each side is handled by its check run (`MEASUREMENT.md` §3, §7, §8):

   | Check run of the side | Timing |
   |---|---|
   | passed, ≤ 60 s wall | full protocol: kernels per call from 1× and 2× runs; ABBA, half a = v1, v_r, cand and half b reversed, 3 warm-up and 10 timed calls under ncu; cold always, warm too when a side launches more than one kernel per call or the minimal bytes are ≤ 40 MiB |
   | passed, > 60 s wall | reduced protocol: 3 one-call samples in fresh processes, no warm-up, no kernel count, cold only |
   | hit the 1800 s run limit | no time; `lower_bounds`: its wall minus the longest check-run wall of the passing sides |
   | failed otherwise | no time; `untimed`, with the reason |

   Identical programs are timed once, and the alias is recorded.
6. Writes `timing/<wid>__<mode>.json` in the format `evaluate_gate.py` reads. It never overwrites. Each record names its `timing_backend` and, for ncu, the `ncu_clock_control` it was taken under.

**A/A test (`--aa`).** With two or three sides whose programs are identical, `--aa` times each side in its own processes instead of once. Every ratio in such a record is measurement noise. The records go to `<out>/aa/`, which no gate tool reads; use an output directory of its own. `tools/noise_floor.py <out>` judges them with the gate's own M5 rule and reports false flags, the largest deviation, and level changes inside a process (`MEASUREMENT.md` §11).

Each program runs on its own side's plugin: on XLA the compiler and the runtime are one library, so a patch's runtime changes are part of the side. Kernel time (ncu) counts GPU kernels only.

**Several jobs at once.** `artifacts/` is shared by every job, on every node. Each entry (a case, an exported module, a compile, a check, a kernel count, a prepared model) is made by one process, under a lock directory `<entry>.lock` that names its holder; a second process that wants the same entry waits and then reads it (`harness/common.py` → `cache_lock`, `once`). So two jobs may run the same workload at the same time, and they then use the same compiled program.
- A lock whose holder is gone (its process on the same node, or its Slurm job, asked through `squeue`) is taken over. `tacc/lock_check.py` tests the Slurm check on a compute node (validation step 12). A compile directory without `meta.json` is an unfinished compile; it is removed before the next one starts, so that its dumps cannot enter the program's identity.
- A lock whose holder cannot be checked is never taken over: the tool waits (2 h at most; 2 minutes when the lock names no holder at all) and then stops, naming the lock. If no job of yours is running, remove that `.lock` directory.
- A process that starts waiting says so on stderr (`waiting_for`); the job scripts keep each workload's whole output under `<out>/logs/`.
- Timing results are not shared: each run writes into its own `--out` directory. Do not give two running jobs the same `--out`.

## Other tools

| Tool | What it does |
|---|---|
| `tools/corpus/inventory_sm80.py` | Text scan of the expert sources: every kernel unit with its architecture class |
| `tools/corpus/build_corpus.py` | Selects the 1,000-unit A100 corpus and its 10 batches |
| `tools/corpus/make_round_inputs.py` | Writes `inputs/pairing_table.json` (unpaired) and `inputs/batches.json` from the corpus |
| `tools/harness/references.py`, `ref_side.py` | The expert and reference sides of a pairing |
| `tools/harness/xla_side.py` | Compile, run and replay one program with one side |
| `tools/noise_floor.py` | Summarizes A/A records: what the gate would have concluded from identical programs |
| `tacc/run_workloads.slurm` | One GPU job that runs `run_workload.py` over a list of workloads (`WIDS`, `SIDES`, `STEPS`, `EXTRA`, `RUN_OUT`) |
| `tacc/timing_noise.slurm`, `timing_noise.py` | The timing-noise probe of `MEASUREMENT.md` §11 |

## Unit tests

`python3 -m unittest discover -s tools/tests`. Run them before S0, and after any recorded harness fix. They need no GPU and no XLA build.
