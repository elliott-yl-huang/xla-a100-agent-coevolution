# Working on Lonestar6 (TACC)

Facts found on 2026-11-24 with the account's project `ASC26098`. Recheck anything that matters with `qlimits`, `sinfo` and `/usr/local/etc/taccinfo`.

## 1. Where things are

| Path | Use |
|---|---|
| `$WORK/xla_a100/repo` | This repository |
| `$WORK/xla_a100/venvs/{xla,main}` | The two Python environments (`config/experiment.json` → `frontend`) |
| `$WORK/xla_a100/src/{xla,cutlass,flash-attention,KernelBench}` | Pinned source clones. `xla` carries the local tag `v1` and the branch `evolve/main` |
| `$WORK/xla_a100/snapshots/<name>` | Read-only snapshots of XLA builds: the sides |
| `$WORK/xla_a100/logs` | Slurm logs |
| `$SCRATCH/xla_a100/bazel_{disk,repo}_cache` | Bazel caches that survive a job |
| `/tmp/$USER/bazel` | Bazel's output tree, node-local, gone after the job |

`$HOME` holds 10 GB: keep nothing there. `tacc/setup_env.sh` builds the whole layout and writes `config/environment.json`.

## 2. Login nodes

- 8 GB of virtual memory per process (`ulimit -v`). uv's installer and Bazel do not start under it; pip does.
- Allowed there: editing, git, pip installs, cloning, `sbatch`, `squeue`, reading logs.
- Not allowed there: Bazel builds, nvcc builds, XLA compiles, anything on a GPU, the float64 oracle of a large case.

## 3. Queues

| Queue | Node | Limit | Use it for |
|---|---|---|---|
| `gpu-a100-small` | 1 × A100-PCIE-40GB, 32 cores, about 70 GB RAM; a virtual machine | 48 h | Everything that measures: checks, kernel counts, timings, pairing |
| `gpu-a100-dev` | 3 × A100, 128 cores | 2 h | Short GPU debugging when `gpu-a100-small` is slow to start |
| `gpu-a100` | 3 × A100, 128 cores | 48 h | Not needed: the experiment uses one GPU |
| `development` | CPU only, 128 cores, 250 GB RAM | 2 h | Bazel builds of XLA (no GPU is needed to build) |
| `normal` | CPU only, 128 cores | 48 h | A Bazel build that does not fit 2 h |

- The measured GPU is always an A100-PCIE-40GB. Do not mix timings from different node types in one comparison.
- Compute nodes reach the internet (PyPI, GitHub, Bazel's mirrors), so Bazel can fetch its toolchains inside a job.
- Compute nodes run cgroup v1, where a systemd user scope cannot cap memory. `tools/capped.sh` therefore does not enforce its cap there: it measures each step's peak resident memory and reports a step that went over its cap as failed (`enforced=no` in its log line). Keep one step at a time, and size jobs so that a step has the node to itself.

## 4. Things that go wrong here

| Symptom | Cause | Fix |
|---|---|---|
| `nproc` prints 1 on a 128-core node | Lonestar6 exports `OMP_NUM_THREADS=1`, and GNU `nproc` obeys it | `unset OMP_NUM_THREADS`; count cores with `nproc --all` |
| The float64 oracle or a torch reference is very slow | The same variable: one thread | The job scripts unset it |
| `NumPy was built with baseline optimizations: (X86_V2) but your machine doesn't support` on a GPU node | The `gpu-a100-small` virtual CPUs do not report x86-64-v2 | NumPy is pinned to 2.2.6 (baseline SSE3); jax 0.12.1 accepts ≥ 2.2 |
| `uv` aborts with "bytes failed" on a login node | The 8 GB virtual-memory limit | Use pip there |
| A job's estimated start is hours away | `squeue --start` shows the worst case | Short limits backfill sooner; a job often starts much earlier |
| The first step that uses a new snapshot takes over a minute before it compiles anything | The first load of the plugin (330 MB) from the work file system; seen once, 76 s, for the source-built v1. Later steps start in about 6 s | Nothing; do not read it as a hang before 2 minutes |
| A job's log stays empty while the job runs | `grep` and `cut` buffer their output when it goes to a file | Follow the files the tool writes under its output directory; `timing_noise.slurm` flushes every line |
| A tool prints `{"waiting_for": "<entry>.lock", ...}` and goes on | A job that was killed (its time limit, `scancel`) left its lock on the entry it was writing. The next job that wants the entry takes the lock over once the holder's process or Slurm job is gone | Nothing. `sbatch --export=ALL,VSTEPS="12" -t 00:05:00 tacc/validate_a100.slurm` tests this on a node (`tacc/lock_check.py`) |
| A tool waits, then stops with "`<entry>.lock` has been held for more than ..." | A lock in `artifacts/` whose holder cannot be shown to be gone (for example a process started by hand on a login node and killed) | Check `squeue -u $USER`; when no job of yours runs, remove that `.lock` directory |
| `ssh <compute node>` from a login node fails with `Host key verification failed` | The node's key is not in your `known_hosts` yet | Read the job's files on `$WORK` instead; it is the same file system |

## 5. Jobs

- A job script states its queue, time limit and purpose in its header. Keep the limit close to the need: shorter jobs start sooner and a runaway job costs less.
- Every job charges service units to `ASC26098`. Before submitting, say what the job is for and how long it may run; afterwards record its id, queue wait, run time and state in the ledger (`sacct -j <id> --format=JobID,State,Submit,Start,End,Elapsed`).
- One measuring job at a time per GPU node, and nothing else on that node while it times. Jobs on different nodes may run at once (the queue runs up to 3 of yours): they share `artifacts/`, where each entry has one writer (`references/TOOLS.md`, "Several jobs at once"). Give every job its own output directory.
- A stage that needs a build submits `tacc/build_xla.slurm` and waits for it; a stage that measures submits a GPU job that runs the tools of `references/TOOLS.md` in order. Do not start work from a login-node shell and leave it running.
- Cancel a job that is no longer needed (`scancel <id>`).

Scripts in `tacc/`:

| Script | What it does |
|---|---|
| `setup_env.sh` | One-time layout, environments, pinned clones, `config/environment.json` (login node) |
| `build_xla.slurm` | Builds the PJRT GPU plugin and the tools from a ref of the XLA clone, inside XLA's build container, with the flags of `config/experiment.json` → `xla_v1.bazel_flags`, and snapshots them. `XLA_REF`, `SNAP_NAME` |
| `s0_setup.slurm` | The GPU steps of S0, recorded under `versions/v1/`: preflight, the v1 baseline of round 1's workloads, the autotune noise floor (`autotune_noise.py`), the model-suite selection and the models' baseline (`S0STEPS`) |
| `sync.sh` | Keeps the two copies of the repository in step (§7): `push`, `pull`, `put <path>` |
| `validate_a100.slurm` | End-to-end check of the harness on one A100 with the stock plugin, or with `XLA_SNAP=v1`. `VSTEPS` selects steps for a short rerun, for example `VSTEPS="9"` |
| `lock_check.py` | Validation step 12: plants two locks whose holders name another node, one of an ended job and one of the running job; the first must be taken over and the second left alone. Needs `squeue` on the node |
| `run_workloads.slurm` | Runs `tools/run_workload.py` over a list of workloads in one GPU job (`WIDS` or `WIDS_FILE`, `SIDES`, `STEPS`, `EXTRA`, `RUN_OUT`) |
| `pair_families.slurm` | Builds the sm_80 expert wrappers of the given families and pairs every training shape (`FAMILIES`, `XLA_SNAP`, `PAIR_OUT`) |
| `timing_noise.slurm` | Timing-noise probe: clock trace, spread between identical processes, A/A run (`references/MEASUREMENT.md` §11) |
| `probe_a100.slurm` | Environment probe (GPU, toolkit, ncu, network) |

## 6. Access

Logging in needs the account's password and a TACC token code; an agent cannot do that. The user opens a connection with connection sharing (`~/.ssh/config`), and commands then reuse it while it lasts.

- Open it with `ssh -fN ls6`: after the password and the token it goes to the background and survives the terminal. A plain `ssh ls6` session is the shared connection itself, so closing that terminal ends every command that reuses it (this happened on 2026-11-24).
- Jobs do not depend on the connection: a submitted job keeps running, and its log is there when the connection returns.
- When the connection is gone, stop cluster work, say so, and go on with what needs no cluster. Do not look for another way in.
- **A loop that waits for a job must test the connection locally before every remote command:** `ssh -O check ls6 || { sleep 60; continue; }`. `ssh -O check` asks the local control socket and contacts nobody. Without that test, each pass of the loop is a new login attempt that fails: on 2026-11-25 five such loops made about 65 of them in 13 minutes before they were stopped. A pattern that is safe:
  ```
  while true; do
    ssh -O check ls6 2>/dev/null || { sleep 60; continue; }
    out=$(ssh -o BatchMode=yes ls6 "squeue -h -j $JOB -o %t 2>&1; echo rc=\$?") || { sleep 60; continue; }
    case "$out" in "rc=0"|*"Invalid job id"*) break ;; esac
    sleep 75
  done
  ```
  `squeue` answers in three ways, and the loop must tell them apart. A pending or running job gives its state (`PD`, `R`) and exit code 0. A job that ended less than 5 minutes ago gives no line and exit code 0. After that the scheduler forgets it (`MinJobAge` is 300 s here), and `squeue` exits 1 with "Invalid job id specified". A loop that treats every non-zero exit as a lost connection never ends for a job that finished while the connection was down. Any other error (a scheduler timeout) is neither case: wait and ask again. `sacct -j $JOB` gives the final state in every case.

## 7. Two copies of the repository

The agent works on the user's machine and reaches the cluster through the shared connection. So the repository exists twice, and each kind of file has one place where it is written:

| What | Written | Carried by |
|---|---|---|
| Code, skills, references, documents, `config/experiment.json`, `inputs/` | on the user's machine | `tacc/sync.sh push` (deletes on the cluster what was deleted here; never touches the records) |
| Records the tools write: `STATE.json`, `versions/`, `rounds/`, `suite/`, `final/`, `known_regressions.json`, and `inputs/model_suite.json` | on the cluster, by tools run from `$WORK/xla_a100/repo` (light ones on a login node, the rest in jobs) | `tacc/sync.sh pull` (deletes nothing) |
| Records the agent writes: a diagnosis, `gaps.json`, a proposal, a round report | on the user's machine | `tacc/sync.sh put <path>` |
| `versions/usage/` | on the user's machine: `tools/usage.py` reads the session transcripts, which are there | `tacc/sync.sh put versions/usage` |
| `config/environment.json`, `artifacts/` | on the cluster only | not synced |

- Run `push` before a job that needs changed code, and `pull` after every stage, so that the user's copy shows the state of the experiment.
- Ledger lines are appended on the cluster only (`tools/ledger.py` there), so that `ledger.jsonl` has one writer.
- A plain `rsync --delete` of the whole tree from the user's machine would remove the cluster's records. Use the script.
