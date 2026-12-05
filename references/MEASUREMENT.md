# Measurement

The protocol is the IREE part's (its expert pairing study), so numbers from the two stacks are taken the same way, with one proposed deviation: ncu's clock control (§11). Sections 1 to 8 state the protocol with XLA's commands. Sections 9 and 11 are new: XLA autotunes at compile time, and on the A100 nodes the GPU clock decides the kernel time. Implemented by `tools/run_workload.py`, `tools/pair.py` and `tools/harness/` (commands in `references/TOOLS.md`).

## 1. Kernel time with ncu

- Cold, the primary protocol:
  `ncu --cache-control all --clock-control <value> --metrics gpu__time_duration.sum --csv`
  All GPU caches are flushed before **every** kernel. The clock-control value is `config/experiment.json` → `timing.ncu_clock_control`: `base` here, where the IREE part passes `none` (§11 has the measurement behind this). Every timing record names its value, and the gate refuses a run whose records disagree.
- Warm, the secondary protocol: `--cache-control none`, with the same order and counts.
- Every side is a Python process that loads its program and calls it N times, each call synchronised (`tools/harness/xla_side.py bench`, `tools/harness/ref_side.py bench`). Loading a serialized XLA executable compiles nothing, so no autotuning kernel is ever profiled.
- Kernel count per call (k): run the process with 1 call and with 2 calls and take the difference of the launch counts. Then time with `--launch-skip (setup + 3k) --launch-count 10k`, grouping kernels per call by k.
- The time per call is the sum of its kernels. A whole-model time is the sum of GPU kernel time for one forward pass.
- Library calls count like any kernel: a cuBLAS GEMM or a cuDNN convolution that XLA calls is profiled and summed. Host time between kernels (thunk dispatch, CUDA-graph launch) is not kernel time and is not measured.

## 2. When warm is also required

Measure warm too when either side launches more than one kernel per call, or the minimal data bytes are ≤ 40 MiB (the data fits in the A100's 40 MB L2; `config/experiment.json` → `timing.warm_also_when_bytes_le`):
- Cold flushes caches before each kernel, so it penalizes multi-kernel sides.
- Warm can overstate performance, because inputs are reread across calls.

A label or gate result that differs between cold and warm is marked `depends on cache state`.

## 3. ABBA order

- Pairing (XLA, experts, references): `A = [S1, S2, ..., Sn]`, then `B = reversed(A)`.
- Gate: `A = [v1, v_r, candidate]`, `B = [candidate, v_r, v1]`.
- Each half: 3 warm-up calls, then 10 timed calls, in one process per side.
- Per side, take the median over both halves for the point estimate. Keep the per-half ratios for the noise rule (MERGE_GATE §3).
- Check that the GPU is idle before each half. Record waits.
- This full protocol applies to programs whose check run took ≤ 60 s. Slower programs use §7. Programs that hit the 1800 s run limit get the lower bound of §8.

## 4. Identity check

- Compare the generated programs of two sides by sha256, unit by unit: every computation of the optimized HLO (source metadata removed) and every `.entry` of the dumped PTX, with the PTX module header hashed into each entry (`identity.json`).
- Identical means unchanged: do not re-time.
- The serialized executable's own bytes are recorded (`xla_sha256`) but are not the identity: they are not guaranteed to be equal for equal code.

## 5. Pitfalls already met

- **References must not add kernels.** An extra copy or a stray duplicate call changes k and the warm rule.
- **Torch SDPA backward** launches kernels on the autograd thread. Count its launches like any other side (the launch-count method does not depend on threads).
- **The bandwidth bound is not a floor.** Never use it as the fastest reference.
- **Kernels of a few µs** sit near the measurement resolution. Use the resolution floor in MERGE_GATE §3.
- **Never time while** a build or a compile is running on the node. The capped precheck also refuses to start a step then.
- **`OMP_NUM_THREADS=1` on Lonestar6.** The cluster exports it; the float64 oracle and torch references then run on one core. The job scripts unset it.
- **NumPy and the GPU nodes' CPUs.** The `gpu-a100-small` nodes are virtual machines whose CPUs do not report the x86-64-v2 feature level; NumPy wheels from 2.3 on refuse to import there. The environments pin NumPy 2.2.6.

## 6. Timing shortcut for whole models (not validated)

**Hypothesis.** Cold mode flushes caches before every kernel, so kernel times may be independent of their neighbours. If so, a model's cold time could be computed as the sum of:
- the measured time of each changed kernel;
- the earlier measurement of each identical kernel.

**Status.** `config/experiment.json` → `model_suite.timing_shortcut` is `false`. Time whole forward passes until both of these hold:

1. **S0 check:**
   - pick the first two suite models in group order that have ≥ 50 kernels per forward;
   - on v1, time each one twice, by whole-forward ABBA and by per-kernel timing filtered with `ncu --kernel-name` (`tools/run_workload.py --dispatches`, then `tools/dispatch_timing.py --compare`; `references/TOOLS.md`);
   - compare the per-model totals and the per-kernel times.
   - The shortcut is acceptable only if each total agrees within the run-to-run spread of the whole-forward ABBA halves, and no kernel differs by more than 5%.
2. **The user approves** the shortcut after seeing the comparison.

Warm timing never uses the shortcut, because warm kernel times depend on the preceding kernels. XLA names kernels after their fusions, and several fusions of one model can share a name pattern: check that `--kernel-name` selects exactly the intended launches before trusting a per-kernel time.

## 7. Reduced protocol for slow programs

A program that passed its check, but whose check run took more than 60 s, gets the reduced protocol (`config/experiment.json` → `timing.reduced_protocol`):

- **3 samples** per program, counting both ABBA halves together. Each sample is a fresh process with **no warm-up** and **one call**, under `ncu --cache-control all`.
- **No kernel count.** Every launch of the process is profiled, and the sample is the sum of all of them. All 3 samples must show the same launch count.
- **Cold only.**
- **Positions:** before half a, between the halves, and after half b of the other programs' ABBA run. With several slow programs, the order is forward, reversed, forward.
- The estimate is the **median of the 3 samples**. The record keeps the raw samples, their positions and the launch count.
- **Wall check.** ncu's kernel duration wraps for a kernel longer than about 1099.5 s (seen in the IREE run; consistent with a 2^40 ns counter). So each sample also records its process wall and the wall minus the kernel sum; a gap above max(30 s, 10% of the wall) sets `wall_mismatch`, and the decision must discuss it. The time is recorded as measured, never corrected. A check run's wall on XLA includes loading the executable and Python start-up (several seconds), so the gap is larger than on IREE; the 30 s floor covers it.
- Faster programs of the same workload keep the full protocol.

## 8. Lower bound for programs that hit the run limit

A program whose check run hit the 1800 s run limit has no time. When another side of the same workload passed, it gets a **lower bound** instead:

  t ≥ (its check-run wall) − (the longest check-run wall among the sides that passed).

A check run's wall covers process start, loading the executable, input and output, plus the call itself, so it is an upper bound on that program's kernel time. A passing side's wall bounds the non-kernel time from above. This is an assumption; check it on data where both are known before relying on it on this stack.

- A program that failed in another way (compile failure, wrong output, crash) has no time and no bound. It is recorded as `untimed`, with the reason.
- The bound is used in MERGE_GATE §2 and §3 as a speedup lower bound and a ratio upper bound, never as an estimate.

## 9. Autotuning: one compile is one sample (XLA only; confirmed for the experiment on 2026-11-25)

XLA's GPU compiler times candidate kernels on the device while it compiles (source: `docs/determinism.md` in the XLA tree): cuBLAS against Triton configurations for a GEMM, cuDNN algorithms for a convolution, native against Triton emitters for some fusions. So two compiles of the same module by the same compiler can produce different programs, and a time difference between two sides can come from that choice alone.

**Rules:**
1. **v1 keeps XLA's defaults.** Autotuning stays on (`xla_gpu_autotune_level` 4), because that is the compiler its users get. No flag is added to make it deterministic.
2. **One compile per (side, module, flags).** `tools/run_workload.py` compiles once, serializes the executable (`m.xla`) and keeps the compile's autotune cache next to it. Every check, count and timing loads `m.xla`. A recorded program never changes.
3. **Decision reuse between sides (default).** A later side's compile starts from a copy of the cache of the side before it: v1 → v_r → candidate.
   - XLA keeps one cache file per tuned instruction, `<cache>/<device fingerprint>/<HLO fingerprint>.pb` (`xla/backends/autotuner/directory_store.cc`). The copy takes the whole tree.
   - An entry is used when the instruction's fingerprint matches and the chosen backend still reports the version stored with the entry (`tiered_cache.cc`; the versions are the Triton version constant and the cuBLAS and cuDNN library versions, not the compiler build). So an instruction the candidate did not change keeps v_r's choice and its code stays identical, while a new or changed instruction is tuned fresh. This is what makes "unchanged" meaningful for M3 and the identity skip.
   - Each compile records what it tuned itself: `compile.json` → `autotune_tuned_here`, and `run.json` → `sides.<side>.autotune`. For an unchanged compiler it is 0. When two sides that should be identical differ, read this number first.
4. **`--fresh-autotune` when the patch changes autotuning.** A candidate that changes what the autotuner considers or how it ranks (backends, configuration tables, search space, cost model, autotuner code) would be masked by reused decisions. Its proposal says so (`changes_autotuning`), and every gate run of it gives each side an empty cache.
5. **Under `--fresh-autotune`, confirm before counting.** A workload whose program differs between v_r and the candidate counts toward M3 reach, and its time difference toward M4 and M5, only if the difference repeats in a second pair of fresh compiles. The gate's ABBA halves do not cover this: both halves time the same two programs.
6. **Know the noise floor, and check that reuse works.** In S0, compile the round-1 GEMM, convolution and attention workloads three times each from empty caches with v1 and record whether the programs are identical and, if not, how far their times spread. Then compile each once more, seeded with its own cache: the seeded compile must reproduce the program and tune nothing (`tacc/validate_a100.slurm` step 8 does both for one workload, and step 7 checks the chain v1 → v_r → candidate). Report the spread next to every ratio that depends on an autotuned choice.
7. **Final experiments use fresh compiles** for every version (`/xla-generalization-eval`), with v1 measured twice as the noise floor.

**Measured so far (A100, v1-stock):** three compiles of the fp16 GEMM 2048³ from empty caches all chose cuBLASLt, but not the same cuBLASLt configuration (one program twice, another once; validation job 3613028). Under free clocks the two programs cannot be told apart by time (§11).

**Not established:** how often XLA v1's choices flip for the rest of this corpus; whether a v_r entry is ever accepted by a candidate whose patch made that entry a bad choice (the version strings above do not change with a patch unless the patch changes them); whether the cost of confirmation runs under rule 5 is acceptable. Record what the first rounds show and bring it to the user.

## 10. When ncu cannot be used

`config/environment.json` → `timing_backend: "wall"` switches every tool to host wall time per synchronised call. Caches are never flushed, so those records are written as mode `warm` only, never as `cold`, and the gate, which needs cold records, reports `NEEDS_EVIDENCE`. Wall time includes host overhead and is not comparable with kernel time. It exists for harness tests on machines without a profiler; it is not a measurement protocol of this experiment.

## 11. Timing noise of identical programs, and the GPU clock (A100; confirmed for the experiment on 2026-11-25)

**What was seen.** With `--clock-control none`, as the IREE part measures, the kernel time of one unchanged program sat on two levels about 1.4 × apart, between processes and inside a process (validation job 3613028). Inside a level the calls agree within about 1.5%.

**The cause is the GPU's graphics clock** (probe job 3613196, node v330-001, A100-PCIE-40GB, `v1-stock`; `tacc/timing_noise.slurm`). `nvidia-smi` was sampled every 100 ms while one process made 150 profiled calls:

| | `--clock-control none` | `--clock-control base` |
|---|---|---|
| Graphics clock during the calls | 765 MHz, with one burst of 1.7 to 1.8 s at 1125 to 1230 MHz | 765 MHz throughout |
| fam04 f32 GEMM 949×25×227 (Triton) | 6 calls at 9.6 µs, then 144 at 14.5 µs | 150 calls at 14.5 µs |
| fam01 fp16 GEMM 2048³ (cuBLASLt) | 4 calls at 92.3 µs, then 146 at 130.3 µs | 150 calls at 130.4 µs |
| fam04 f32 GEMM 1775×4322×952 (Triton) | 137 calls at 1120 µs, then 13 at 1699 µs | 150 calls at 1798 µs |

- The idle clock is 210 MHz and the maximum 1410 MHz. With `none`, the driver raises the clock for a moment and then holds 765 MHz, which is the frequency ncu's `base` locks. So `none` does not measure at a boosted clock either: most profiled calls run at 765 MHz, and a varying number of early ones run faster.
- The kernel time follows the clock. For the large GEMM it is inversely proportional to the sampled clock: 1798 µs at 765 MHz, 1699 µs where the samples read 810 MHz, 1120 µs where they read 1230 MHz. The other two kernels gain less than the clock ratio (1.41 × for 1.47 ×, 1.51 × for 1.59 ×). The calls carry no time stamps, so which call ran at which sample is inferred from the order.

**What it does to the protocol** (the same probe; four processes per value, interleaved, 3 warm-up and 10 timed calls each; then the full ABBA protocol with one program as two sides, judged by the gate's own rule):

| | `none` | `base` |
|---|---|---|
| Spread of the process medians, small f32 GEMM | 1.135 | 1.003 |
| Spread of the process medians, fp16 GEMM | 1.530 | 1.011 |
| Spread of the process medians, large f32 GEMM | 1.063 | 1.002 |
| A/A: false M5 flags (6 comparisons) | 1 | 0 |
| A/A: largest deviation of an overall ratio from 1 | 8.6% | 0.33% |
| A/A: comparisons beyond M4's 1.02 | 4 of 6 | 0 of 6 |

With `none`, even the fast level differs between processes (the large GEMM: 1108 to 1178 µs), because the burst is not always at the same frequency. That is what produced the false M5 flag: one side was 9% slower than the other in both halves, with the same program.

The first full runs under `base` agree with this:
- Job 3613246 (7 kernel workloads and ResNet18, 1 to 51 kernels per call, cold and warm): the medians of the two ABBA halves of every workload are within 0.6% of each other.
- Job 3613283, a second A/A run on another node, with the source-built and the stock plugin as the two sides of three identical programs (fp16 GEMM, small f32 GEMM, and a conv2d with 5 kernels per call), cold and warm: no false flag in 12 comparisons, and no overall ratio further than 0.64% from 1.
- Between nodes the same program differed more than inside a run: the small f32 GEMM measured 14.46, 14.72 and 14.54 µs on three nodes (1.8%). Every ratio of the protocol is formed inside one ABBA run on one node; times of different jobs are not compared.

**Setting.** `timing.ncu_clock_control` is `base`. It is one value for the whole experiment:
- Every record names its value. `tools/evaluate_gate.py` refuses a gate run whose timing or remeasure records were taken under different values, and reports the value in its result (`timing_conditions`).
- It is ncu's own default. It deviates from the IREE part's protocol; the user confirms it, and tells the other parts, before round 1.

**What a time under `base` is.** A kernel time at the base clock, 765 MHz:
- It is 1.4 to 1.6 × the time at the clocks the burst reached, and the factor differs between kernels (above). A ratio between two programs can therefore differ by a few percent from the ratio at a boosted clock. The measured ratios are statements about the A100 at its base clock.
- The time at the maximum clock was not measured: no profiled call ran there under either value.

**The A/A test.** `tools/run_workload.py <wid> --side v1=<snapshot> --side vr=<the same snapshot> --aa --out <dir>` times one identical program as two sides through the full protocol, and `tools/noise_floor.py <dir>` applies the gate's M5 rule to the result. Whatever it reports is noise. Records go to `<dir>/aa/` and never reach a gate.

**Rules:**
1. In S0, run the probe with v1 on at least one small, one medium and one large workload of round 1, into `versions/v1/timing_noise/` (`references/TOOLS.md`). The numbers above come from four workloads on two nodes in one night.
2. Report the A/A result (false M5 flags, largest deviation of an overall ratio) next to every gate decision and every pairing table.
3. A single workload's ratio inside the A/A deviation is not evidence of a change. Re-measure it (`--remeasure`) before it is cited.
4. Never change `timing.ncu_clock_control` between two measurements that are compared. A change of the value is a change of the measurement protocol: it needs the user's OK, a ledger entry, and new v1 baselines.
5. Read the raw calls when a ratio surprises. Under `base`, the first timed call of a process was up to 7% above the others for the small kernel, and one call in 20 of a conv2d record took 5 × the others; the median absorbs both, a mean would not.

**Not established:** the A/A deviation (two sides timed in their own processes) for the attention families and for whole models, and on the other 22 nodes of the queue; whether the same holds on the other parts' GPUs.
