# XLA port notes

*What was changed to turn the IREE framework into the XLA part, what was tested and how, and what is still open. Written 2026-11-24 and 2026-11-25.*

The skills and references are the authority for how the experiment runs. This note is the record of the port.

## 1. Starting point

- **Base:** the IREE part's `main` branch at `ee739c23` (the implemented "skills v2"), not the `archive/1117-snapshot` branch that was checked out locally. `main` is the framework its owner runs today, and its two documents (`docs/SKILL_DESIGN_JOURNEY.md` §11, `docs/KERNEL_CORPUS_TO_WORKLOAD_CONTRACTS.md` §13) say what a port must replace.
- **Group decision of 2026-11-24:** experts must be written or tuned for the target GPU; teammates adapt the IREE skills; target date December 3.
- **Target:** XLA on an NVIDIA A100-PCIE-40GB (sm_80), TACC Lonestar6, project `ASC26098`.

## 2. What was kept, replaced, added and removed

| Part | Status | Notes |
|---|---|---|
| Round structure, data tiers, verdicts, ledger rules | Kept | `references/PROTOCOL.md` |
| Merge gate M1–M7 and its thresholds | Kept, to be confirmed | `references/MERGE_GATE.md`; only the words changed ("kernel" for "dispatch", Bazel tests for lit tests) |
| P1–P8 design audit and scorer | Kept | Examples reworded for HLO |
| Workload contract families and their float64 oracles | Kept | `tools/harness/workloads.py` is the IREE file; contracts keep their sha256. One addition: the torch reference device is the GPU when present, the CPU otherwise (local tests only) |
| Shape generators, suite, gate evaluator, usage accounting | Kept | `shapes.py`, `suite.py`, `gate_collect.py`, `usage.py` unchanged. `evaluate_gate.py` has one addition: it stops when the timing records of one gate run name different timing backends or clock settings, and prints the condition with the decision |
| Model-suite rule and seeded order | Kept | Eligibility is decided by XLA v1 on the A100 |
| Compiler integration | **Replaced** | `references/XLA_INTEGRATION.md`; `tools/harness/xla_side.py`, `export.py`; `run_workload.py`, `models.py`, `snapshot_build.py`, `register_version.py`, `preflight.py`, `dispatch_timing.py` rewritten or adapted |
| Measurement | Kept, with two additions and one proposed deviation | `references/MEASUREMENT.md` §9 (autotuning) and §11 (GPU clock); `ncu --clock-control base` where the IREE part passes `none`; warm threshold 40 MiB for the A100's L2 |
| Skills | **Rewritten** as `xla-*` | Same five roles; a pairing stage S1b was added to the orchestrator |
| Expert evidence | **New** | `inputs/expert_corpus_a100/`, `tools/corpus/`, `tools/pair.py`, `tools/harness/references.py`, `ref_side.py` |
| Cluster handling | **New** | `references/TACC.md`, `tacc/` |
| Timing-noise check | **New** | `run_workload.py --aa`, `tools/noise_floor.py`, `tacc/timing_noise.slurm`, `references/MEASUREMENT.md` §11 |
| One writer per cache entry | **New** | `harness/common.py` `cache_lock` and `once`: jobs on several nodes share `artifacts/` (decision 14) |
| IREE pairing table and batches | Moved to `inputs/reference/` | Kept for the contracts only; their numbers are IREE on an RTX 5060 Ti |
| `third_party/iree`, IREE patches, IREE integration and mapping references | Removed | |
| Expert wrappers of experts tuned for other GPUs (10 families) | Removed | Kept: fam01, fam14, fam16, fam17, fam19 (CUTLASS `Sm80`) and the FlashAttention-2 driver |
| Submodule placeholders of 8 expert sources with no sm_80 kernels | Removed | Reasons in `third_party/kernel_refs/README.md` |
| ELF run-path rewriting in snapshots | Removed | XLA's plugin is one library; nothing to relocate |

## 3. Decisions made in the port

Each is a choice that someone could have made differently. All need the user's confirmation before round 1.

1. **A side is a snapshot of XLA's PJRT GPU plugin, loaded by the pinned stock jax.** The plugin holds the compiler and the runtime. The alternative, XLA's own command-line runners, would need hand-built protobuf inputs and could not run whole PyTorch models as directly.
2. **The frontend is torchax → jax → StableHLO**, fixed for the experiment (torch 2.14.1, torchax 0.0.14.dev20261124, jax 0.12.1). The stable torchax 0.0.13 does not import with this torch.
3. **Full f32 precision in the frontend** (`jax_default_matmul_precision = highest`). jax's default lets XLA use TF32 tensor cores for f32 GEMMs on Ampere, which fails the f32-accuracy contracts (§5). This changes what XLA v1 generates for f32 workloads.
3a. **One import rule for fp16 attention** (fam11, fam09): the export is the contract's reference composition, `(q / sqrt(D)) @ k^T` with an f32 softmax, not torchax's lowering of `scaled_dot_product_attention`. The lowering rounds the fp16 logits twice and missed the contract's bound on one shape on the A100 (§5.3). The IREE part has a matching rule for its own frontend.
4. **The compiled program is XLA's serialized executable; identity is by generated code.** Compile once, save `m.xla`, replay it. Two programs are identical when every computation of the optimized HLO and every dumped PTX kernel has the same hash.
5. **Autotuning protocol** (`MEASUREMENT.md` §9): v1 keeps XLA's defaults; one compile per side; a later side starts from a copy of the earlier side's autotune cache, and each compile records how many instructions it tuned itself; `--fresh-autotune` for patches that change autotuning.
6. **Expert corpus by a text-only inventory**, class `sm80-native` only, 1,000 units in 10 batches of whole families (`docs/A100_EXPERT_CORPUS.md`).
7. **Pairing happens inside the round** (stage S1b, `tools/pair.py`), not in a separate study before it, so that the agent can start from the corpus. The hidden held-out families must therefore be removed from `inputs/` before round 1.
8. **Contracts and training shapes are the IREE part's**, so both stacks are measured on the same workloads. Only 179 of the 1,000 corpus units map to a contract today: they lie in 11 of the 67 corpus families and use 9 of the harness's 22 contracts.
9. **Memory caps are classes** (`build`, `other`) sized per machine. Lonestar6 cannot enforce them (cgroup v1); the wrapper measures and reports instead.
10. **XLA is built in XLA's official build container** under Apptainer, because its hermetic compiler needs a newer glibc than the cluster has. **The build flags follow the jax release**, not XLA's `pjrt_x86_cuda12_release`: clang compiles XLA's CUDA sources, CUDA 12.9.1, device code for sm_80 only (`config/experiment.json` → `xla_v1.bazel_flags`; §6 problem 11).
11. **Integer outputs may be widened** to the contract's integer type (jax's top-k returns int32 indices; the contract says int64). Nothing else is converted.
12. **This folder is a plain directory, not a git repository.** Nothing was committed or pushed anywhere.
13. **`ncu --clock-control base`, not the IREE part's `none`** (`timing.ncu_clock_control`). On the A100 the graphics clock sets the kernel time, and with `none` the driver moves it during a profiled process: identical programs then measure up to 1.5 × apart, and the gate's own rule flagged one of them as a regression. With `base` they agree within about 1% (§5.4). Every timing record names its value, and the gate refuses a run that mixes values. The price: all times are times at the base clock, 765 MHz.
14. **One writer per entry of the shared cache.** Jobs on several nodes share `artifacts/`. A case, an export, a compile, a check and a kernel count are each made by one process under a lock directory; another job that wants the same entry waits and reads it. Without this, two jobs that compile the same module at the same moment mix their files, and since two autotuned compiles need not agree, the result could be a program whose recorded identity is not the code that ran.

### Decisions before round 1 (2026-11-25, delegated by the user)

On 2026-11-25 the user delegated the hidden held-out draw (at random, the number left to the agent) and every decision before round 1 that needs no significant human judgment, and asked to be given the candidate strategies with their numbers at the end of the round. Each decision is recorded with its reason in the status texts of `config/experiment.json`; this table is the summary.

| What | Decision | Why |
|---|---|---|
| Hidden held-out split | 2 families, drawn blind with `tools/corpus/draw_heldout.py`; the result is in a folder next to `Final_Project/` and has not been opened by the agent | The protocol asks for about 15 to 20% of the contract families: of 9 that is 1.4 to 1.8, and 2 is nearer to that range than 1. No two share an operator category. fam01 and fam17 were excluded: their pairing had been read (problem 23). The protocol gives the draw to the user; a blind tool keeps what a delegated draw can keep of that rule |
| GPU clock under ncu | `base`, confirmed | With `none` the gate's own rule flagged one of six comparisons of identical programs (§5.4). A deviation from the IREE part, which its owner should be told about |
| Frontend: x64, matmul precision `highest`, attention import rule | Confirmed | The f32 workloads fail their oracle with jax's default (TF32); the attention rule was checked on the A100 (15 of 15 pass, §5.3) |
| Autotuning protocol | Confirmed | Seeding and the count of what each compile tuned itself were verified on the A100 (§5.2) |
| Merge-gate thresholds, evaluation shapes per family, candidate and build-fix limits, reduced protocol, lower bound, tuning opportunities, model-suite rule | Kept as inherited | Both stacks then run one protocol. Identical programs differed by 0.3 to 0.9% here, below every threshold; S0's noise probe checks that again on round-1 workloads |
| Order of the rounds | Kept as drawn (corpus-batch order) | Moving conv2d forward after its gap was seen would be a choice informed by results. A round may close without a candidate |
| Stop after triage, before implementing | Off (`checkpoints.after_triage_before_implement: false`; the IREE part has it on) | The user chooses among the candidates after the gate has measured them, and asked not to be stopped before that. The gaps and proposals are still shown, without waiting |
| Timing shortcut for whole models | Stays off | Not validated on XLA; S0 runs the check |

What the agent saw of the split: only counts (7 contract families and 5 rounds are left). Which families are missing can be worked out from the round inputs as rounds are run; the agent reads only the current round's entry.

## 4. What was tested, and where

| Check | Where | Result |
|---|---|---|
| Unit tests of the tools (99) | Mac (Python 3.9 and 3.12) and a Lonestar6 login node (3.12) | Pass |
| All 22 contract families, normal and scaled inputs, through export → compile → serialize → load → run → oracle | Mac, XLA CPU backend | 43 of 44 passed with the first export. The one failure was an fp16 attention shape at 1.04 × its bound; with the import rule of decision 3a the attention shapes tried (fam11, fam09, fam20; 7 workloads) pass at 0.40 to 0.84 × |
| KernelBench ResNet18, ResNet101, DeepNarrowMLP through torchax | Mac, CPU | Match torch float32 to 1e-7; ResNet18 passes its float64 oracle through the harness |
| `tools/pair.py` plumbing (XLA side, a torch reference, ABBA, labels) | Mac, CPU, wall-clock timing | Runs; CPU numbers are meaningless and were not kept |
| A/A mode and `tools/noise_floor.py`; `tacc/timing_noise.py` with ncu and nvidia-smi faked | Mac | Run; the probe then ran on the A100 (§5.4) |
| Two processes running the same workload at the same moment, real compiles | Mac, XLA CPU backend | Both finish; one case, one export and one compile per key are made, and no lock or temporary file is left |
| Everything on the A100 | Lonestar6 | §5 |

The CPU runs prove the plumbing, not GPU behaviour.

## 5. Results on the A100

Node: A100-PCIE-40GB, compute capability 8.0, driver 570.195.03, `ncu` 2025.1.0 from the `cuda/12.8` module; the plugin reports `cuda 12090`. Unless said otherwise the side is `v1-stock`, the plugin of the pinned jax wheel: XLA at the v1 commit as the jax release built it. Jobs are listed in §8, and `docs/a100_results/` holds the result files behind §5.3 to §5.5.

### 5.1 The harness works end to end (validation job 3613028)

| Step | Result |
|---|---|
| Preflight | GPU, toolkit, XLA source commit and frontend pins as configured; no problem reported |
| CUTLASS Ampere examples built for sm_80 with `nvcc -arch=sm_80`, sources unchanged | All 8 build in 13 to 24 s and pass their own check: examples 14, 16, 18, 23, 27, 35, 42 and 47 (job 3613282, with the flags CUTLASS's own build passes; in this job my command lacked one of them and example 35 did not build) |
| Negative controls | With CUTLASS's flags both controls **build for sm_80 and exit 0**: the Hopper example 48 prints that it requires a Hopper GPU, the Ada FP8 example 58 prints "Failed". Neither a build nor an exit code is evidence that an expert runs; its own verdict or the oracle is |
| Export → compile → oracle → kernel count → ABBA timing, 8 kernel workloads | 7 pass their float64 oracle and were timed; fp16 attention failed with the export of that time and passes with the corrected one (§5.3) |
| Three copies of one compiler as v1, v_r and candidate | Identity says unchanged; the three sides are aliased and timed once. **This did not show that seeding works:** in this job the seed copy transferred nothing (§6 problem 16), so the three compiles agreed on their own |
| KernelBench ResNet18 (level 3, problem 9, batch 2) as a whole model | Passes its float64 oracle; 51 kernels per forward pass; 2412 µs cold, 2384 µs warm |

What XLA v1 generated and how it timed in this job (cold, with `--clock-control none`, the setting at that time; µs per call, median over both halves, and the two half medians). **These times mix two clock levels (§5.4); the times to use are in §5.5:**

| Workload | Oracle | XLA v1's choice | Kernels per call | Compile | Time per call |
|---|---|---|---|---|---|
| fam01 GEMM fp16, 2048³ | pass (0.50 × bound) | A cuBLASLt call (`__cublas$lt$matmul`); no generated kernel | 1 | 10.7 s | 129.6 (129.9 / 93.2) |
| fam01, the same shape, scaled inputs | pass (0.50 × bound) | the same | | | correctness only |
| fam04 GEMM f32, 949×25×227 | pass (2.7e-7; tolerance 1e-4) | A Triton GEMM fusion (`__triton_nested_gemm_fusion`) | 1 | 40.5 s | 10.2 (9.6 / 14.4) |
| fam04 GEMM f32, 1775×4322×952 | pass (5.5e-7) | the same kind | 1 | 12.0 s | 1206 (1171 / 1223) |
| fam07 RMSNorm, 5×3072 | pass (0.30 × bound) | A Triton fusion (`__triton`) | 1 | 8.5 s | 4.3 (3.7 / 5.3) |
| fam17 conv2d, 1×32×32×32×32×3 | pass (1.8e-7) | cuDNN (`__cudnn$convForward`) plus three generated kernels | 5 | 22.9 s | 43.8 (43.8 / 43.8) |
| fam21 top-k, 113×8835×1 | pass | XLA's own top-k kernel (`__gpu$TopK`) plus a loop fusion | 2 | 6.8 s | 15.9 (14.8 / 20.1) |
| fam11 attention fp16, 3×8×233×233×128 | **fail** (1.117 × bound) with the first export; 0.66 × with the corrected one (§5.3) | Triton GEMM fusions and a Triton fusion; no library call | 3 generated kernels | 9.8 s | not timed |

Three things in this table matter for the experiment:
- **XLA already sends the large fp16 GEMM to the vendor library, and the convolution to cuDNN.** For those families the open-source expert has to beat cuBLASLt or cuDNN, or the family is a regression check (`.claude/skills/xla-expert-triage` says how to treat it). The first pairing (§5.6) shows both cases: the GEMM expert does not beat XLA v1, the convolution expert does. XLA's own generated GEMM appears for f32, for small fp16 shapes and inside attention.
- **Compile time is seconds to tens of seconds per module**, most of it autotuning.
- **The half medians of one program differ by up to 1.5 ×** in this table. That was the GPU clock (§5.4).

### 5.2 Autotuning is not repeatable

The fp16 GEMM 2048³ module was compiled three times by the same compiler from empty autotune caches. All three compiles chose cuBLASLt, but not the same cuBLASLt configuration: one took `stages_id` 10, two took `stages_id` 9 (same algorithm and tile). The generated programs therefore differ, and the identity check says so. On this GPU one compile of XLA v1 is one sample, as `references/MEASUREMENT.md` §9 assumes.

The protocol's answer is to start a later side's compile from the earlier side's autotune cache. **That did not work until 2026-11-25** (§6 problem 16): the noise probe's A/A run of this workload was refused because its second, "seeded" side had compiled to the other program. The copy was fixed and then checked on the A100 (job 3613246, §5.5): for all 8 workloads the second side received every cache entry of the first and tuned nothing itself, and the fp16 GEMM came out identical on both sides. With one compiler only (job 3613260, the source build): in the chain v1 → v_r → candidate the first side tuned one instruction and the two later sides received its entry and tuned nothing; and three fresh compiles of the fp16 GEMM, each compiled once more from its own cache, were reproduced exactly, in 0.24 s instead of 2 to 4 s. In that job the three fresh compiles happened to agree, on the program that the cross-check's fresh compile had not produced, so each of the two programs has now been reproduced from a seed.

### 5.3 fp16 attention: a frontend rounding order, not a compiler defect

- With the first export, fam11 missed its bound on the A100 by 12% on one shape (max error 2.21e-3; bound 1.98e-3, which is 2 × the error of torch's fp16 reference + 1e-5).
- That export was torchax's lowering of `scaled_dot_product_attention`: `(q @ k^T) * scale`, which rounds the fp16 logits twice. On XLA's CPU backend the same module passes (0.45 ×); the twice-rounded logits followed by an f32 softmax give exactly the A100's error there (1.117 ×).
- The export now uses the contract's reference composition, `(q / sqrt(D)) @ k^T` with an f32 softmax (decision 3a).

**Rechecked on the A100** (job 3613197, `v1-stock`, all 15 attention training workloads, each against its float64 oracle; worst error as a fraction of the bound):

| Family | Workloads | Result | Worst error / bound |
|---|---|---|---|
| fam11 attention prefill, forward (fp16) | 5 (one with scaled inputs) | all pass | 0.48 to 0.66; the shape that failed is now at 0.66 |
| fam09 attention decode with a KV cache, one query row (fp16) | 5 (one scaled) | all pass | 0.20 to 0.49 |
| fam20 attention backward (fp16) | 5 (one scaled) | all pass | 0.74 to **0.91** |

fam20 has little margin. It is exported from the contract's own module, which scales after the matmul, so no import rule applies to it. A shape of the sealed evaluation set may therefore fail at v1; the protocol then lists it as a known failure of v1 (`versions/v1/known_failures.json`), it does not drop it.

XLA v1 generates its own kernels for attention: Triton GEMM fusions and Triton fusions, with one cuBLASLt call in the largest fam20 shape. Compiles take 7 to 11 s, except 74 s for fam11 3×8×233×233×128.

### 5.4 Timing noise: the GPU clock

With `--clock-control none`, the calls of one unchanged program sat on two levels about 1.4 × apart. The probe (job 3613196, three GEMM workloads, `v1-stock`) found the cause and what removes it. `references/MEASUREMENT.md` §11 has the full tables; the raw result is `docs/a100_results/timing_noise_3613196.json`.

- **Cause.** `nvidia-smi`, sampled every 100 ms during 150 profiled calls, shows the graphics clock at 765 MHz for most of the process, with one burst of 1.7 to 1.8 s at 1125 to 1230 MHz (idle is 210 MHz, the maximum 1410 MHz). The calls of the burst are the fast level. For the large GEMM the kernel time is inversely proportional to the sampled clock: 1798 µs at 765 MHz, 1120 µs at 1230 MHz.
- **With `--clock-control base`** the clock stays at 765 MHz and every one of the 150 calls is on one level, for all three workloads.

| | `none` | `base` |
|---|---|---|
| Spread of the medians of 4 identical processes: small f32 GEMM / fp16 GEMM / large f32 GEMM | 1.135 / 1.530 / 1.063 | 1.003 / 1.011 / 1.002 |
| A/A through the full protocol, judged by the gate's rule: false M5 flags in 6 comparisons | 1 | 0 |
| A/A: largest deviation of an overall ratio from 1 | 8.6% | 0.33% |
| A/A: comparisons beyond M4's 1.02 | 4 of 6 | 0 of 6 |

So the configuration now says `base` (decision 13). Three limits:
- **All times are times at 765 MHz**, 1.4 to 1.6 × the times at the burst's clock, and the factor differs between kernels. Every time in §5.1 was taken with `none` and mixes both levels; the times in §5.5 are taken with `base`.
- The probe covered three single-kernel GEMM workloads on one node. A second A/A run on another node added the fp16 GEMM, which the probe had to skip because of problem 16, and a conv2d with 5 kernels per call (§5.5): no false flag, at most 0.64% off. The attention families, whole models and the other nodes of the queue are not covered.

### 5.5 The source build of XLA v1, and what it generates

- **The build passes** (job 3613195, `development` queue, 128 cores): 34,075 actions in 16 min 37 s, with the jax release's flags (decision 10). The snapshot is `snapshots/v1`: the plugin (334 MB) and XLA's `hlo-opt`, `run_hlo_module` and `hlo_runner_main`. The plugin loads on the cluster's own glibc, outside the build container.
- **It generates the same programs as the stock jax plugin** (job 3613246): 7 kernel workloads and ResNet18, the source build compiled first and the stock plugin compiled from the source build's autotune cache. All 16 compiles pass their oracle, and identity says unchanged for all 8 workloads.
- **Seeding works across the two builds:** the stock compiles received every cache entry of the source build (1 to 24 per workload) and tuned no instruction themselves.

Times of XLA v1 (the source build) with `--clock-control base`, µs per call; cold is the median over both halves, with the two half medians:

| Workload | XLA v1's choice | Kernels per call | Cold (half a / half b) | Warm |
|---|---|---|---|---|
| fam01 GEMM fp16, 2048³ | cuBLASLt | 1 | 130.8 (131.2 / 130.5) | 130.2 |
| fam04 GEMM f32, 949×25×227 | Triton GEMM fusion | 1 | 14.72 (14.72 / 14.72) | 14.02 |
| fam04 GEMM f32, 1775×4322×952 | Triton GEMM fusion | 1 | 1798.5 (1798.2 / 1799.6) | not required |
| fam07 RMSNorm, 5×3072 | Triton fusion | 1 | 5.44 (5.44 / 5.44) | 5.15 |
| fam11 attention fp16, 3×8×233×233×128 | Triton GEMM fusions and a Triton fusion | 3 | 50.42 (50.43 / 50.35) | 47.49 |
| fam17 conv2d, 1×32×32×32×32×3 | cuDNN plus generated kernels | 5 | 44.91 (44.94 / 44.90) | 41.82 |
| fam21 top-k, 113×8835×1 | XLA's top-k kernel plus a loop fusion | 2 | 20.46 (20.58 / 20.43) | 17.73 |
| KernelBench ResNet18, batch 2 | cuDNN, Triton GEMM fusion, loop and input fusions | 51 | 2434.9 (2434.7 / 2435.2) | 2407.0 |

- The two half medians now agree within 0.6% for every workload (they were up to 1.5 × apart in §5.1).
- One call in 20 of the conv2d record took 224 µs instead of 45. The median ignores it; a mean would not.
- The first process that loaded the new plugin needed 76 s before it compiled anything; every later one about 6 s.

**The two builds also run at the same speed** (job 3613283): the source build and the stock plugin, each timed in its own processes on three identical programs (fp16 GEMM, small f32 GEMM, conv2d with 5 kernels per call), cold and warm. In 12 comparisons judged by the gate's rule there is no flag, and the largest deviation of an overall ratio from 1 is 0.64%; for the conv2d it is 0.2%. So v1 built from source stands for the XLA that jax users get, in generated code and in speed, on these workloads.

**The same program on three nodes:** the small f32 GEMM measured 14.46 µs on node v330-001, 14.72 µs on v330-009 and 14.54 µs on v330-011 (cold, `base`), 1.8% apart; the large one 1798.4 and 1798.5 µs on two of them. Sides are compared inside one ABBA run on one node, which the protocol does; times of different jobs are not compared.

**The experiment side works on the GPU** (job 3613267): the small f32 GEMM compiled once more with `xla_gpu_autotune_level=0`. The flag reached the compiler (no instruction was tuned and no cache entry written). For this workload the untuned program is the autotuned one, so the two sides were recognized as identical and timed once; a case where a flag changes the program has not been run on the A100.

### 5.6 A first pairing: GEMM at parity, conv2d with a gap

Two families were paired against the source-built v1 as a test of the pairing stage (jobs 3613247 and 3613420; `tools/pair.py`, `tacc/pair_families.slurm`). Every side was checked against the float64 oracle and timed in one ABBA session per shape, with `--clock-control base`. Times are cold, µs per call. The records are a test outside any round (`docs/a100_results/pairing_demo/`); round 1 pairs its families again in S1b.

**fam01, GEMM fp16.** Expert: the CUTLASS stream-K GEMM of example 47 in four configurations, built for sm_80 from unchanged sources (18 s). Vendor reference: cuBLAS.

| Shape | XLA v1 | What XLA v1 generated | cuBLAS | Best CUTLASS configuration | XLA ÷ fastest reference | Label |
|---|---|---|---|---|---|---|
| 43×2552×24 | 7.39 | its own Triton GEMM kernel | 8.26 | 12.21 | 0.90 | parity |
| 3277×184×56 | 8.59 | its own Triton GEMM kernel | 11.98 | 13.62 | 0.72 | XLA fastest |
| 2048×2048×2048 | 130.75 | a cuBLASLt call | 129.09 | 136.59 | 1.01 | parity |
| 1775×4320×952 | 150.19 | a cuBLASLt call and a loop fusion | 138.50 | 145.36 | 1.08 | parity |

Family result: **parity** (geomean 0.92 against the fastest reference, 0.78 against the best expert). One CUTLASS configuration fails the oracle on 2048³ and is left out there. For this family there is no gap to explain: it is a regression check.

**fam17, conv2d forward.** Expert: the CUTLASS Ampere tensor-core convolution of example 16 (10 s to build). Vendor reference: cuDNN through torch.

| Shape | XLA v1 | What XLA v1 generated | cuDNN (torch) | CUTLASS | XLA ÷ fastest reference | Label |
|---|---|---|---|---|---|---|
| 1×32×32×32×32×3 | 44.22 | a cuDNN call and generated kernels, 5 kernels per call | 48.61 | 28.40 | 1.56 | gap, readable |
| 1×131×131×24×56×3 | 75.94 | the same, 5 kernels per call | 84.42 | 49.12 | 1.55 | gap, readable |
| 1×154×154×40×16×5 | 325.10 | a cuDNN call and input fusions, 4 kernels per call | 1562.27 | 107.84 | 3.01 | gap, readable |
| 30×11×11×120×168×5 | 221.09 | a cuDNN call and input fusions, 8 kernels per call | 221.39 | 88.06 | 2.51 | gap, readable |

Family result: **gap, readable** (geomean 2.07 over the four training shapes; the two halves of every ABBA session agree within 0.7%). The expert runs one kernel where XLA v1 runs a cuDNN call with several kernels around it, and it is 1.5 to 3 × faster on every shape. Against torch's cuDNN call, XLA v1 is as fast on one shape, about 10% faster on two, and 4.8 × faster on the fourth (1×154×154×40×16×5), where XLA's program ran 4 kernels per call and torch's 9. This is a measurement, not a diagnosis: where the time goes (the cuDNN algorithm, the kernels around it, the data layout each side is given) is the triage stage's question.

What the test showed about the tools:
- The pairing stage works end to end on the A100: wrapper build, oracle check of every side, kernel counts, ABBA timing, labels, table.
- A training shape took 11 to 19 minutes with 5 or 6 sides (fam01; the 19 include the first load of the plugin) and about 8.5 minutes with 3 sides (fam17); a scaled-input workload, which is checked but not timed, about 2 minutes. The two families together needed about 1 h 45, so the first job was stopped by its 1 h 30 limit during the last shape. A second job with the same output directory (3613420, 13 min 29 s) kept the nine finished records, measured the last shape and rebuilt the table. Size a pairing job from these times, with a margin, or use one job per family.
- The stopped job left a lock on the cache entry it was writing (the expert's oracle check of the last shape). The second job printed the lock's holder, found that the holder's process no longer existed, took the lock over on its first look and made the entry again; no lock was left afterwards. Both jobs happened to run on the same node (v330-005), so this used the lock's pid test. The other test, which asks Slurm about a holder on another node, was then run on an A100 node by itself (job 3613432 on v330-002, validation step 12, `tacc/lock_check.py`, 44 s): `squeue` is there (`/usr/bin/squeue`); a planted lock whose holder named another node and an ended job (3612928) was taken over at once; a planted lock whose holder named the running job was left alone, and the caller stopped after its 40 s wait, naming the lock.

## 6. Problems met, and what was done

| # | Problem | Fix |
|---|---|---|
| 1 | `uv` crashed on the login node (8 GB virtual-memory limit) | pip for installs |
| 2 | NumPy 2.5 refused to import on the GPU nodes: their virtual CPUs do not report x86-64-v2 | NumPy pinned to 2.2.6 |
| 3 | `nproc` printed 1 on a 128-core node, giving `bazel --jobs=0` | Lonestar6 exports `OMP_NUM_THREADS=1`, which GNU `nproc` obeys; unset it, use `nproc --all` |
| 4 | XLA's hermetic clang 22 would not run: it needs glibc ≥ 2.34, the cluster has 2.28 | Build inside XLA's build container (Apptainer) |
| 5 | My runner rejected the backend because jax names the CUDA platform `gpu` | Accept `gpu` and check that the plugin's version string says `cuda` |
| 6 | Compiles that need CUDA's libdevice failed: XLA searched next to the snapshot's plugin | Set `xla_gpu_cuda_data_dir` to the venv's CUDA package for every side |
| 7 | f32 GEMM failed its f32-accuracy oracle on XLA v1 | jax's default precision allows TF32; the frontend now asks for `HIGHEST` (decision 3) |
| 8 | XLA dumped no PTX, so identity saw only HLO | Set `xla_dump_emitter_re=ptx` (found in `gpu_compiler.cc`) |
| 9 | The memory cap claimed to be enforced on cgroup v1, where systemd ignores it | The wrapper now enforces only on cgroup v2 and says `enforced=no` otherwise |
| 10 | Enumerating CUTLASS's library kernels would have executed its Python generator | Not done: the session's permission check refused to run downloaded code, and that was not worked around. The corpus uses a text-only inventory |
| 11 | XLA's own `--config=pjrt_x86_cuda12_release` failed after 16 minutes: it compiles XLA's CUDA sources with nvcc 12.9, which cannot parse the toolchain's libc++ 22 headers | The jax 0.12.1 release builds its cuda12 plugin with clang for this reason. The build flags now follow it (`xla_v1.bazel_flags`), and the build passes (job 3613195, §5.5) |
| 12 | fp16 attention missed its accuracy bound on the A100 | A rounding order in torchax's lowering; the export now uses the contract's reference composition. Rechecked on the A100: all 15 attention training workloads pass (job 3613197, §5.3) |
| 13 | Identical programs time on two levels 1.4 × apart | The GPU's graphics clock, which the driver moves when ncu leaves it free. The tools now pass `--clock-control base` (§5.4, decision 13) |
| 14 | Bazel's disk cache on `$SCRATCH` logs "Device or resource busy" on some renames | Lustre refuses them; those entries are not cached. Left as it is |
| 15 | The shared login connection to Lonestar6 ended while jobs ran | The first login was a plain `ssh ls6` in a terminal, which is the shared connection itself. `ssh -fN ls6` keeps it in the background (`references/TACC.md` §6) |
| 16 | **Autotune seeding copied nothing on the GPU.** My runner copied the top-level files of the earlier side's cache directory; XLA keeps its entries one directory down, per device. Every "seeded" compile before 2026-11-25 was in fact a fresh one. Found when the noise probe refused an A/A run because two sides of one compiler differed | The copy takes the whole tree; each compile records how many instructions it tuned itself (`autotune_tuned_here`, 0 for an unchanged compiler); seeded compiles got a new cache key, so the old ones are never reused; the validation job now tests that a seeded compile reproduces its seed's program. No gate or pairing result had been recorded with the faulty seeding |
| 17 | Two jobs that reach the same workload at the same moment would have written the same cache entry together (case, export, compile, check) | One writer per entry, under a lock directory that names its holder (decision 14). A compile directory left without its final record by a killed job is removed before the next compile, so that its dumps cannot enter the new program's identity |
| 18 | A running job's log stayed empty for half an hour | `grep` and `cut` buffer when writing to a file. The probe's script flushes every line, and the probe rewrites its result file after every stage |
| 19 | The shared login connection ended a second time, at about 01:57 on 2026-11-25, with five jobs running or queued | Cause not established. The jobs do not need the connection and ran on. It was opened again at 02:48; the jobs' results were read then (§5) and the local changes made in between were copied to the cluster |
| 20 | My five job watchers kept retrying after the connection was gone: each retry was a login attempt without credentials, about 65 in 13 minutes | Stopped by hand. A waiting loop now tests the local control socket first and contacts the cluster only while the connection exists (`references/TACC.md` §6) |
| 21 | The test pairing job was stopped by its 1 h 30 limit with one workload left: I had sized it for less time than two families need (about 1 h 45). It left a lock on the cache entry it was writing | A second job with the same output directory measured the last workload and took the lock over (§5.6). The measured times per shape are in §5.6 for sizing the next pairing job |
| 22 | The waiting loop written into `references/TACC.md` §6 after problem 20 would never have ended for a job that finished while the connection was down: `squeue` forgets a job 5 minutes after its end and then exits 1 ("Invalid job id specified"), which the loop read as a lost connection. Found by looking at `squeue`'s answer for an ended job, before a watcher hung on it | The loop now ends on that answer too, and the reference says what `squeue` returns in each case |
| 23 | The test pairing (§5.6) was read before the hidden held-out split was drawn, although the protocol asks for the split first (`references/PROTOCOL.md` §2) | Not reversible: fam01 and fam17 can no longer be held out. The other seven contract families can (§7, item 3) |

Attempts 1 and 2 of the validation job ran with problems 5 to 8; their artifacts were moved to `$WORK/xla_a100/validation/attempt1_*` and `attempt2_*`, not deleted.

## 7. Open items

**Decided on 2026-11-25** (see "Decisions before round 1" in §3): the settings of `config/experiment.json`, the held-out split, the order of the rounds.

**Still yours:**
1. **Tell the other parts about the clock setting** (`base` here, `none` in the IREE part; §5.4). Whether their GPUs behave the same is one A/A run (`run_workload.py --aa`) away.
2. Every merge: no compiler change enters the evolving branch without your approval. At the end of a round you get the candidates side by side.
3. Releasing the held-out package, at the very end (Experiment 3).
4. Whether the expert filter stays strict (`sm80-native` only) or also admits generic kernels. It is strict now (group decision of 2026-11-24).
5. Whether to make this folder a git repository and where to push it.
6. Approving the timing shortcut for whole models, if S0's check supports it.

**Running (2026-11-25, 04:35):** S0. `STATE.json` and `versions/ledger.jsonl` say where it stands; the records are written on the cluster and copied here with `tacc/sync.sh pull` (`references/TACC.md` §7).

**Round 1** is fam01 (GEMM fp16) and fam20 (attention backward fp16). fam01 came out at parity in the test pairing. fam20's expert, FlashAttention's forward and backward kernels, was built and wired on 2026-11-25 while S0 ran ("Not done yet", item 2); without it the round would have had no training material.

**Not done yet:**
1. Workload contracts for 56 of the 67 corpus families.
2. Wiring of the grouped-GEMM expert (fam14) into `tools/harness/references.py`. FlashAttention-2 is built for sm_80 (job 3613489, 12 minutes on a CPU node, all 97 sources of its own module, read from its `setup.py` as text and compiled out of tree) and wired for fam20, with torch's three attention backends as vendor references; fam09 and fam11 can use the same module but have no entry yet.
3. S0 itself: registering v1, the noise probe on v1 and on round-1 workloads, the model suite selection, the v1 baseline and the timing-shortcut check.
4. `tools/usage.py` does not separate Slurm queue waits from active time.
5. A build of a patched XLA (a candidate). The v1 build passes; a second build with the same flags should reuse Bazel's disk cache, which has not been tried.
6. No round has been run.

**Not established:**
1. The A/A deviation under `base` for the attention families, for whole models and on the other nodes of the queue. Four workloads on two nodes are covered (§5.4, §5.5).
2. How often XLA v1's autotuner picks differently between two compiles, beyond the one check in §5.2, and which choices differ.
3. Whether `HIGHEST` precision changes XLA's choices for 16-bit dots.
4. Whether every evaluation shape of fam20 stays inside its bound (§5.3).
5. Whether the reduced protocol and the lower bound for slow programs work on the A100: no workload so far ran longer than 60 s, so they are tested with faked runs only.
6. Whether an experiment flag that changes the program is handled correctly on the A100: the one flag tried left the program unchanged (§5.5).
7. Why the conv2d expert is faster than XLA v1 (§5.6). The pairing is a measurement, not a diagnosis; that is the triage stage's work.

## 8. Jobs run on Lonestar6

Project `ASC26098`. Times are run times.

| Job | Queue | What | Run time | Outcome |
|---|---|---|---|---|
| 3612928 | gpu-a100-small | Environment probe | 1:52 | Done: A100 found, `ncu` profiles, an Ampere CUTLASS example builds and passes, a Hopper one does not build |
| 3612981 | development | XLA build | 0 | Cancelled before start |
| 3612982 | development | XLA build | 0:13 | Failed: `--jobs=0` (problem 3) |
| 3612990 | development | XLA build | 0:01 | Failed at once, while fixing problem 3 |
| 3612991 | development | XLA build | 0 | Cancelled before start |
| 3612995 | development | XLA build | 6:31 | Failed: the hermetic clang needs glibc ≥ 2.34 (problem 4) |
| 3612996 | gpu-a100-small | Validation, attempt 1 | 9:37 | Cancelled: my backend check was wrong (problem 5) |
| 3613012 | gpu-a100-small | Validation, attempt 2 | 12:24 | Cancelled after it showed problems 6 to 8 |
| 3613009 | development | XLA build in the container | 17:26 | Failed with 24,513 compile and link actions done: nvcc and libc++ (problem 11) |
| 3613028 | gpu-a100-small | Validation, attempt 3 | 41:16 | Done: §5.1, §5.2 |
| 3613020 | gpu-a100-small | Pairing of fam01 and fam17 | 0 | Held, then cancelled: replaced by 3613247 |
| 3613195 | development | XLA build with the jax release's flags | 16:37 | Done: `snapshots/v1` (§5.5) |
| 3613196 | gpu-a100-small | Timing-noise probe | 30:23 | Done: §5.4 |
| 3613197 | gpu-a100-small | fp16 attention, 15 workloads, oracle only | 20:47 | Done: §5.3 |
| 3613246 | gpu-a100-small | Source build against the stock plugin, 8 workloads | 34:23 | Done: §5.5 |
| 3613247 | gpu-a100-small | Pairing of fam01 and fam17 with v1 | 1:30:12 | Stopped by its time limit with 9 of 10 workloads done: §5.6 |
| 3613260 | gpu-a100-small | Seeding check with one compiler (validation steps 7 and 8) | 8:08 | Done: §5.2 |
| 3613267 | gpu-a100-small | Experiment side on the GPU: one f32 GEMM with autotuning off against on | 4:53 | Done: §5.5 |
| 3613282 | gpu-a100-small | CUTLASS Ampere examples again, with CUTLASS's own flags (validation step 9) | 3:26 | Done: §5.1 |
| 3613283 | gpu-a100-small | The two builds timed against each other on 3 identical programs (`--aa`) | 14:11 | Done: §5.5 |
| 3613420 | gpu-a100-small | Pairing, the last fam17 shape, into the output directory of 3613247 | 13:29 | Done: §5.6. Took over the lock that 3613247 had left |
| 3613432 | gpu-a100-small | Lock check across nodes (validation step 12), 5-minute limit | 0:44 | Done: §5.6. Waited 30 minutes in the queue |

Jobs of the experiment itself, from S0 on, are recorded in `versions/ledger.jsonl` and `rounds/rNN/ledger.jsonl`, not in this table.

Logs: `$WORK/xla_a100/logs/`; results: `$WORK/xla_a100/validation/` (by job id, and `attn_recheck/`, `crosscheck/`, `expcheck/`, `aa_builds/`; the pairing test is in `3613247/rounds/demo/pairing/`). Copies of the result files cited in §5: `docs/a100_results/`.

Service units: 28,379 at the start of the work, 28,365 after the first eleven jobs, 28,314 at 02:52 on 2026-11-25, 28,308 at 03:26 and 28,293 at 04:20, after all 22 jobs: 86 units for 4.8 hours on `gpu-a100-small` and 0.7 hours on `development`, which is about 18 units per A100 hour. `/usr/local/etc/taccinfo` on a login node shows the balance.
