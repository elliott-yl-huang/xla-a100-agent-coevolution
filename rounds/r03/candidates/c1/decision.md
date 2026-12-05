# Decision, r03/c1 (gate run 1)

```
Candidate: r03/c1  (v_r = v3 = aea7e3a5cf6b3994c3c6cccbdceb89f59d0801e1, patch sha256 = 7e3204991dd24f50f4d4c851b7e7398565b76593db7a1bed3691539cc95c83cb)
Mechanism: on compute capability 8.x, op-by-op softmax attention in f16/bf16 (Q·Kᵀ, optional scale, max-subtract softmax, P·V, head dim ≤ 128 and a multiple of 8, no mask, no other user of the scores) is rewritten into XLA's existing cuDNN flash-attention custom call __cudnn$fmhaSoftmax, with the scale folded into fmha_scale; a cuDNN support probe on a scratch module keeps the previous path when cuDNN refuses; gap ids: r03-g1
M1 build/tests:   PASS   (build_and_tests/summary.json: build and 2 test targets after the freeze, executed, not cached; one of them on an A100)
M2 correctness:   PASS   (56 workloads, 0 new failures; excluded and reported: fam20/2x8x417x417x128/normal, v3's known failure, fails on all three sides)
M3 reach:         fam11, 6 eval shapes (11 changed workloads, 45 identical to v3)  -> PASS
M4 gain:          speed G = 1.979 (95% CI 1.801-2.194, n = 6; reduced-protocol 0, lower-bound 0) vs v_r -> PASS;
                  capability 0 of 2 eval workloads newly pass -> FAIL;  M4 -> PASS
M5 hard limit:    worst vs v_r 0.596 (fam11/1x8x1899x1899x128/normal), worst vs v1 0.596 (same workload; v1 and v3 programs identical on fam11), flags 0 -> reproduced 0
M6 review:        0 kernels to review (no model program changed); known regressions worsened: 0
Compile time:     candidate / v_r, median over the 11 changed workloads: 0.94 wall, 0.53 inside XLA   (reported, not gated; the first cuDNN attention compile of a process takes 13 to 22 s)
Autotuning:       decision reuse (the patch changes autotuning: no)
Design re-score:  final stage S = 3.00, REVISE_DESIGN (below the 3.3 bar; every P1-P8 at 3; all hard gates G0-G8 PASS)
Decision:         ELIGIBLE_FOR_HUMAN_REVIEW   (gate_final.json)
M7:               approved by the user on 2026-11-29T20:00Z ("Node fault, approve c1 as v4, draft the TACC ticket"); the attempt-1 hangs on c301-003 are a node fault (the redo stands); integrated as v4 = commit f3d13caa018f on evolve/main (S9)
Not established:  see the list at the end
```

**Read first: the gate ran twice on part of its steps.** Two gate jobs landed on node c301-003, where the candidate's compiles and two of its runs hung to the run limit. I classified that as a node fault, kept the records under `*_attempt1/`, and redid those steps on another node, where they passed. That classification was my decision under your standing delegation; the section "Attempt 1 on c301-003" gives the evidence and what the other reading would mean, so you can overrule it.

Timing taken: 20 records, backend ncu, `ncu --clock-control base`, cold caches primary, warm also recorded. A/A noise floor of v1 at this setting (`versions/v1/timing_noise/timing_noise.json`): 0 false M5 flags in 12 comparisons; the largest deviation of an overall ratio from 1 is 0.42%, of one ABBA half 0.64%. In this gate the two halves' speed-ups of every workload agree within 0.011 (5x32x339: 1.808 and 1.819), and within 0.004 on the other nine.

## Records

- Freeze: `freeze.json`, 2026-11-29T11:09:48Z. Candidate commit `423a76d147bb8768c6bb07d40686775925f01390` on branch `r03/c1-cudnn-flash-attention`, cut from v3, two commits (the rewriter; the probe on a scratch module). Patch `c1.patch`, 8 files, 1842 insertions, 0 deletions: the pass (`cudnn_flash_attention_rewriter.{h,cc}`, 881 lines of source), the support probe (`cudnn_flash_attention_support.{h,cc}`), its registration in `nvptx_compiler.cc`, build rules, and 19 unit tests (674 lines). Build-fix attempts 1 (a refused match renamed instructions; fixed by probing on a scratch module), design revisions 0.
- Gate snapshot `r03-c1-gate`, built from the frozen commit after the freeze (job 3622287, 110 s). Its plugin has the sha256 of the development snapshot `r03-c1-a2` (`c570a581...`).
- Evaluation set: `../../eval_sets/seed20264124.json`, seed 20264124, 6 fam11 shapes, sha256 `b3beac45...`, opened at 11:10:22Z, after the freeze.
- Gate evaluator: `gate_final.json` (18:30Z). `gate.json` is the evaluation of 15:47Z, made before the M1 records were pulled (M1 NEEDS_EVIDENCE there); the evaluator never overwrites a gate result. Inputs: `workloads.json`, `correctness.json`, `timing/`, collected from `runs/` by `gate_collect.py` at 15:47:09Z, and `build_and_tests/`.
- Gate jobs on `gpu-a100-dev` (the user's v2 session holds the three `gpu-a100-small` slots), three sides (v1, v_r = v3, candidate), autotune decisions reused from v3: 3622288 (fam11 training, check and timing, c301-001), 3622289 and 3622290 (attempt 1, c301-003; see below), 3622555 (fam11 evaluation, check and timing, c301-004), 3622556 (two model checks, c301-004). M1: 3622287 (build and unit test), 3622787 (`nvptx_compiler_test_a100`, c301-001).
- Design: `proposal_final.json`, `proposal_final.review.json`. Evidence added at S7: `fmha_hlo_gate.txt` (optimized HLO of all 11 fam11 gate compiles, both sides), `memory_fam11.json` (XLA's buffer assignment, both sides), `post_gate_diag/` (the c301-003 diagnosis), `hw_checks_eval/` and `memsets_eval.json` (nsys trace of the 6 evaluation programs, both sides, job 3622864), `integrity_final.md`.

## M1

Three gate steps after the freeze, all exit 0 (`build_and_tests/summary.json`):
- **Build** of the frozen commit, 110 s (job 3622287, Bazel disk cache).
- **`//xla/backends/gpu/transforms:cudnn_flash_attention_rewriter_test`**, the 19 new unit tests (7 positive, 12 negative or refusal), `--nocache_test_results`, PASSED (job 3622287). The test plan asks for the HLO verifier on the rewritten module after every positive case; the tests run it in 3 of the 7 (rank 4, rank 3 bf16, fam11 at S = 2048), and the pipeline the pass runs in has no verifier in an optimized build. M1 asks that the tests pass, which they do; the gap counts in the design score (P6).
- **`//xla/service/gpu:nvptx_compiler_test_a100`**, the existing target the test plan names, on an A100 (job 3622787, `apptainer --nv`), `--nocache_test_results`, PASSED in 56.9 s. Bazel keeps case-level output only on failure; by the source, the 9 `NVPTXCompilerScaledDotTest` cases skip themselves below Blackwell, and the 4 others run on the A100. The other existing target the plan names, `cudnn_custom_call_compiler_test`, does not exist at v3.

**Correction recorded:** at 11:14Z I wrote M1 PASS in the ledger after the first two steps, without the existing target the plan names. I corrected that at 15:49Z (ledger `correction`), and M1 stayed open until 3622787 ran. To run a GPU test, `tacc/candidate_s6.slurm` gained an optional `GPU_TESTS=1` (`integrity_final.md`).

## M2 and the identity check

| Group | Workloads | Oracle, v1, v_r and candidate | Program against v3 |
|---|---|---|---|
| fam11, evaluation shapes | 6 | pass on all sides | changed in all 6 |
| fam11, training shapes | 5 (4 normal, 1 scaled) | pass on all sides | changed in all 5 |
| fam01 | 11 | pass on all sides | identical in all 11 |
| fam17 | 11 | pass on all sides | identical in all 11 |
| fam20 | 11 | 10 pass on all sides; 1 fails on all three | identical in all 11 |
| Model suite | 12 | pass on all sides | identical in all 12 |

- **What the changed programs are** (`fmha_hlo_gate.txt`): in all 11, the entry computation is the three parameters, one `__cudnn$fmhaSoftmax` call (NO_MASK, `is_flash_attention`, dropout 0, `fmha_scale` 0.08837890625, the fp16 value of the workload's 1/√128 scale) and the tuple element read. No GEMM, softmax or copy fusion remains. v3's program is three kernels: Q·Kᵀ into an f16 B·H×S×S buffer, the softmax fusion, and P·V. The 4x6x1023x1024 shape (1023 queries, 1024 keys) takes the same form.
- **Numerics:** error against the float64 oracle, as a share of the contract's bound, 0.15 to 0.32 on the 6 evaluation shapes (v3: 0.50 to 0.85), 0.16 to 0.22 on the 4 normal training shapes (v3: 0.49 to 0.66), and 0.003 on the scaled kind (v3: 0.48). cuDNN keeps the scores in f32 and divides after P·V; v3 rounds the scores to fp16.
- **The rule fired only where designed.** The 45 programs outside fam11 are byte-identical to v3's (program sha256), in the S6 development check and again at the gate. The gate reused v3's autotune decisions (the patch changes no autotuning), so identity is exact and MEASUREMENT §9 rule 5 is not needed.
- **fam20/2x8x417x417x128/normal** fails the oracle with v1, v3 and the candidate: v3's registered known failure (from r01). Excluded from M2 by the gate's written rule, reported here. fam20 is attention's backward; the rewriter refuses it (the softmax output has a second user), and its 11 programs are identical to v3's.

## M3

11 changed workloads, all in fam11: the 6 evaluation shapes and the 5 training workloads. M3 needs 5 changed evaluation shapes; fam11 gives 6 of 6. One family only, so the family branch of M3 is not met and not needed.

## M4: evaluation shapes (cold, three sides in the same ABBA runs, job 3622555)

| Shape B x H x S_q x S_kv x D | v3 µs | Candidate µs | Speed-up (ABBA halves) | Warm | vs v1 |
|---|---|---|---|---|---|
| 1 x 8 x 1899 x 1899 x 128 | 467.1 | 278.5 | 1.677 (1.677, 1.679) | 1.713 | 1.677 |
| 3 x 32 x 1019 x 1019 x 128 | 1345.2 | 614.3 | 2.190 (2.191, 2.190) | 2.194 | 2.190 |
| 4 x 6 x 1023 x 1024 x 128 | 296.3 | 152.9 | 1.938 (1.936, 1.938) | 2.025 | 1.938 |
| 4 x 6 x 1024 x 1024 x 128 | 292.5 | 152.8 | 1.914 (1.913, 1.911) | 1.999 | 1.914 |
| 5 x 32 x 339 x 339 x 128 | 311.3 | 172.2 | 1.808 (1.808, 1.819) | 1.849 | 1.808 |
| 8 x 32 x 594 x 594 x 128 | 1489.8 | 610.4 | 2.441 (2.441, 2.440) | 2.447 | 2.441 |

- **Speed condition:** geometric mean 1.979; bootstrap over workloads (10,000 resamples, seed 20261123) 95% interval 1.801 to 2.194. Needed: at least 1.02 and an interval above 1.0. Pass.
- **Capability condition:** 0 of 2. Fail, as expected: v3 already passes every fam11 shape. M4 passes through the speed condition.
- **Against v1, G(v):** 1.98 on the evaluation shapes. v1 and v3 compile fam11 to the same program, so the ratios against v1 equal those against v3.
- **Where the gain comes from:** three kernels and a materialized S×S score buffer become one kernel that keeps the scores on chip (`fmha_hlo_gate.txt`; kernel counts in the timing records). Why the gain varies from 1.68 to 2.44 is not established. A hypothesis, not tested: at 1x8x1899 the kernel's 120 thread blocks (grid ⌈1899/128⌉ × 8 × 1, one block per SM at 12.5% occupancy) fill the 108 SMs once and leave a 12-block second wave, while 8x32x594 has 1280 blocks.
- **Not in these times:** the candidate's call also issues 5 memsets that the protocol's kernel time does not count, 6% to 17% of its kernel time on these shapes. Counting them, the geometric mean would be about 1.77 to 1.82 instead of 1.98 (one traced call per side, so indicative; see "Costs"). M4 is decided on the protocol's kernel time, as for every candidate.

Training shapes, timed again in the gate (job 3622288; seen during design, they do not count for M4):

| Shape | v3 µs | Candidate µs | Speed-up (ABBA halves) | Warm | Predicted at S4 (X1, scale folded) |
|---|---|---|---|---|---|
| 1 x 32 x 2463 x 2463 x 128 | 2410.5 | 1056.5 | 2.282 (2.281, 2.282) | 2.286 | 2.30 |
| 3 x 8 x 233 x 233 x 128 | 49.5 | 29.4 | 1.685 (1.688, 1.684) | 1.641 | 1.68 |
| 4 x 6 x 2048 x 2048 x 128 | 1124.9 | 554.1 | 2.030 (2.029, 2.031) | 2.050 | 2.03 |
| 4 x 32 x 2871 x 2871 x 128 | 14164.1 | 5598.3 | 2.530 (2.530, 2.530) | 2.531 | 2.54 |

Geometric mean 2.11, as predicted (2.11). The prediction (`../../strategies.md`, strategy A) was X1's measured time (hand-edited modules calling the same custom call, the scale kept as a separate kernel: 2.23, 1.36, 1.96, 2.48) minus that kernel's measured time; the compiler change, which folds the scale, lands within 0.02 of it on every shape.

## M5

No flag. Every changed workload is faster than v3 and v1, cold and warm; the "worst" ratio is 0.596 (1x8x1899). The 45 unchanged workloads keep their v3 ratios (MERGE_GATE §5).

## M6

Nothing to review: no model program changed, and the fam11 kernels have no counterpart in v3 to compare one by one (three kernels become one). `known_regressions.json` entries: none worsened (none is in fam11, and the programs they belong to are identical to v3's).

## Attempt 1 on c301-003, and the redo (my decision; you may overrule it)

**What happened.** Jobs 3622289 (fam11 evaluation, check and timing) and 3622290 (the 45 other workloads, check only) ran on gpu-a100-dev node c301-003.
- In 3622289 the candidate's compile hit the run limit (1800 s, rc 124) on 4x6x1024, 3x32x1019 and 5x32x339, while v1 (36.9 s) and v3 (28.8 s) compiled and passed. The job's time limit ended the fourth (1x8x1899) during the candidate's compile; 4x6x1023x1024 and 8x32x594 were not reached.
- In 3622290, 43 workloads passed on all sides. model/L3_19/h0 and L3_25/h1 compiled on the candidate in 4.0 s and 3.6 s, to programs identical to v3's, and their runs hit the run limit; v1 and v3 ran the same programs on the same node and passed.

**Diagnosis** (`post_gate_diag/`, not gate records; `tacc/compile_diag.py` reruns a compile with the harness's command, environment and cap and samples the process):
- On c301-004 (3622496) the same candidate compile of evaluation 4x6x1024 finished in 3.6 s.
- On c301-003 (3622537) every file of the gate snapshot read back and matched its SHA256SUMS in 10.45 s; the candidate compiles of 4x6x1024 and 5x32x339 both hung to the 360 s limit. In all four samples the main thread was in state D in `fcntl(F_SETLK)` on `~/.nv/ComputeCache/index`, the CUDA driver's JIT cache, which is on NFSv3 `/home1` mounted with `local_lock=none`. c301-001 and c301-004 take the same lock in seconds.
- Only the candidate's fam11 compiles reach that file: cuDNN builds its flash-attention engine at run time and loads it through the driver JIT. v1 and v3 do not touch it on these programs.
- The two model-run hangs were not sampled, so their mechanism is not shown. The JIT cache index was written during the L3_19 candidate run, which fits the same lock, but that is not proof.

**What I did** (ledger `harness_fix`, 2026-11-29T15:14:25Z): moved the invalidated records to `runs_attempt1/`, `artifacts/compile_attempt1/` and `artifacts/checks_attempt1/` (kept, not deleted), and redid exactly those steps with `--exclude=c301-003`: the 6 evaluation workloads (3622555) and the two model checks (3622556). Same frozen candidate, same opened evaluation set, sides, harness, inputs and thresholds. All passed. The M2 to M6 results above are from the redo.

**Why not REJECT.** M2 judges a workload against its oracle; here nothing produced a wrong result, and the same snapshot compiles and runs the same programs elsewhere, so the records measured the node's lock call, not the candidate. A repeated gate run with a new evaluation set (PROTOCOL §2) is for a rule change or a changed candidate; neither applies.

**The other reading.** The candidate makes fam11 compiles depend on cuDNN's runtime compilation and the driver's JIT cache, and nothing bounds that: a refused probe falls back, but a hang does not. If you count the attempt-1 hangs as the candidate's failure, M2 fails on 3 evaluation shapes and 2 models, and the outcome is REJECT. That reading would also apply to any program that JIT-loads code on that node. Your v2 session uses the same `~/.nv/ComputeCache` and could hang the same way on c301-003.

**Cost:** about 3.2 A100 node-hours: 3622289 (1.9 h), the two hung runs of 3622290 (1.0 h) and the diagnosis (0.2 h).

## Raw-log review

- **Kernel names:** one kernel per call, `cudnn_generated_fort_native_sdpa_sm80_flash_fprop_wmma_f16_knob_1_64x64x128_4x1x1`, block 256, grid (⌈S_q/128⌉, H, B), 211 registers per thread, 67.6 KB of dynamic shared memory, theoretical occupancy 12.5% (S6 T3, `s6_dev/hw_checks/ncu/`, on 2871, 2463 and 233; the gate plugin is the same binary). The gate's timing records count 1 kernel per call for the candidate on all 10 timed workloads and 3 for v3.
- **Raw calls:** the 10 timed calls of a half lie within 0.04% to 2.8% of each other on every record, side and half (largest at 233, a 29 µs call); the two halves' speed-ups agree within 0.011. No half holds a step between two clock levels.
- **Repeatability (T4):** three fresh runs on 4x32x2871 and 3x8x233 give bit-identical outputs (`s6_dev/hw_checks/repeat_runs.json`). compute-sanitizer memcheck 0 errors and racecheck 0 hazards at S = 233, candidate and v3.

## Costs that the gate does not judge

- **Memsets outside the kernel time** (`memsets_eval.json`, nsys CUDA trace, job 3622864, one call per process, clocks not locked). Before each call the candidate issues 5 memsets, v3 none: four small ones (about 20 KB, 0, 20 KB, 0) that take 12.6 µs together, and one that zeroes the whole output (`CuDnnThunk` zeroes every fMHA output, design §9).

  | Evaluation shape | Memsets µs | ÷ the cuDNN kernel in the same trace | Speed-up, gate (kernel time) | With memsets, trace only | With memsets, gate kernel time + traced memsets |
  |---|---|---|---|---|---|
  | 1 x 8 x 1899 | 20.9 | 7.5% | 1.677 | 1.589 | 1.560 |
  | 3 x 32 x 1019 | 39.7 | 6.4% | 2.190 | 2.074 | 2.057 |
  | 4 x 6 x 1023 x 1024 | 23.3 | 15.3% | 1.938 | 1.745 | 1.682 |
  | 4 x 6 x 1024 | 23.3 | 15.3% | 1.914 | 1.722 | 1.661 |
  | 5 x 32 x 339 | 29.5 | 16.9% | 1.808 | 1.599 | 1.543 |
  | 8 x 32 x 594 | 51.8 | 8.4% | 2.441 | 2.273 | 2.250 |
  | Geometric mean | | | 1.979 | 1.817 | 1.774 |

  On the training shapes (S6 T6): 5.2% at 2048 and 1.7% at 2871. The design's estimate from bytes (§9: about 1% on large shapes, up to 5% at 233) was 3 to 15 times low here, mostly because of the four small memsets' fixed 12.6 µs. Both "with memsets" columns are indicative: one traced call per side, not ABBA, and the fourth column mixes the base-clock gate times with free-clock memset times (the trace's kernel times are within 1.4% of the gate's for the candidate and 1.4% to 4.8% above them for v3, so the "trace only" column leans slightly in the candidate's favour).
- **First-call delay.** In the same trace, the candidate's first and only call of each process starts its kernel about 68 ms (67 to 72 ms) after its inputs are on the device, v3's 0.4 ms. The memsets fall inside that gap, so the host is doing something else before the launch. In the job's first process the gap is 12.8 s, against v3's 27 ms. What the host does is not established. A hypothesis, not tested: the first run of the call sets up cuDNN's execution plan and loads its runtime-compiled kernel through the driver JIT. Whether later calls of a process pay anything was not measured: the protocol times kernels only, and the trace has one call per process.
- **Compile time.** Median candidate ÷ v3 over the 11 changed workloads: 0.94 of the harness's wall time, 0.53 inside XLA (candidate 0.20 to 0.23 s, v3 0.34 to 0.54 s). The exception is the first cuDNN attention compile of a process: 13.0 s (2463, job 3622288) and 22.3 s (4x6x1024, job 3622555) inside XLA, while cuDNN builds its engine; v3's first compiles in those jobs took 5.8 and 10.4 s (autotuning). The cost falls on the first compile of every process that compiles attention.
- **A new runtime dependency.** Matched programs now need cuDNN's runtime compilation and the CUDA driver's JIT cache at compile time. On a node where that cache's lock hangs (c301-003), the compile hangs instead of falling back.
- **Device memory: a saving.** Total buffer bytes of the fam11 programs, candidate ÷ v3 (`memory_fam11.json`, XLA's own buffer assignment): 0.08 to 0.52. The largest saving is at 2871, 4.28 GiB to 359 MiB: v3 materializes the B·H×S×S scores, the candidate does not. The smallest is at 233 (10.4 to 5.5 MiB). The harness's device-peak figures are not used here: for identical v1 and v3 programs they differ by up to ten times between runs (2871: 5031 and 551 MiB), so they do not measure what a program needs.
- **Numerics: closer to the oracle,** 2 to 3 times smaller error on every shape (M2).
- **Determinism.** The call carries `force_deterministic: false`. Three runs gave bit-identical outputs (T4), and the rewriter refuses modules that set `xla_gpu_exclude_nondeterministic_ops`.
- **Code.** +1842/−0 in 8 files, 881 of them the pass. No new option, opcode or fusion kind; the target is XLA's existing custom call.

## Design re-score (`proposal_final.json`, `proposal_final.review.json`)

Final stage S = 3.00, REVISE_DESIGN: below the 3.3 bar, every P4 to P8 at 3, all hard gates PASS (G2, G3, G5 and G6, planned at S5, now ran). Per the gate's rules this goes to you and does not change the gate's decision. The scores are my own; no independent review has taken place before M7. Round 2's candidate reached 3.25 by raising P2 and P6 to 4; here neither rises, for the reasons below.

| Principle | S5 | Final | Why |
|---|---|---|---|
| P2 performance-transparent | 3 | 3 | Measured from outside: HLO, kernel, resources, buffer bytes, memsets, a predicted and confirmed attribution. Not 4: the cuDNN engine that runs (knob_1, 3% to 40% slower than PyTorch's knob_3) is chosen inside cuDNN and appears in no XLA dump (r02's conv algorithms were in the HLO); the memsets and the first-call delay are visible only to an external tracer; and the design's memset estimate was 3 to 15 times low |
| P6 test-gated | 3 | 3 | Every test of the plan ran, after the freeze where the plan says so. Not 4: the plan's "HLO verifier on the rewritten module after every positive case" holds in 3 of the 7 positive tests, and the pass's pipeline has no verifier in an optimized build |
| P4 statically type-checked | 3 | 3 | the 12 negative tests cover the planned refusal classes, not every refusal branch (sharding, control dependencies, a reduce with a non-identity init, a batch-dim count mismatch are untested) |
| P5 analysis-friendly | 3 | 3 | explicit operands, typed result, buffer assignment reads them; no analysis consumer tested beyond the end-to-end runs |
| P7 analysis-consistent | 3 | 3 | differential regression held (45 of 45 other programs identical); unread consumers covered only end to end |
| P8 hardware-grounded | 3 | 3 | only sm_80 ran; and a dependency the design did not name: matched compiles need cuDNN's runtime compilation and the driver's JIT cache, and where that cache's lock hangs (c301-003) the compile hangs; the probe falls back on a refusal, not on a hang |
| P1, P3 | 3 | 3 | unchanged |

## Expert comparison: training shapes only, reported, never gated

Time ÷ FlashAttention-2's forward (the expert, sm_80 build) and ÷ PyTorch SDPA's cuDNN backend (a vendor reference, not expert evidence), from the round's pairing session (`../../pairing/records/`). The first row is the pairing measurement. The candidate rows divide the gate's candidate time by the pairing session's times, which come from another session, so they are indicative; the pairing session's v3 times are within 1.2% of the gate's (gate 0.6% to 1.2% faster).

| | 2463 | 233 | 2048 | 2871 |
|---|---|---|---|---|
| XLA v3 ÷ FA2 | 2.55 | 1.05 | 2.29 | 2.87 |
| With c1, ÷ FA2 | 1.11 | 0.62 | 1.12 | 1.13 |
| With c1, ÷ PyTorch cuDNN SDPA | 1.03 | 1.39 | 1.02 | 1.08 |

The ÷ FA2 row equals strategy A's prediction at S4. What is left: 11 to 13% to FA2 at the three long shapes. Against PyTorch's cuDNN backend the candidate is 2% to 8% slower on the long shapes and 39% at 233 (29.4 µs against 21.1 µs): PyTorch's cuDNN 9.10 runs the `knob_3` engine, the pinned environment's cuDNN 9.28 picks `knob_1` for XLA, and XLA passes no tuning knob, so the engine is cuDNN's heuristic choice (`../../proposals/c1/design.md` §9). Why the candidate beats FA2 at 233 is not established. Strategy B of `../../strategies.md` (a fused-attention emitter in XLA) was not tried.

For the evaluation shapes: not established (the gate does not run the expert).

## Not established

- **Reach outside fam11.** The rule fired on no workload outside fam11. The models' attention is f32 (refused by design), and fam20 is backward. Whether real frameworks' graphs produce the matched form (f16/bf16, no mask, scale on the scores or on q) is not measured here; masks and causal attention are refused.
- **The cause of the two model-run hangs on c301-003** (not sampled), and whether another node can show the same fault.
- **What the host does in the first-call delay** (about 68 ms per process, 12.8 s in a job's first process), and whether later calls of a process pay a host cost the kernel-time protocol does not see.
- **The memsets with locked clocks and over repeated calls**: one traced call per side only.
- **Other targets.** Hopper and newer (compute capability ≥ 9.0) are refused by design, Volta too; only sm_80 was run.
- **Other cuDNN versions.** Only cuDNN 9.28.1 (the pinned environment's `nvidia-cudnn-cu12`) was run; the rewrite is off below cuDNN 9.0. Another version may pick another engine, faster or slower.
- **Head dims other than 128, and bf16 on the A100.** The rule accepts multiples of 8 up to 128 and bf16; every suite workload is f16 with D = 128, so those paths ran only in unit tests.
- **Rows with inf or NaN** (design §3): not tested on the device.
- **Whether a framework graph that matches today keeps matching.** A frontend change can move a model from the fast path back to v3's path without an error (design §9, upstream's objection to rewriters of this kind).
- **Timing at a free-running clock.** All times are at the A100's base clock, which the timing protocol locks.
- **Expert comparison on the evaluation shapes.**

## What M7 asks of the user

1. Whether the attempt-1 records on c301-003 are a node fault (my reading: redo stands) or the candidate's failure (REJECT).
2. Whether c1 enters the evolving branch as v4, at a design score of 3.00, with its memsets (the gain counted with them is about 1.77 to 1.82 instead of 1.98), its first-call delay and its dependence on cuDNN's runtime compilation.
3. If yes: integration, a rerun of the full suite on v4 and the registration of the version follow (S9, S10).
4. If not as it is: a changed candidate is a new candidate with a new evaluation set. What would raise the design score is listed in `proposal_final.json`: the verifier in the 4 positive tests that lack it, tests for the untested refusal branches, the cuDNN engine recorded where XLA's dumps show it, and a bound on the compile's wait on cuDNN's runtime compilation.
