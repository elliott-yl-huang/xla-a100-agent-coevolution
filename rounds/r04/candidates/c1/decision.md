# Decision, r04/c1 (run v2, gate run 1)

```
Candidate: r04/c1  (v_r = v3 = 4b036b3e (run v2: v1 = openxla/xla@97b8433b plus round 1's fused attention forward and
           round 2's fused attention backward); commit 1e68605, patch sha256 =
           eaf357bbcea03afa3315b7dbca42b3dba7b0edf8d6adac8e97a24b60391b2528: 6 files, +400 lines)
Mechanism: on CUDA compute capability >= 8.0, XLA's ConvertOperandFolding pass with a GPU CanFold
           (IntegerDotConvertFolding) folds the widening converts of s8 operands into s32 dots (two operands,
           s8 x s8 -> s32, no dot algorithm, static shapes, contracting size <= 2^17 - 1), so that they run as int8
           GEMMs (Triton or cuBLAS) instead of DotStrengthReduction's broadcast, multiply and reduce; gap id r04-g1
M1 build/tests:   PASS   (build_and_tests/summary.json: gate build from the frozen commit 1e68605, job 3625520,
                          snapshot r04-c1-gate, plugin identical to the development snapshot r04-c1 (sha256
                          a005b092...); --nocache_test_results: integer_dot_convert_folding_test [ PASSED ] 12 tests,
                          convert_operand_folding_test 11, dot_strength_reduction_test 52)
M2 correctness:   FAIL   (652 workloads: 60 training, 90 evaluation, 490 cumulative, 12 models; 2 new failures, both
                          candidate check runs that hit the 1800 s run limit on node c303-003 on programs identical to
                          v3's (section "The M2 failures"); excluded and reported: 2 known failures of v3 and 2 that
                          fail on v3 in this run as well)
M3 reach:         v2e_gemm_s8, v2e_gemm_s8f16, v2e_gemm_s8s32 (3 families), 18 eval shapes  -> PASS
M4 gain:          speed G = 14.596 (95% CI 7.345-27.634, n = 18; reduced-protocol 0, lower-bound 0) vs v_r -> PASS;
                  capability 0 of 2 eval workloads newly pass -> FAIL;  M4 -> PASS
M5 hard limit:    worst vs v_r 1.214 (v2e_gemm_s8s32/32x192x864x1x0x0/normal, eval), worst vs v1 1.214 (the same
                  workload; v1 and v3 compile it to one program), flags 2 -> reproduced 2  -> FAIL
M6 review:        0 kernels reviewed (no model program changed); known regressions worsened: 0
Compile time:     candidate / v_r, median over the 23 changed workloads: 1.32 (1.15-1.54) for the compile process
                  (3.0-8.6 s against 2.4-6.8 s); XLA's own compile 4.06 (1.77-9.35; 0.52-2.49 s against
                  0.11-0.87 s): each folded dot is a new instruction to the autotuner, tuned afresh over about 19
                  configurations   (reported, not gated)
Autotuning:       decision reuse (the patch changes autotuning: no)
Design re-score:  final stage S = 2.85 (P7 3 -> 2), G6 FAIL -> REJECT_DESIGN (proposal_final.json and its review)
Decision:         REJECT
Not established:  see the list at the end
```

This is not a merge. A REJECT leaves the version at v3; the branch `r04/c1-int8-dot-convert-folding` is kept as
evidence. Records: `gate.json` (first evaluation, M5 NEEDS_EVIDENCE with two flags pending) and
`gate_after_remeasure.json` (the decision above), with their `evaluate_gate*.out`; `runs/remeasure/`; `m5_explain/`;
`m2_diag/` (a diagnostic, not a gate step); `expert_report.json`; `gate_report_{vr,v1}_cand.jsonl`;
`proposal_final.json` and `proposal_final.review.json`.

Timing taken: 47 records (45 in the gate run, 2 in the re-measurement), backend ncu, `ncu --clock-control base`, cold
caches primary. Nodes: gpu-a100 c303-003 (shards 1 and 4, the re-measurement) and c306-002 (shards 2, 3 and 5),
gpu-a100-small v330-010 (shard 0). The A/A floor (`versions/v1/timing_noise/timing_noise.json`, 2026-11-25, another
gpu-a100-small node): 0 false M5 flags in 12 comparisons; the largest deviation of an overall ratio from 1 is 0.42%,
of one ABBA half 0.64%. The flagged slowdown, 20-22%, is more than 30 times the larger floor.

Three independent reasons make this a REJECT; each would be one alone.

## 1. The M5 failure: the smallest int8 GEMM of the evaluation set

- **The workload:** `v2e_gemm_s8s32/32x192x864x1x0x0/normal`, an evaluation shape of c1's own family (s8 x s8 -> s32,
  a 32 x 192 output, K = 864: 5.3 million multiply-adds).
- **Gate run:** v3 12.0 / 12.06 us, c1 14.56 / 14.62 us per half: 1.213 and 1.212. Warm: 1.156.
- **Re-measurement** (MERGE_GATE section 3 rule 3; node step 210, c303-003, 10:58-11:01Z): 1.2165 and 1.2032 (v3
  11.82 / 11.89 us, c1 14.38 / 14.30 us). The flag reproduces. Warm: 1.142 and 1.136 (not gated).
- **Kernels.** v3: 1 per call, an input-reduce fusion that multiplies the widened operands and reduces over K. c1: 2
  per call, the folded s8 dot as a Triton GEMM fusion split over K in two halves (`s32[2,192,32]`) and a loop fusion
  that adds the halves (`optimized_hlo.txt` of the gate compiles).
- **Why.** For a product this small, the GEMM path's two kernels cost more than v3's one reduction. The split over K is
  in place before the autotuner sees the dot: XLA's Triton backend refuses `split_k > 1` (`triton.cc`, `ApplyConfig`),
  and the autotune log of a fresh candidate compile (`m5_explain/`, node step 210, compile only) profiles the already
  split fusion. Which pass splits it was not established.
- **The other small shapes of the set gain:** s8s32 32x576x704 1.860, 32x672x800 1.845; s8f16 64x480x320 1.466,
  2208x32x640 6.237. The loss is confined to the smallest product.

## 2. A latent XLA bug the candidate exposes: Triton int8 GEMMs with block_k = 16 compute twice the result

- **What the autotune log shows** (`m5_explain/autotune_logs/cand__v2e_gemm_s8s32__32x192x864x1x0x0__normal.txt`).
  XLA's autotuner profiled 19 configurations of the folded dot: 16 Triton and 3 cuBLAS. It rejected all 8 Triton
  configurations with `block_k = 16` as `WRONG_RESULTS`: every output element (12288 of 12288) was exactly twice the
  value that the other 16 configurations (`block_k` 32, 64 and 128) and cuBLAS agree on. For example: actual 292,
  expected 146; actual 226, expected 113.
- **Why it matters.**
  - The A100's int8 MMA (`mma.sync.m16n8k32`) consumes K in steps of 32. XLA's Triton GEMM offers 16-wide K tiles for
    s8 operands with no guard.
  - Only the autotuner's numerics check keeps those configurations out. It runs only at `xla_gpu_autotune_level >= 4`
    (`xla/backends/gpu/transforms/config_assigner_pass.cc:433-434`; 4 is the default).
  - At levels 1 to 3 nothing stops a `block_k = 16` configuration from being chosen for a folded int8 dot, with wrong
    results.
  - c1 adds no guard of its own.
- **Whose bug.** v3's: it is in XLA's Triton GEMM, and a program that writes an s8 x s8 -> s32 dot directly reaches it
  today. In this suite v3 never does, because dot strength reduction rewrites the widened form first. c1 makes every
  widened int8 GEMM reach it.
- **Under the rules:** a latent bug that a patch exposes belongs in the same candidate (MERGE_GATE section 8). The design
  re-score sets G6 (hardware safety: valid instruction requirements) to FAIL and P7 (every consumer of the new form
  handles it) from 3 to 2: `REJECT_DESIGN`.
- **What the gate's programs did:** all 23 changed programs pass the exact integer oracle, so none of them carries such a
  configuration. The gate's compiles did not log the autotuner, so whether they met and rejected the same
  configurations is not known.

## 3. The M2 failures: two run-limit hits on programs identical to v3's

- **The workloads.**
  - `v2d_depthwise2d_f16/6x28x28x96x3x3x1x1/normal` (cumulative suite, round 3), 09:32:42Z to 10:02:43Z;
  - `model/L3_25/h1` (model suite), 10:06:54Z to 10:36:54Z.
  Both ran in shard 4 on node c303-003 (job 3618424). The candidate's check run reached the 1800 s run limit (rc 124;
  the check record says `needs_evidence`, and `tools/evaluate_gate.py` counts every failed candidate check as a
  failure).
- **The programs are v3's.** `identity.json` finds the optimized HLO, the PTX kernels and the executables identical to
  v3's and v1's. Neither program holds a dot that c1 folds.
- **Around them on c303-003:**
  - the next candidate check (`v2d_fprop2d_f16`) took 87.2 s;
  - the other 86 candidate checks of the shard from 09:21Z on took 2.4 to 15.0 s;
  - the v3 and v1 check records of both workloads, reused from earlier gate runs, passed in 6.4 to 13.2 s.
- **What the runs left.** Their logs hold only `tools/capped.sh`'s lines. The depthwise run's device memory peaked at
  435 MiB (v1's run: 435), so its process had allocated its buffers. The oracle step never ran.
- **Diagnostic, not a gate step** (node steps 210 to 212, `tacc/steps/r04_c1_m2_diag.{sh,py}`). The same check, through
  `run_workload.py`'s own check function, was run as new records under `m2_diag/` on each held node, v3 first, then
  c1, with a run limit of 600 s:
  - **c306-002:** both workloads pass on both sides. c1 took 8.7 and 4.8 s; v3 73.2 s (the node's first run) and 8.6 s.
  - **v330-010:** both pass on both sides. c1 took 11.4 and 8.8 s; v3 70.9 and 9.2 s.
  - **c303-003:** v3's check and then c1's check of the depthwise program both reached the 600 s limit (rc 124,
    435 MiB on the device, as in the gate's run). The model's two checks were still running when this record was
    written; their result goes to the ledger.
  - On every node that finished, errors were identical to v3's to the last digit: depthwise max abs error 0.0019494
    (0.499 of the bound); L3_25 relative Frobenius error 2.83e-7.
- **Reading: a fault of node c303-003, not of the candidate.**
  - On that node the program hangs with v3's plugin as well. Elsewhere it passes with c1's in seconds, with v3's exact
    errors.
  - The node's kernel log has no Xid or NVRM line since the job began (dmesg stamps placed with Slurm's boot time), so
    the cause on the node is not established.
  - Its job ends after step 210, and the node is excluded from new node jobs (ledger node_job_stop).
- **Under the gate's rules this is M2 FAIL.** Whether a candidate-side run-limit hit on a program identical to v_r's
  should be confirmed on another node before it counts is a rule question for the user. It does not change this
  decision: sections 1 and 2 each reject c1 alone.

## The evaluation shapes and the training shapes

Shapes are [M, N, K, layout bits (, requantization shift)]. Times are cold medians at the base clock over both ABBA
halves; kernels are per call; memory is XLA's buffer bytes, candidate / v3. v1 compiles every one of these to v3's
program, so each speed-up is also over v1.

| Tier | Family | Shape | v3 (us) | c1 (us) | Speed-up | Kernels | Memory |
|---|---|---|---|---|---|---|---|
| eval | s8 | 1056x12320x2784x1x0x1x14 | 23797.8 | 390.4 | 60.952 | 2 -> 2 | 1.00 |
| eval | s8 | 1120x2496x2816x1x0x1x14 | 4950.6 | 100.7 | 49.183 | 2 -> 1 | 0.54 |
| eval | s8 | 128x8416x736x1x0x1x13 | 695.6 | 25.7 | 27.088 | 2 -> 1 | 0.63 |
| eval | s8 | 288x4256x1728x1x0x1x13 | 1110.0 | 37.4 | 29.672 | 2 -> 1 | 0.65 |
| eval | s8 | 3008x8768x512x1x0x1x12 | 13983.9 | 169.2 | 82.640 | 2 -> 1 | 0.23 |
| eval | s8 | 352x6048x7904x1x0x1x14 | 19043.5 | 215.8 | 88.243 | 2 -> 2 | 1.07 |
| eval | s8f16 | 2208x32x640x1x0x1 | 64.4 | 10.3 | 6.237 | 2 -> 1 | 0.95 |
| eval | s8f16 | 3136x32x1952x1x0x1 | 129.4 | 23.7 | 5.448 | 1 -> 2 | 1.78 |
| eval | s8f16 | 32x11072x8512x1x0x1 | 3425.1 | 111.6 | 30.704 | 1 -> 2 | 1.10 |
| eval | s8f16 | 32x4448x14784x1x0x1 | 2012.7 | 79.6 | 25.300 | 1 -> 2 | 1.10 |
| eval | s8f16 | 64x480x320x1x0x1 | 21.1 | 14.4 | 1.466 | 2 -> 2 | 2.29 |
| eval | s8f16 | 896x1664x6336x1x0x1 | 8440.5 | 130.9 | 64.467 | 1 -> 1 | 1.00 |
| eval | s8s32 | **32x192x864x1x0x0** | 12.0 | 14.6 | **0.824** | 1 -> 2 | 1.23 |
| eval | s8s32 | 32x576x704x1x0x0 | 26.3 | 14.1 | 1.860 | 2 -> 2 | 1.35 |
| eval | s8s32 | 32x672x800x1x0x0 | 29.9 | 16.2 | 1.845 | 2 -> 2 | 1.09 |
| eval | s8s32 | 6240x32x2880x1x0x0 | 364.9 | 30.6 | 11.935 | 1 -> 2 | 1.31 |
| eval | s8s32 | 640x512x14176x1x0x0 | 4264.6 | 191.6 | 22.260 | 1 -> 4 | 2.52 |
| eval | s8s32 | 64x2848x4736x1x0x0 | 917.9 | 33.4 | 27.476 | 1 -> 2 | 1.49 |
| train | s8 | 32x8192x4096x1x0x1x14 | 770.0 | 42.6 | 18.092 | 2 -> 2 | 1.03 |
| train | s8 | 4096x4096x4096x1x0x1x14 | 50196.1 | 573.8 | 87.476 | 2 -> 1 | 0.43 |
| train | s8 | 512x512x8192x1x0x1x14 | 2143.9 | 47.7 | 44.919 | 2 -> 2 | 1.76 |
| train | s8f16 | 2048x4096x4096x1x0x1 | 25251.9 | 314.9 | 80.187 | 1 -> 1 | 1.00 |
| train | s8s32 | 4096x4096x4096x1x0x0 | 50260.6 | 652.7 | 77.002 | 1 -> 1 | 1.00 |

- **17 of the 18 evaluation shapes are faster,** 1.47 to 88.2 times; the training shapes 18.1 to 87.5 times.
- **Why:** v3 runs every widened int8 GEMM as a CUDA-core reduction (diagnosis section 1); c1 runs it on int8 tensor
  cores. The requantizing family (s8) also loses its separate convert kernel on most shapes. Where the GEMM is split
  over K, c1 adds a reduction kernel and partial buffers (memory up to 2.52 times v3's).
- No other workload changed: 629 of the 652 compile to v3's programs, the 12 models included.

## The speed-up on the batch's expert-kernel workloads (the user's measure for run v2)

- Batch 4 has 46 unit entries with 46 training workloads of kind normal (`expert_report.json`;
  `rounds/r04/strategy_numbers.json`). c1 changes 5 of them; v1 and v3 compile all 5 to one program.
- Speed-up over v3 (= over v1): all 46: 1.541 (95% CI 1.100-2.265); the 5 it changes: 53.5 (29.7-82.4), 18.1 to 87.5
  each.
- Against their own expert kernels (pairing session; indicative, a different session from the gate's): XLA time /
  expert time for the int8 families goes from 32.9 (s8, 3 units), 101.6 (s8f16) and 83.2 (s8s32) with v3 to 0.795,
  1.267 and 1.081 with c1. All 32 units with a time of their own: 1.475 -> 0.792; units where XLA beats its own expert:
  19 -> 22. Fastest expert, 41 workloads: 1.414 -> 0.870.

## M2 details

Excluded and reported (MERGE_GATE section 1):
- known failures of v3 (`versions/v3/known_failures.json`, from round 1): `v2_gather_gemm_f16/8192x4096x4096x2048/scaled`
  and `v2a_dec_f16/11x16x4x8x14892x32x0x0x22/normal`;
- failing on v3 in this run as well, with no program c1 changes: `v2b_bwd_f16/2x16x16x2048x192x0x0/normal` (gap r02-g4,
  the frontend's f16 rounding of 1/sqrt(192)), and `v2d_depthwise2d_f16/44x14x14x512x3x3x1x1/normal`, whose compile
  reaches the run limit (1800 s) on v1, v3 and c1 alike (round 3's finding; c1's compile ran in this gate,
  07:59-08:29Z, and timed out too).

## Harness and data-tier notes for this gate run

- **No harness mistake.** Every gate step ended with rc 0; nothing was redone or moved.
- **Data tier.** While diagnosing M2, the agent printed the timeline of shard 4: family names, candidate compile and
  check wall times and check exit codes for 89 workloads. These include r04 workloads outside c1's families (grouped
  GEMMs), possibly evaluation shapes, with no shapes, no kernel times and no outputs (ledger data_tier_note). No
  candidate is built from them, and any later candidate gets the next evaluation set.

## Not established

- **Where the two hung processes stopped, and why c303-003 stalls on them.** The processes had allocated their device
  memory and never reached the oracle step. The kernel log shows nothing. The node ran its other checks and the ncu
  timings normally.
- **Which pass splits the dot over K,** and whether c1's dot without the split would beat v3 on the failing shape.
- **Whether a gate compile met the block_k = 16 configurations:** the gate did not log the autotuner. Also not known:
  whether, at autotune levels 1 to 3, such a configuration would be the fastest and so chosen, and where in XLA's Triton
  GEMM the doubling arises.
- **Other GPUs.** The rule admits compute capability >= 8.0; it was measured on the A100 (8.0) only.
- **int8 dots with K > 2^17 - 1:** kept unfolded by design; the suite has none.
- **Models:** no model of the suite has an int8 dot (12 models, all unchanged).
- **The A/A floor of the gate nodes themselves:** it was measured on another gpu-a100-small node.

## Correction (2026-12-01)

The M2 details above call `v2d_depthwise2d_f16/44x14x14x512x3x3x1x1/normal` a workload whose compile reaches the run
limit on v1, v3 and c1 alike. Every one of those compiles ran on node c303-003, which hangs on certain GPU programs. On
a good node, v3 and v1 compile it in 54 and 18 s and pass the oracle (round r04's experiment x7,
`../c2/review/x7_depthwise/`); the stale records were moved aside (`../c2/moved_c303-003/moved.json`). The workload was
excluded from this gate run as failing at v_r, and the decision does not change: it rests on M5, the design re-score's
G6 FAIL and M2's two new failures (section 3). Ledger: harness_mistake of 2026-11-30T23:16:13Z.
