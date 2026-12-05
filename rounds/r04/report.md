# Round r04 report

**Outcome: one candidate, rejected; no new version.** Candidate c1 (strategy B of `strategies.md`, a grouped-dot rewriter) failed the merge gate on M4 (speed): **REJECT**. The owner of the XLA part confirmed the REJECT on 2026-12-03 at 18:35Z and closed the round ("reconnected, confirm REJECT and close r04"). The version stays **v4** (`f3d13caa018f`).

Strategy A (f32 HIGHEST matmuls on a multi-pass tensor-core algorithm) was not taken in this round, by the owner's choice. C and D were weighed and not built. T1 and T2 stay tuning opportunities. The round used 1 of its 3 candidates and is closed.

Written by the agent that ran the round. Every number comes from a record in this directory or in `versions/`; section 12 says where. The gate's full account is `candidates/c1/decision.md`, and the strategies are compared side by side in `strategies.md`.

## 1. The round

- **Corpus batch 5** of the A100 corpus (`inputs/batches.json`, entry r04, corpus batch b05; manifest `manifest.json`). It has two contract families:
  - **fam04, f32 GEMM at f32 accuracy** (`HIGHEST` precision). Experts: 7 CUTLASS sm_80 sides from 6 corpus units (K0434 to K0810): four CUTLASS 2 SIMT configurations, a CUTLASS 3 SIMT kernel, and example 27's 3xTF32 at alignments 4 and 1. Training shapes M x N x K: 43 x 2549 x 28; 949 x 25 x 227; 1775 x 4322 x 952 (normal and scaled); 3277 x 181 x 51.
  - **fam14, grouped fp16 GEMM**, written as one slice and matmul per group and a concatenate. Expert: CUTLASS's grouped GEMM, example 24, sm_80 build (`E1_cutlass24`). Training shapes N x K x group rows: 528 x 2000 x (1, 2, 8, 36); 752 x 400 x (2, 459) (normal and scaled); 1928 x 728 x (249, 60, 556, 52, 11, 3); 2120 x 1000 x (1, 5, 1, 25).
  - Round evaluation set: seed 20265124, 6 shapes per family, opened once, for c1 (`eval_sets/seed20265124.json`).
- **v_r = v4** = `f3d13caa018f` (r03's c1 on v3), on an NVIDIA A100-PCIE-40GB of Lonestar6.
- All times are GPU kernel times at the base clock (765 MHz), with cold caches, ABBA ordering, and ratios formed inside one run.

## 2. Pairing (S1b)

`pairing/pairing_table.json` (jobs 3624450 and 3625853).

**fam04 is a readable gap on its largest shape only.** At 1775 x 4322 x 952, XLA v4 runs one Triton GEMM on the FP32 FMA units in 1879.7 µs. CUTLASS's 3xTF32 kernel takes 839.3 µs, so XLA is 2.24 behind. The other shapes are at parity (3277 x 181 x 51: 1.13; 43 x 2549 x 28) or XLA is fastest (949 x 25 x 227). Geometric means: r_fast 1.115, r_expert 0.968.

**fam14 is a readable gap on all 4 timed shapes.** XLA ÷ CUTLASS grouped GEMM = 2.85 (G = 6), 2.82 (2120 x 1000), 2.34 (528 x 2000) and 1.43 (752 x 400); geometric mean 2.28. XLA runs 3 to 7 kernels per call; the expert runs 1. PyTorch's per-group loop and `grouped_mm` run per-group kernels on sm_80 too.

## 3. Gaps and tuning opportunities (S2 to S4)

The records are `diagnosis.md`, `gaps.json` and `tuning_opportunities.md`.

| Gap | Class | What | Route | Outcome |
|---|---|---|---|---|
| r04-g1 | backend-selection/configuration, readable | f32 dots at `HIGHEST` with no algorithm run on FP32 FMA. v4 already has TF32 x3 and BF16 x6/x9 dot algorithms on sm_80, but nothing selects them | strategy A (rung 2) | **not taken this round** (owner's choice) |
| r04-g2 | graph/fusion, readable | a grouped GEMM written as per-group dots and a concatenate runs as one GEMM launch per group, each filling part of the 108 SMs, then a copy into place | candidate c1 (strategy B, rung 3) | **rejected** |
| r04-g3 | graph/fusion, readable | a strength-reduced one-row dot fused into the concatenate becomes a serial per-thread loop (43 to 76 µs) | strategy C, subsumed by B on fam14 | not built |

**Experiments** (`inspect/experiments/`, jobs 3626753 and 3628949), speed-up over v4 on the training shapes:
- **F2, TF32 x3 for fam04:** 1.83, 1.09, 1.31 and 0.94 (1775 x 4322 x 952, 3277 x 181 x 51, 43 x 2549 x 28, 949 x 25 x 227). F5, a second compile of the unchanged v4 module, picked another Triton tile at 1479 µs instead of 1879 µs, so A's gain at the large shape is 1.44 to 1.83.
- **F3, BF16 x6:** slower than TF32 x3 on every shape (0.56 at 949 x 25 x 227).
- **F4, BF16 x9:** fails the accuracy contract (see the latent finding below).
- **G3, v4's own `ragged-dot` for fam14:** 0.86, 2.29, 4.56 and 1.30 (G = 6, 2120 x 1000, 528 x 2000, 752 x 400).

**Tuning opportunities** (`tuning_opportunities.md`):
- **T1,** `xla_gpu_experimental_enable_horizontal_fusion=true`, is a small positive on fam14 (1.08, 1.13; 2 shapes unchanged). It cannot give one grouped launch.
- **T2,** `xla_gpu_enable_triton_gemm=false`, is negative as a global option (0.70 at 949 x 25 x 227). Its 1.27 at the large fam04 shape was an autotuning sample, not cuBLAS.
- `xla_gpu_experimental_use_ragged_dot_fusion` has no effect on sm_80.

**Latent finding (not proposed).** On sm_80, a dot that asks for `ALG_DOT_BF16_BF16_F32_X9` is computed with single-pass TF32. The optimized HLO keeps the algorithm, but the PTX uses `cvt.rna.tf32.f32` and `mma.sync … tf32`, and the error is 2.9e-4 on every shape. A program asking for X9 on an A100 silently gets less precision than it asked for. No suite workload uses X9 (`diagnosis.md` §7).

## 4. Candidate c1

The owner chose strategy B on 2026-12-01 at 18:55Z ("I choose B only").

**Change from the strategy as presented.** Strategy B said the pass would emit XLA's `ragged-dot`. In S5 I found that v4's expansion of a ragged dot on sm_80 is not NaN-isolated between groups: each row adds `0 · B[g']` for every other group, so an inf in one group's weights makes other groups' rows NaN (`diagnosis.md` §8, read from source). The pass therefore emits a form in which every output element depends only on its own group. The S5 design experiment (job 3629905) measured three such forms; the pre-registered rule chose H2.

**Mechanism.** On compute capability 8.x, a concatenate along rows of per-group dots is matched when:
- the dots' lhs are consecutive row slices covering one f16 or bf16 operand in order;
- their rhs are the G group slices of one stacked operand, groups outermost.

The match becomes one batched dot `F = dot(broadcast(A)[G, S, K], B[G, K, N])`: every row against every group, which is G times the arithmetic. Slices of F's diagonal blocks and a concatenate follow. The rewrite fires only when XLA's GEMM cost model (`gpu_dot_fusion_cost_model.cc`, best over the default Triton configurations) predicts the batched dot faster than the per-group dots, both at the device's clock and at half of it. The two-clock rule was added in S5: H2 lost at G = 6 (0.72), where the model at full clock predicted a near-tie (1.02) and would have fired. Gap r04-g2.

**Diff.** Branch `r04/c1-grouped-dot-rewriter`, commit `fa3eb73b4073`: three commits on v4, 6 files, +1422/−0.
- The pass (`grouped_dot_rewriter.{h,cc}`, 641 lines), registered in `gpu_compiler.cc` before the simplification pipeline, plus build rules.
- 32 unit tests (711 lines): positive, negative, the two-clock decision, and HloEvaluator equivalence including non-finite inputs.

It sits at rung L3 (a pass with a target-gated cost decision). It adds no option, opcode, fusion kind or kernel, and **does not change autotuning**: the gate reused v4's autotune decisions, and only the 2 new fusions per changed program were tuned. Patch sha256 `be452c732db8…33fe2ed943`.

**Limits used:** 1 build-fix attempt of 3 (a test module named an instruction `s8`, test-only fix); 1 design revision of 1; 1 candidate of 3.
- **The design revision** (`proposals/c1_rev1.json`): the first build (job 3631525) never matched the two shapes with one-row groups. A per-pass dump (job 3631553) showed that the pre-SPMD algebraic simplifier rewrites a one-row dot before the pass's position, which the design had said no earlier pass does. The matcher now also accepts that form.

**Development checks** (S6, training shapes only, records `candidates/c1/s6_dev/`):
- correctness and identity: 5 fam14 workloads pass the oracle, and the 61 other programs are identical to v4's (job 3631581);
- timing: 2.33, 3.78 and 1.17 on the 3 rewritten shapes, G = 6 unchanged, within 1% of H2 (job 3632440);
- hardware checks: one Triton GEMM with `mma.sync` and one concatenate per call, bit-identical repeat runs, compute-sanitizer memcheck and racecheck clean (job 3632442);
- `gpu_compiler_test_a100` passed on an A100 (job 3632520).

**Design review.** The S5 self-score was 3.0, READY_FOR_IMPLEMENTATION, for the original design and again for revision 1. At the final stage it was S = **2.75, REJECT_DESIGN**:
- **P2 (performance transparency) fell from 3 to 2.** The batched-GEMM estimate was 50% to 97% low on the evaluation shapes with ≥ 859 rows, and the choice of kernel is made after the pass, out of its sight.
- **P7 (analysis consistency), a critical principle, fell from 3 to 2.** The consumers audit had generalised "the batched dot becomes a Triton GEMM with the broadcast fused" from 5 training shapes, and 520 x 5320 broke it.
- All hard gates G0 to G8 pass. The scores are my own; no independent review took place.

## 5. The gate (S7, S8)

`candidates/c1/decision.md` and `gate.json`. The candidate was frozen at 2026-12-02 16:19:23Z, and the evaluation set opened at 16:20:48Z. Three sides ran (v1, v4, c1) with v4's autotune decisions reused. Before any gate result, a written prediction said which fam14 evaluation shapes would fire; all 6 came out as predicted.

| Condition | Result |
|---|---|
| M1 build and tests | NEEDS_EVIDENCE: the frozen commit's build and 4 test targets passed after the freeze (job 3633681). The GPU test `gpu_compiler_test_a100` (job 3633683) was cancelled unstarted after M4 had decided; it passed in S6 on the same commit |
| M2 correctness | pass: 78 workloads, 0 new failures. fam20/2x8x417x417x128 fails on all three sides (v4's known failure) |
| M3 reach | pass: exactly 5 of 6 fam14 evaluation shapes changed (9 changed workloads). The 69 others, all fam04 included, are byte-identical to v4's |
| M4 gain | **FAIL**: G = 1.218 over the 5 changed evaluation shapes, bootstrap 95% interval **0.820** to 1.655; the interval must lie above 1.0. Capability 0 of 2 (v4 already passes fam14) |
| M5 hard limit | NEEDS_EVIDENCE: fam14/520x5320 is 1.641 slower than v4 and v1 in both ABBA halves and warm. Its re-measurement (job 3636047) was cancelled unstarted at the close |
| M6 kernel review | pass: no model program changed; no known regression worsened |
| Decision | **REJECT** (M4 fails with n = 5 measured, MERGE_GATE §1 and §7) |
| M7 | REJECT confirmed by the owner on 2026-12-03T18:35Z |

**Evaluation shapes**, cold (v4 and v1 compile fam14 to the same program, so the ratios against v1 are the same):

| Shape (N x K x group rows) | G | Rows S | v4 µs | c1 µs | Speed-up (halves) | Model predicted |
|---|---|---|---|---|---|---|
| 1208 x 280 x 18,313,5,666,8 | 5 | 1010 | 73.17 | 73.14 | 1.000 (1.002, 0.998) | 2.10 |
| 264 x 224 x 3,69,538 | 3 | 610 | 31.33 | 19.20 | 1.632 (1.634, 1.623) | 2.71 |
| 264 x 232 x 556,7,2,496,17,6,156 | 7 | 1240 | 70.42 | 40.70 | 1.730 (1.725, 1.735) | 4.42 |
| 520 x 5320 x 1,179,89,154,51,381,4 | 7 | 859 | 317.22 | 520.64 | **0.609** (0.611, 0.608) | 1.05 |
| 7192 x 360 x 1,3 | 2 | 4 | 37.04 | 23.79 | 1.557 (1.558, 1.554) | 1.64 |
| 3944 x 1264 x 5,1,469 | 3 | 475 | 203.82 | 203.82 | refused (one program) | refused |

Without 520 x 5320 the other four give 1.45, but M4 judges every changed evaluation shape.

**Training shapes, timed again in the gate** (seen during design, so they do not count for M4): 2120 x 1000 **2.338**, 528 x 2000 **3.748**, 752 x 400 **1.191**, G = 6 refused (1.000). They reproduce S6 and H2 within 1%. Against the expert (indicative, across sessions): 1.25, 0.63 and 1.26 after c1, against v4's 2.82, 2.34 and 1.43. At 528 x 2000 the candidate beats CUTLASS (36.8 against 58.3 µs).

**Costs that the gate does not judge** (`decision.md`):
- **Compile time:** candidate ÷ v4, median over the 9 changed workloads, 1.31 in wall time and 4.2 inside XLA. The candidate tunes its 2 new fusions while v4 is fully seeded.
- **Memory:** F, a temporary of G·S·N elements; and, where the autotuner picks cuBLAS, a materialized broadcast of A (64 MB at 520 x 5320).

## 6. Why c1 failed

From the gate's own kernel timings (ncu) and optimized HLO:

- **G times the arithmetic.** At 520 x 5320 (G = 7, K = 5320) the batched dot computes 33.3 GFLOP, against 4.75 for the per-group dots.
- **The autotuner made it worse.** It sent that batched dot to `__cublas$lt$matmul`. cuBLAS cannot fuse a broadcast prologue, so XLA first writes the 7-fold copy of A (`f16[7,864,5320]`, 91.9 µs) and then runs a 407.5 µs cuBLAS kernel: 520.6 µs against v4's 317.2.
- **The pass's cost model priced a different program:** a Triton GEMM with the broadcast fused in. It predicted 254.0 µs for the batched dot, which took 499.4 with the copy (+97%).
- **The model is also low where the designed program did appear.** On the other changed shapes the program is the designed 2 kernels, a Triton GEMM with the broadcast fused and a concatenate. Still, the GEMM ran 74% over its estimate at 1208 x 280 (64.2 against 37.0 µs) and 50% over at 264 x 232. The concatenate (6 to 9 µs) is not priced. At 1208 x 280, 5 times the arithmetic costs as much as v4's whole program.
- **The guard did not cover this.** The half-clock check protects against a slower matrix unit, not against an underestimated GEMM or a different kernel choice. The written prediction before the gate gave 520 x 5320 a modelled margin of only 4.4% and said a slowdown there was possible. The candidate was already frozen.
- **The decision was calibrated on too few shapes.** It was checked on the 4 timed training shapes. The three it fires on have at most 461 rows; the estimate fails at 859 rows and more, on evaluation shapes it had not seen.

**What could follow, as weighed at S8** (not built):
- **A stricter cost rule.** Refusing when the extra arithmetic is large (about 1.5 GFLOP on this round's data) separates the wins from the losses, but leaves only 3 of 6 evaluation shapes changed, below M3's 5. I estimated about a 1-in-6 chance of passing a new evaluation set.
- **Strategy D,** a grouped-GEMM emitter (CUTLASS's mechanism, no extra arithmetic), is the faithful fix and would also win at G = 6. It is a new emitter (rung 5), days of work.

## 7. No new version

S9 did not run. The version stays v4: no commit on `evolve/main`, no rebuild, no rerun, no registration, and `known_regressions.json` is unchanged. Branch `r04/c1-grouped-dot-rewriter`, snapshots `r04-c1`, `r04-c1-r1` and `r04-c1-gate`, and every record stay as evidence (retained until FINAL, `references/USAGE_ACCOUNTING.md`).

**Cumulative suite:** `suite/cumulative.json` grew from 44 to 66 workloads (`tools/suite.py add-round r04`): r04's 10 training workloads and its 12 evaluation workloads (6 fam04, 6 fam14). The gate already ran all 66 on v4 against the oracle, and all pass except v4's known failure, which is in fam20.

## 8. Worst per-workload ratio

- **Against v_r (v4): c1 ÷ v4 = 1.641** (fam14/520x5320, cold; 0.609 as a speed-up). Warm, 1208 x 280 is 1.043 slower, below the 1.05 limit.
- **Against v1: 1.641,** the same workload (v1 and v4 compile fam14 to one program).
- Since nothing merged, the suite's ratios against v1 are v4's, from r03's S9 (`rounds/r03/report.md` §7–8).

## 9. Effort

Round r04 ran from 2026-11-30 14:55Z (checkpoint "S10 r03") to 2026-12-03 10:49Z (checkpoint "S8 r04 c1 REJECT", the redo record; `versions/usage/usage_ledger.jsonl`). Part of r04's intake ran before that, during r03's S9, and is counted in r03.

- **Agent:** evolution 154.2 M tokens (3.33 M uncached input or cache writes, 0.66 M output, 604 calls); active time 67.9 h.
  - The active time is an upper bound: `tools/usage.py` cannot separate Slurm queue waits from work (`references/USAGE_ACCOUNTING.md` §5), and this round waited long in the queues (below).
  - The close (S10) and the start of r05 are in the next checkpoint ("S10 r04").
- **Cluster (allocation ASC26098), r04's own jobs:**
  - gpu-a100-dev: 8 jobs, 3.94 A100 node-hours. Pairing 0.90, triage experiments 1.35, the S5 design experiment 0.80, S6 checks and tests 0.89;
  - gpu-a100-small: 3 jobs, 1.99 node-hours. The S6 hardware checks 0.14 and the gate 1.85;
  - development: 5 jobs, 0.41 node-hours (candidate builds and tests, a per-pass dump, the gate build);
  - vm-small: 3 jobs, 0.03 node-hours (the CUTLASS expert wrappers; one refused by the memory precheck);
  - 4 jobs cancelled while pending, costing nothing (3631526, 3632540, 3633683, 3636047).
- **Queue wait.**
  - gpu-a100-dev (one submitted job per user, low fair share): pairing 12.7 h and 5.3 h, triage experiments 13.8 h, the S5 design experiment 9.9 h, the development check 8.2 h. The gate's first M1 job was cancelled after 6.7 h pending, and its GPU test after 11.6 h.
  - gpu-a100-small (the third slot next to the owner's v2 session): the gate's jobs 12.3 h and 10.5 h. The M5 re-measurement waited 7.9 h before it was cancelled.

## 10. What is not established

- **Whether M5 reproduces.** The re-measurement of 520 x 5320 was cancelled at the close; the slowdown rests on the gate's two ABBA halves and its warm run.
- **Why the autotuner chose cuBLASLt at 520 x 5320,** and whether it would again in another compile. The cache records the choice, not the Triton candidates' times, and one compile is one sample (MEASUREMENT §9).
  - A hypothesis, not tested: the Triton fusion's measured time includes loading the broadcast A, while the cuBLAS option's time does not include the separate broadcast fusion. That would bias the comparison toward cuBLAS.
- **Whether any cost rule passes the gate.** The stricter rule of §6 was weighed on this round's data only, not built or run.
- **fam04's gap is open.** Strategy A was measured as an experiment (F2) only. The question of whether `HIGHEST` may mean TF32 x3 on GPU was not decided.
- **Strategy D** was not built. Its ceiling is CUTLASS's times (1.43 to 2.85 over v4 on the training shapes).
- **Other fam14 forms:** bf16, B in [G, N, K] layout and permuted groups ran only in unit tests.
- **Expert comparison on the evaluation shapes:** the gate does not run the expert.
- **The `ragged-dot` NaN finding** was read from source, not run.
- **The BF16 x9 finding** is from one compile per shape.

## 11. Integrity notes

**Corrections** (ledger `correction`), none changing a verdict:
- record 6: placeholder times in a harness-change record;
- record 8: an expert configuration that does not refuse an odd N, found by reading its SASS before any pairing record existed. The wrapper was rebuilt to refuse it, and the first library was kept aside;
- record 30: T2's 1.27 was an autotuning sample, not cuBLAS;
- record 39: the line range of `RaggedToDense`;
- record 55: the two-clock sensitivity recomputed without the copies on both sides.

**Harness notes, mistakes and changes:**
- **Usage checkpoint at S8** (`harness_mistake`, record 101). The first record read only the subagent transcripts, because `tools/usage.py` reads directories, not files. It stays in the usage ledger, and the redo at 10:49:20Z is the one to use.
- **`tensor_pipe_pct`** (record 81): `tacc/ncu_profile.py` reads the FP64 tensor pipe on the A100. Noted, not changed; no decision uses it.
- **`tacc/candidate_s6.slurm`** (record 68) checks out v1 in the XLA clone when it ends. Two pushed revision files landed on v1 as untracked files; they were moved aside, not deleted, and pushed again.
- **A watcher's false "DONE"** (record 40): the ssh connection dropped between its checks. The job itself ran normally.
- **Expert wrappers for fam04 and fam14** were built out of tree and recorded (`harness_change`, record 5).

**Data tiers:**
- The evaluation set was opened after the freeze, and the candidate's plugin is identical to the development snapshot's (`candidates/c1/integrity_final.md`).
- The held-out split was not opened, read or searched for.
- One directory listing on the cluster showed family directory names outside the round. None was opened, and nothing was inferred from it (record 37).

**One gate evaluation exists** (`gate.json`). No `gate_final.json` was written, because the M5 re-measurement never ran.

## 12. Records

| What | Where |
|---|---|
| Inputs and pairing | `manifest.json`, `pairing/`, `eval_sets/seed20265124.json` |
| Triage | `inspect/` (`fam04/`, `fam14/`, `experiments/`), `diagnosis.md` (with addenda §7 and §8), `gaps.json`, `tuning_opportunities.md`, `strategies.md` |
| Proposal and review | `proposals/c1.json`, `proposals/c1_rev1.json` and their `.review.json`, `proposals/c1/` (design, test plan, consumers audit, integrity), `candidates/c1/proposal_final.json`, `proposal_final.review.json`, `integrity_final.md` |
| Candidate c1 | `candidates/c1/`: `c1.patch`, `c1_build1.patch`, `c1_rev1.patch`, `s6_dev/`, `freeze.json`, `build_and_tests/`, `gate_prediction/`, `correctness.json`, `workloads.json`, `timing/`, `runs/`, `job_logs/`, `gate.json`, `decision.md` (with its M7 addendum) |
| Version | unchanged: v4 (`versions/v4/`); `known_regressions.json` unchanged |
| Cumulative suite | `suite/cumulative.json`: 66 workloads after this round (11 each of fam01, fam04, fam11, fam14, fam17, fam20) |
| Ledger | `ledger.jsonl`: every stage, job, correction and decision |
