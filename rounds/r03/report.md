# Round r03 report

**Outcome: one candidate, accepted.** Candidate c1 (strategy A of `strategies.md`) passed the merge gate (`ELIGIBLE_FOR_HUMAN_REVIEW`). The owner of the XLA part approved it on 2026-11-29 at 20:00Z (M7: "Node fault, approve c1 as v4, draft the TACC ticket"). It is version **v4**: commit `f3d13caa018f` on `evolve/main`, tag `v4`.

Strategy B (a fused-attention emitter in XLA) was weighed and not built. C (an existing option) stays a tuning opportunity. D (deferring the softmax's division) is a negative result. The round is closed.

Written by the agent that ran the round. Every number comes from a record in this directory or in `versions/`; section 12 says where. The gate's full account is `candidates/c1/decision.md`, and the strategies are compared side by side in `strategies.md`.

## 1. The round

- **Corpus batch 4** of the A100 corpus (`inputs/batches.json`, entry r03, corpus batch b04; manifest `manifest.json`). It has one contract family:
  - **fam11, attention prefill forward, fp16.**
  - Expert: FlashAttention-2's forward, sm_80 build (corpus units K0301 to K0333, FlashAttention@cc7b69d4).
  - Training shapes B x H x S x S x D: 1 x 32 x 2463 x 2463 x 128; 3 x 8 x 233 x 233 x 128; 4 x 6 x 2048 x 2048 x 128 (normal and scaled); 4 x 32 x 2871 x 2871 x 128.
  - Round evaluation set: seed 20264124, 6 shapes, opened once, for c1 (`eval_sets/seed20264124.json`).
- **v_r = v3** = `aea7e3a5cf6b` (r02's c1 on v2), on an NVIDIA A100-PCIE-40GB of Lonestar6.
- All times are GPU kernel times at the base clock (765 MHz), with cold caches, ABBA ordering, and ratios formed inside one run.

## 2. Pairing (S1b)

`pairing/pairing_table.json` (job 3621436, step 1).

**fam11 is a readable gap** on the three large shapes: XLA v3 ÷ FA2 = 2.55 (S = 2463), 2.29 (2048) and 2.87 (2871).

At S = 233, XLA is level with FA2 (1.05), and only PyTorch's cuDNN kernel is fast (r_fast 2.36). That shape is labelled "gap, unreadable".

Geometric means: r_fast 2.51, r_expert 2.05. XLA runs 3 kernels per call; the expert runs 1.

## 3. Gaps and tuning opportunities (S2 to S4)

The records are `diagnosis.md`, `gaps.json` and `tuning_opportunities.md`.

| Gap | Class | What | Route | Outcome |
|---|---|---|---|---|
| r03-g1 | graph/fusion, readable | XLA runs attention as three kernels (GEMM s, softmax, GEMM o). The S x S scores and probabilities go through device memory: 0.81 GB at S = 2048, 8.44 GB at 2871. FA2 keeps them in registers through an online softmax. XLA ships a fused backend, cuDNN's `__cudnn$fmhaSoftmax`, but no pass leads to it from the op-by-op form. This is the same gap as r01-g3 (fam20), now seen in 2 families | candidate c1 (strategy A) | **accepted as v4** |
| r03-g2 | codegen/emitter, readable | rows of S x 2 bytes that are not a multiple of 16 fall back to 2-byte loads and stores | none proposed; c1 removes it for attention | open in general |
| r03-g3 | backend-selection/configuration | the softmax kernel's tile | tuning opportunity T1 | recorded, not patched |
| r03-u1 | unexplained, unreadable | at S = 233 only cuDNN is fast | no mechanism claim | open |

**Experiments** (`inspect/experiments/`, job 3621871) on edited modules:
- X1 called the same cuDNN custom call: 2.23, 1.36, 1.96 and 2.48 x, geometric mean 1.96.
- Folding X1's measured scale kernel away predicted 2.11.
- X2, deferring the softmax's division, was negative at 0.83 x.

**Tuning opportunity T1**, `xla_gpu_fusion_autotune_top_k_configs=8`, gave 1.10 x (geometric mean). It helps only the softmax kernel, which c1 removes. The user decided in r01 not to promote it. No existing option sends attention to a fused kernel: `xla_gpu_enable_cudnn_fmha` is reserved (removed) in the pinned `xla/xla.proto`.

## 4. Candidate c1

The user chose strategy A on 2026-11-29 at 09:25Z ("Go with A").

**Mechanism.** On compute capability 8.x, op-by-op softmax attention is rewritten into XLA's existing cuDNN flash-attention custom call `__cudnn$fmhaSoftmax`, with the scale folded into `fmha_scale`. The rule matches:
- f16 or bf16 operands;
- Q·Kᵀ, an optional scale, a max-subtract softmax, then P·V;
- head dimension ≤ 128 and a multiple of 8;
- no mask;
- no other user of the scores.

A cuDNN support probe on a scratch module keeps the previous path when cuDNN refuses. Gap r03-g1.

**Diff.** Branch `r03/c1-cudnn-flash-attention`, commit `423a76d147bb`: two commits on v3, 8 files, +1842/−0.
- The pass (`cudnn_flash_attention_rewriter.{h,cc}`, 881 lines of source).
- The support probe (`cudnn_flash_attention_support.{h,cc}`).
- Its registration in `nvptx_compiler.cc` and the build rules.
- 19 unit tests: 7 positive, 12 negative or refusal.

It sits at rung L3 (a pass). It adds no new option, opcode, fusion kind or kernel. **The patch does not change autotuning**, so the gate reused v3's autotune decisions and the identity of the other programs is exact. Patch sha256 `7e320499…c95c83cb`. 1 build-fix attempt (a refused match renamed instructions; fixed by probing on a scratch module), 0 design revisions; 1 of the round's 3 candidates.

**Design review.** The S5 self-score was 3.0, READY_FOR_IMPLEMENTATION. At the final stage S = 3.00, REVISE_DESIGN: below the 3.3 bar, every P1 to P8 at 3, and all hard gates G0 to G8 pass. Per the gate's rules a score below the bar goes to the user and does not change the verdict.

Two principles stayed at 3:
- **P2:** the cuDNN engine that runs is chosen inside cuDNN and appears in no XLA dump.
- **P6:** the HLO verifier runs in 3 of the 7 positive tests.

## 5. The gate (S7, S8)

`candidates/c1/decision.md` and `gate_final.json`. The evaluation set was opened after the freeze. Three sides ran (v1, v3, c1), with v3's autotune decisions reused.

| Condition | Result |
|---|---|
| M1 build and tests | pass: the build of the frozen commit, the 19 new unit tests, and the existing `nvptx_compiler_test_a100` on an A100, all after the freeze and not cached |
| M2 correctness | pass: 56 workloads, 0 new failures. fam20/2x8x417x417x128 fails on all three sides (the known failure since v2) |
| M3 reach | pass: 6 of 6 evaluation shapes changed (11 changed workloads, all fam11); the 45 others are byte-identical to v3's |
| M4 gain | pass by speed: G = **1.979** on the 6 evaluation shapes (1.677 to 2.441), bootstrap 95% interval 1.801 to 2.194. The capability condition gave 0 of 2, as expected, because v3 already passes fam11 |
| M5 hard limit | pass: worst candidate ÷ v3 0.596 (every changed workload is faster) |
| M6 kernel review | pass: nothing to review (no model program changed; no known regression worsened) |
| M7 | approved by the user on 2026-11-29T20:00Z |

**Training shapes, re-timed in the gate:** 2.282, 1.685, 2.030 and 2.530, geometric mean 2.11. That equals strategy A's prediction (2.11) to within 0.02 on every shape.

**Costs the gate does not judge** (decision.md, "Costs that the gate does not judge"):
- **Memsets.** Five memsets per call fall outside the protocol's kernel time, adding 6% to 17% of the kernel time. Counting them, the gain would be about 1.77 to 1.82 instead of 1.98; this is indicative, from one traced call per side.
- **First-call delay.** The first call of a process waits about 68 ms on the host (12.8 s in a job's first process).
- **First compile.** The first cuDNN attention compile of a process takes 13 to 22 s.
- **A new dependency.** Matched programs now need cuDNN's runtime compilation and the CUDA driver's JIT cache at compile time.
- **Gains, not costs:** 2 to 3 times smaller error against the oracle, and 0.08 to 0.52 of v3's buffer bytes.

**Attempt 1 on c301-003.** Two gate jobs landed on node c301-003, where the candidate's compiles and two of its runs hung to the run limit.
- **Cause:** a POSIX lock on the driver's JIT cache (`~/.nv/ComputeCache/index`, on NFS) never returned on that node. Other nodes take the same lock in seconds.
- **What the agent did:** classified it as a node fault, kept the records under `*_attempt1/`, and redid the steps elsewhere. They passed.
- **The user's ruling:** a node fault ("Node fault"). A TACC ticket was drafted for the user; sending it is the user's choice.

## 6. Why c1 is faster

- **The tensor-core work is the same as v3's;** what disappears is the S x S traffic. v3's three kernels write and read the scores and probabilities through device memory, four passes of B·H·S²·2 bytes. At S = 2048, GEMM s takes 155 µs longer than GEMM o for the same flops, and the softmax kernel moves 403 MB in 549 µs: together 62% of v3's call (`strategies.md`).
- **One kernel replaces three.** The kernel is `cudnn_generated_fort_native_sdpa_sm80_flash_fprop_wmma_f16_knob_1_64x64x128_4x1x1`: block 256, grid (⌈S_q/128⌉, H, B), 211 registers per thread, 67.6 KB of shared memory. It does what FA2 does: Q·Kᵀ and P·V on tensor cores, and an online softmax in registers.
- **The odd lengths gain more** (2.2 to 2.5 x): c1 also removes r03-g2's 2-byte accesses, because cuDNN's accesses run along D = 128.
- **The smallest gain is at S = 233 and at 1x8x1899** (1.68 to 1.69 x).
  - At S = 233 the problem fits in L2, so the gain is from one kernel instead of three.
  - Why 1899 gains less than the other large shapes is not established. A hypothesis, not tested: 120 thread blocks at one block per SM leave a 12-block second wave on 108 SMs.

## 7. Version v4 (S9)

S9 integrated c1 unchanged. v4 is commit `f3d13caa018f` on `evolve/main`: the tree of `423a76d147bb` with parent v3, tag `v4`. `git diff 423a76d v4` is empty.
- **Build:** job 3623520 (development, 114 s). The binaries are bit-identical to c1's gate build (plugin `c570a581…`).
- **Registration:** 2026-11-30T14:51:01Z (`versions/v4/manifest.json`, `SHA256SUMS`).

All 56 workloads of the cumulative suite and the model suite were rerun with v1 and v4 side by side (`versions/v4/cumulative`) on gpu-a100-dev:
- job 3623521: fam11, check and timing, 36.5 min;
- job 3623522: the 45 others, check only, 14 min.

**Correctness:** 55 pass on both sides. `fam20/2x8x417x417x128` fails at v1 and v4 alike (max_ratio_to_bound 1.3198 on both). It is v4's one known failure (`versions/v4/known_failures.json`).

**Identity (MERGE_GATE §5):** v4's program equals v3's on all 45 non-fam11 workloads, and the r03 gate candidate's on all 56 (identical `program_sha256`).
- The 11 GEMM workloads and the 12 models are also v1's programs.
- fam17 keeps v3's ratios against v1 (geometric mean 1.87, `rounds/r02/report.md` §7).
- fam20 keeps v2's ratios (geometric mean 1.16, `rounds/r01/report.md` §7).

**Timing, v1 ÷ v4,** for the 10 timed fam11 shapes, cold. Both ABBA halves agree within 0.016 (5x32x339), and within 0.003 on the other nine:

| Shape (B x H x S_q x S_kv x D) | Source | v1 (µs) | v4 (µs) | Speed-up | Gate (v1 ÷ c1) |
|---|---|---|---|---|---|
| 1 x 32 x 2463 x 2463 x 128 | train | 2418.0 | 1056.8 | 2.288 | 2.282 |
| 3 x 8 x 233 x 233 x 128 | train | 49.8 | 29.4 | 1.693 | 1.685 |
| 4 x 6 x 2048 x 2048 x 128 | train | 1126.4 | 554.4 | 2.032 | 2.030 |
| 4 x 32 x 2871 x 2871 x 128 | train | 14164.2 | 5598.4 | 2.530 | 2.530 |
| 1 x 8 x 1899 x 1899 x 128 | eval | 465.7 | 278.5 | 1.672 | 1.677 |
| 3 x 32 x 1019 x 1019 x 128 | eval | 1342.0 | 613.8 | 2.186 | 2.190 |
| 4 x 6 x 1023 x 1024 x 128 | eval | 295.6 | 152.8 | 1.935 | 1.938 |
| 4 x 6 x 1024 x 1024 x 128 | eval | 291.3 | 152.7 | 1.908 | 1.914 |
| 5 x 32 x 339 x 339 x 128 | eval | 309.2 | 172.0 | 1.798 | 1.808 |
| 8 x 32 x 594 x 594 x 128 | eval | 1487.0 | 609.8 | 2.438 | 2.441 |

The geometric mean is **2.03** over the 10 shapes: 1.97 on the evaluation shapes, 2.11 on the training shapes. Every ratio is within 0.010 of the gate's. v1 and v3 compile fam11 to the same program, so the gain against v1 is c1's alone.

**Known regressions:** none appended. M6 found nothing to review, and `known_regressions.json` is unchanged.

## 8. Worst per-workload ratio

- **Against v_r (v3): 0.596** (fam11/1x8x1899, cold): the smallest gain, 1.677 x, so no workload is slower.
- **Against v1: 0.596** (same workload).
- **In the S9 rerun,** no v4 program is slower than v1's. The smallest fam11 gain is 1.672, and every other program is byte-identical to the v3 program that S9 of r02 measured, whose smallest gain against v1 was 1.020 (fam17 at 32²).

## 9. Effort

Round r03 ran from 2026-11-29 07:05Z (checkpoint "S10 r02") to 2026-11-30 14:52Z (checkpoint "S9 v4"; `versions/usage/usage_ledger.jsonl`).

- **Agent:** evolution 171.4 M tokens (3.09 M uncached input or cache writes, 0.93 M output, 680 calls); active time 31.8 h. This includes r04's intake and pairing preparation, which overlapped S9 from about 2026-11-30 01:00Z: the fam04 and fam14 expert wrappers, three CPU build jobs (one refused by the memory precheck), and the inspection of the expert kernels.
- **Cluster (allocation ASC26098), r03's own jobs:**
  - gpu-a100-small: 2 jobs, about 1.9 A100 node-hours (r03's pairing step of 3621436, 0.93 h, and the experiments, 3621871, 0.97 h);
  - gpu-a100-dev: 13 jobs, about 5.5 node-hours. The node-fault episode on c301-003 cost about 3.2 of them (3622289, the hung runs of 3622290, and the diagnosis 3622537). S9 cost 0.84;
  - development: 5 jobs, about 0.23 node-hours (candidate builds, the gate build, the v4 build, an hlo-opt step);
  - 3 jobs cancelled while pending, costing nothing.
- **Queue wait:** the user's v2 session held the three gpu-a100-small slots from the gate onward, so the gate and S9 ran on gpu-a100-dev (1 running job per user). S9's first job waited about 17.5 h there (submitted 2026-11-29 20:02Z, started 2026-11-30 13:32Z). The account's fair share was 0.14 on 2026-11-30.

## 10. What is not established

- **Reach outside fam11.** The rule fired on no workload outside fam11: the models' attention is f32 (refused by design), and fam20 is a backward pass. Whether real frameworks' graphs produce the matched form is not measured; masks and causal attention are refused.
- **Brittleness.** A frontend change can move a model from the fast path back to v3's path without an error. XLA's maintainers removed rewriters of this kind for that reason (openxla/xla issue 23389). The held-out set will show some of it.
- **The cuDNN engine.** cuDNN 9.28 picks `knob_1`, which is 3% to 40% slower than PyTorch's `knob_3` in the pairing session. XLA passes no knob, so the gain depends on cuDNN's heuristics. Only cuDNN 9.28.1 was run.
- **The host side.** What the host does in the first-call delay is not established, nor whether later calls of a process pay a cost that the kernel-time protocol does not see. The memsets were traced once per side, with free clocks.
- **The node fault.** The cause of the two model-run hangs on c301-003 was not sampled.
- **Other shapes and targets.** Head dims other than 128, bf16, rows with inf or NaN, and GPUs other than sm_80 ran only in unit tests or not at all. Hopper and newer are refused by design.
- **Strategy B** (the expert's mechanism generated by XLA) was not built. With c1, XLA ÷ FA2 is 1.11 to 1.13 on the long training shapes and 0.62 at S = 233 (indicative, across sessions).
- **Expert comparison on the evaluation shapes:** the gate does not run the expert.

## 11. Integrity notes

Corrections (ledger `correction`), none changing a verdict:
- **M1 written early** (record 57). At 11:14Z the ledger said M1 PASS after the first two steps, without the existing test target the plan names. It was corrected at 15:49Z, and M1 stayed open until job 3622787 ran `nvptx_compiler_test_a100` on an A100. `cudnn_custom_call_compiler_test`, also named in the plan, does not exist at v3.
- **S9's agreement bound** (record 74). The s9_rerun record says the fam11 ratios are within 0.014 of the gate's. The largest difference is 0.010, so the bound was loose but not wrong.

Harness fixes and changes:
- **Attempt 1 on c301-003** (`harness_fix`, record 52). The invalidated records were moved to `runs_attempt1/`, `artifacts/compile_attempt1/` and `artifacts/checks_attempt1/` (kept), and exactly those steps were redone with `--exclude=c301-003`. The diagnosis is in `candidates/c1/post_gate_diag/`.
- **To run a GPU test at M1,** `tacc/candidate_s6.slurm` gained an optional `GPU_TESTS=1`.
- **fam11 was wired for pairing** (`harness_change`, record 3) the same way as fam20.
- After the round, as part of r04, every GPU job script now points the CUDA JIT cache at a node-local directory (`CUDA_CACHE_PATH`). That removes the NFS lock seen on c301-003. Jobs still exclude the node.

**Two gate evaluations exist.** `gate.json` is the evaluation of 15:47Z, made before the M1 records were pulled (M1 NEEDS_EVIDENCE there). `gate_final.json` (18:30Z) is the decision. The evaluator never overwrites a gate result.

## 12. Records

| What | Where |
|---|---|
| Inputs and pairing | `manifest.json`, `pairing/`, `eval_sets/seed20264124.json` |
| Triage | `inspect/` (`fam11/expert.md`, `fam11/xla.md`, `experiments/`), `diagnosis.md`, `gaps.json`, `tuning_opportunities.md`, `strategies.md` |
| Proposal and review | `proposals/c1/` (design and test plan), `candidates/c1/proposal_final.json`, `proposal_final.review.json`, `integrity_final.md` |
| Candidate c1 | `candidates/c1/`: `c1.patch`, `freeze.json`, `build_and_tests/`, `correctness.json`, `workloads.json`, `timing/`, `gate.json`, `gate_final.json`, `fmha_hlo_gate.txt`, `memory_fam11.json`, `memsets_eval.json`, `post_gate_diag/`, `runs_attempt1/`, `decision.md` |
| Version v4 | `versions/v4/` (`manifest.json`, `SHA256SUMS`, `known_failures.json`, `cumulative/`), `versions/ledger.jsonl`, `known_regressions.json` (unchanged) |
| Cumulative suite | `suite/cumulative.json`: 44 workloads after this round (11 each of fam01, fam11, fam17, fam20) |
| Ledger | `ledger.jsonl`: every stage, job, correction and decision |
