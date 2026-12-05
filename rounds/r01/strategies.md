# Round r01 (run v2): the strategies, side by side

**Status: 2026-11-27, about 01:25Z. The gate of candidate c1 is complete: `ELIGIBLE_FOR_HUMAN_REVIEW`.** Nothing is merged, and the version is still v1. Three experiments are queued on node job 3617034, which is still waiting in the queue:
- X2c rest: the option on the 7 training workloads it has not reached;
- X2e: the option recompiled with v1's autotune decisions;
- X2d: c1 compiled together with the option.

The numbers they will settle are marked *(pending)*. The decisions that are the user's are in section 7. Section 8, the hardware notes, was added at about 03:20Z.

**Setup.**
- **Compiler and GPU:** XLA v1 is `openxla/xla@97b8433b`, on an NVIDIA A100-PCIE-40GB (Lonestar6, node c317-013).
- **Times:** GPU kernel times with cold caches, at the A100's base clock (`ncu --clock-control base`), as medians. Every ratio comes from one ABBA run.
- **The speed-up is measured on the batch's expert-kernel workloads,** as the user asked on 2026-11-26.
  - Batch 1 has 50 expert units and 55 training workloads; 5 units carry two shapes.
  - Each unit's own expert kernel is the bar.
  - The gate's M4 is reported as well. It is computed on the round's sealed evaluation shapes.
- **Shape notation:**
  - prefill: [B, Hq, Hkv, S, D];
  - decode: [B, Hq, Hkv, q_len, kv_len, D];
  - paged: the decode fields plus a page size.

Records: `strategy_numbers_provisional.json` (`tacc/r01_strategy_numbers.py`), `candidates/c1/decision.md`, `candidates/c1/expert_report.json` and `inspect/experiments/x2_no_dot_strength_reduction/`.

## 1. What the round found

XLA v1 time ÷ the unit's own expert kernel time, geometric mean per family (`candidates/c1/expert_report.json`; the pairing session times XLA and the experts together). Above 1, XLA is slower.

| Family | Units | XLA v1 ÷ own expert | Gap |
|---|---|---|---|
| Prefill attention, f16 | 9 | 3.15 | **r01-g1**: the S × S scores and probabilities go through device memory, in three kernels |
| Prefill attention, bf16 | 4 | 3.60 | r01-g1 |
| Decode attention, f16 (q_len 1 and 4) | 17 | 2.06 (0.95 to 12.10) | **r01-g2** (q_len 1): both dots strength-reduced into multiply + reduce |
| Decode attention, bf16 | 6 | 4.77 | r01-g2 |
| Paged attention, f16 | 4 | 2.22 | r01-g2 for q_len 1 |
| Paged attention, bf16 | 4 | 2.00 | r01-g1 for paged prefill |
| Variable-length prefill | 1 | 1.84 (4.28 to the fastest expert) | not matched (padded batch) |
| Gather-GEMM-scatter | 1 | 10.35 | not addressed this round |
| SwiGLU, LayerNorm-GEMM, BMM with permuted output | 3 | 1.00 to 1.06 | none: XLA is at the expert |
| GEMM-softmax (fam16, v1 contract) | 1 | 0.23 | none: XLA is faster |

- **Overall:** XLA v1 takes 2.23× its unit's own expert (54 unit workloads with an expert time) and 2.37× the fastest expert. 10 of the 54 are already below their own expert.
- **Gap g1, prefill attention:** v1 compiles attention as three kernels, QKᵀ GEMM, softmax and PV GEMM. The S × S scores are written to and read back from device memory, and the softmax alone takes the largest share, for example 2814 of 5977 µs. The expert keeps them on chip (online softmax). Strategy A addresses it.
- **Gap g2, decode attention (q_len 1):**
  - **Mechanism:** the pass `dot-strength-reduction` rewrites both attention dots, whose query operand is a vector, into multiply + reduce. Its size test, `IsMatrixMultiplicationTooSmallForRewriting(dot, 1e7)`, leaves the batch dimensions out. For decode 2×32×8 with head 96, p·V counts 1.6 × 10⁶ per batch over 64 batches.
  - **Cost of the rewrite:** the p·V reduction then reads V across the cache layout, unsplit, once per query head. That takes 1885 of 2176 µs.
  - **Diagnosis:** `diagnosis.md`, g2.
  - Strategy B addresses it.

## 2. The strategies

Speed-up over v1 on the 55 training workloads (geometric mean, 95% bootstrap interval with the gate's resamples and seed). A workload a strategy does not change counts as 1.

| | Strategy | What it changes in XLA | All 55 | The workloads it changes | XLA ÷ own expert (v1: 2.23) | Gated | Main cost or risk |
|---|---|---|---|---|---|---|---|
| A | **c1: fused attention kernel** | a new fusion kind with its Triton emitter and a pass; +2301/−2 lines, 19 files; on by default for compute capability ≥ 8.0 | **1.193** (1.073 to 1.355) | 8: **3.374** (2.700 to 4.152), 1.94 to 5.39 | 1.86 | **yes: M4 G = 1.713 (1.530 to 1.949) on 10 unseen shapes, smallest gain 1.31, nothing slower** | design score 3.25, below the 3.3 bar; 2301 lines |
| B1 | **The option `xla_disable_hlo_passes=dot-strength-reduction`** | nothing: a per-compile option (rung 1, tuning: recorded, not patched) | 1.251 (1.122 to 1.420) *(pending X2e)* | 17: **2.066** (1.604 to 2.716), 1.06 to 5.94 | 1.77 | no | larger numerical error (below); turns the pass off for the whole program |
| B2 | **c2: count the batch in the pass's size test** | a policy change of the existing pass (rung 2), a few lines; not implemented | expected as B1 | expected: the same 17 (20 with the scaled inputs) | expected 1.77 | no: needs design review, implementation, a new evaluation set and a gate | about 3 A100 node-hours; the precision issue must be designed out |
| A + B | c1 with B1 or B2 | A's and B's | 1.494 (1.293 to 1.740) *(pending X2d)* | 25: 2.417 (1.960 to 2.975) | 1.48 | no | A's and B's |

- **Only A has evidence on shapes that were not seen during its design.** Every B number comes from one compile per training workload.
- **No workload is changed by both A and B.** A acts on prefill and paged prefill (q_len ≥ 64, head ≤ 128); B acts on q_len-1 decode and paged decode. A + B is therefore the product of the two. X2d checks that the two compile together into the programs of their parts.

### A. Candidate c1: one fused attention kernel for prefill

- **Idea.** v1's three attention kernels (QKᵀ GEMM, softmax, PV GEMM, with the S × S scores in device memory) become one Triton kernel: 128-row query tiles, online softmax over 64-key blocks. It applies to f16 and bf16 prefill and paged-prefill attention with head size ≤ 128, q_len ≥ 64, and at least as many programs as SMs (108).
- **Modification.**
  - Branch `r01/c1-triton-fused-attention`, frozen commit `e8d79967`, cut from v1. 19 files, +2301/−2 lines, of which 610 are tests in two new files.
  - It adds a fusion kind (`__triton_fused_attention`), a pass (`FusedAttentionRewriter`), a Triton emitter (`fused_attention.cc`), exclusions in 4 consumers, and one option to turn it off (`xla_gpu_experimental_disable_triton_fused_attention`, default false).
  - Layers: fusion and code generation (rung 5).
  - Made with 3 build-fix attempts (the maximum) and 1 design revision.
- **Gate result** (`candidates/c1/decision.md`). The evaluation shapes were opened after the freeze, and the three sides (v1, v_r = v1, c1) were timed in the same runs.
  - **M1 build and tests: pass.** 17 steps. The test targets were run again with `--nocache_test_results`, because the first pass reported Bazel's cached results.
  - **M2 correctness: pass.** 151 workloads (67 training, 72 evaluation, 12 models), 0 new failures. Two workloads fail the oracle on all three sides with a program c1 leaves identical: gather-GEMM with scaled inputs, and a decode shape with q_len 8. The rule excludes and reports them; they are findings about v1.
  - **M3 reach: pass.** 10 evaluation shapes in 4 families.
  - **M4 gain: pass.** G = 1.713 on the 10 shapes (1.305 to 2.477 each).
  - **M5 hard limit: pass.** Nothing is slower. The smallest gain is 1.305, on paged bf16 7×16×4×128×12224×64, where 112 programs run on 108 SMs. The timing noise of this node is 0.13%.
  - **M6: nothing to review.** No model's program changed.
  - **M7: open.** It is the user's approval.
- **On the expert-kernel workloads:**

  | Unit | Own expert | Workload | Speed-up | XLA ÷ own expert, v1 → c1 |
  |---|---|---|---|---|
  | K0333 | FA2 forward | prefill bf16 4×32×32×2048×32, causal | 5.391 | 7.73 → 1.43 |
  | K0328 | FA2 forward | prefill f16 4×32×32×2048×64, causal | 4.516 | 5.57 → 1.23 |
  | K0311 | FA3 forward | prefill f16 4×32×8×2048×64, causal | 4.497 | 6.14 → 1.37 |
  | K0312 | FA3 forward | prefill f16 4×32×8×2048×96, causal, softcap | 3.077 | 5.18 → 1.68 |
  | K0331 | FA3 forward | prefill bf16 2×32×8×2048×128, causal | 2.963 | 4.78 → 1.61 |
  | K0287 | CUTLASS 41 FMHA | prefill f16 16×12×12×1024×64 | 2.954 | 1.67 → **0.56** |
  | K0307 | FA3 paged | paged bf16 4×32×8×512×4096×64, causal | 2.932 | 3.81 → 1.30 |
  | K0308 | FA3 forward | prefill f16 4×32×8×2048×96 | 1.942 | 3.45 → 1.78 |

  After c1, K0287 runs faster than its own expert kernel.
- **Costs.**
  - **Device memory is lower:** buffer bytes are 0.03 to 0.38 of v1's (median 0.10), because the scores are never written.
  - **Compile time:** XLA's own compile is a median 1.14× v1's (0.41 to 0.81 s against 0.37 to 0.92 s); the whole compile step is 1.03×.
- **Weak cases.**
  - Short queries over long keys near the 108-program threshold: 1.31×. The experts split the keys there; c1 does not.
  - Non-causal head 96, padded to 128: 1.94×, still 1.78× behind its expert.
  - Head 192 and 256 are excluded, because no tiling beat v1 in development.
- **Design score at the final stage: 3.25, below the 3.3 bar (REVISE_DESIGN).** All hard gates pass. P4 stays at 3, because negative tests cover about 5 of the matcher's 43 rejection paths; one negative test per rejection class would give 3.40. Under the gate's rules the score goes to the user's decision and does not change the verdict.

### B. Decode attention without strength reduction (gap r01-g2)

**Idea.** With the pass off, both decode dots become Triton GEMM fusions instead of multiply + reduce:
- q·K is a Triton GEMM with the grouped-query broadcast inside;
- the softmax is a Triton softmax;
- p·V is a split-K Triton GEMM, followed by a reduction of its partial sums.

**What the option changes.** It changed the GEMM count in exactly 20 programs, all q_len-1 decode or paged decode (17 normal, 3 scaled inputs). These 20 are B. Every one of the 17 timed is faster (scaled inputs are not timed), and no model is among them.

| Workload | Unit | Speed-up (ABBA halves) | XLA ÷ own expert: v1 → B | Oracle error ÷ bound: v1 → B |
|---|---|---|---|---|
| decode f16 2×32×8×1×16384×96 | K0303 | 5.938 (5.938, 5.942) | 12.10 → 2.04 | 0.33 → 0.40 |
| decode bf16 2×32×8×1×16384×64, softcap | K0324 | 5.424 (5.429, 5.426) | 7.84 → 1.45 | 0.20 → 0.38 |
| decode bf16 1×32×8×1×16384×128, softcap | K0301 | 3.957 (3.953, 3.960) | 4.38 → 1.11 | 0.16 → 0.30 |
| decode bf16 1×16×4×1×16384×192, softcap | K0304 | 3.790 (3.792, 3.784) | 4.57 → 1.21 | 0.27 → 0.49 |
| decode f16 8×32×32×1×4096×128 | K0643 | 2.518 (2.518, 2.517) | 5.38 → 2.14 | 0.37 → 0.46 |
| decode bf16 8×32×32×1×4096×96 | K0622 | 2.506 (2.506, 2.506) | 6.68 → 2.66 | 0.32 → 0.54 |
| decode f16 16×32×32×1×4096×64 | K0628 | 2.348 (2.349, 2.345) | 6.08 → 2.59 | 0.43 → 0.48 |
| decode f16 16×32×32×1×8192×32 | K0631 | 2.319 (2.318, 2.320) | 4.63 → 2.00 | 0.37 → 0.47 |
| decode f16 8×32×32×1×2048×256 | K0639 | 2.124 (2.124, 2.125) | 5.24 → 2.46 | 0.28 → 0.49 |
| decode bf16 8×32×32×1×2048×192 | K0641 | 2.012 (2.015, 2.011) | 4.15 → 2.06 | 0.27 → 0.36; **scaled inputs 0.36 → 0.97** |
| paged f16 2×32×8×1×16384×96 | K0310 | 1.466 (1.467, 1.466) | 2.84 → 1.94 | 0.25 → 0.69 |
| paged f16 2×32×8×1×16384×64, softcap | K0321 | 1.287 (1.288, 1.287) | 1.78 → 1.38 | 0.45 → 0.47 |
| paged f16 2×16×4×1×16384×192 | K0305 | 1.186 (1.186, 1.184) | 2.58 → 2.17 | 0.54 → 0.54; scaled 0.09 → 0.57 |
| decode f16 1×16×16×1×16384×192 | K0627 | 1.114 (1.111, 1.117) | 1.18 → 1.06 | 0.47 → 0.67 |
| decode f16 1×16×16×1×16384×128 | K0621 | 1.109 (1.106, 1.111) | 0.97 → 0.87 | 0.31 → 0.44 |
| decode f16 1×16×16×1×16384×96 | K0632 | 1.093 (1.092, 1.093) | 1.00 → 0.91 | 0.31 → 0.39 |
| decode f16 1×16×16×1×16384×256 | K0616 | 1.063 (1.062, 1.063) | 0.95 → 0.89 | 0.32 → 0.44 |

- **The gain is largest where batch × heads is large or queries are grouped.** At batch 1 with 16 heads and no grouping, v1's reductions already split well, and the gain is 1.06 to 1.11.
- **Every B program passes the oracle, but 19 of the 20 have a larger error than v1's** (the other is equal to three digits), up to 0.97 of the bound on bf16 decode with scaled inputs.
  - The HLO shows a likely cause: v1's q·K reduction produces the scores in f32, while B's q·K GEMM writes them in f16 or bf16, the dot's declared type, before the softmax. The experts keep the scores in f32 too.
  - Not established by an experiment.
  - On unseen shapes this is a real risk of an M2 failure. A B2 design should keep the scores in f32.
- **The other 28 programs the option changed are probably not the option's doing.** 21 of them are training workloads and 7 are models.
  - Their HLO keeps v1's GEMM structure. 13 differ only in the autotuned settings that XLA stores with each kernel (tile configurations, split-K). 15 differ in which backend runs a GEMM (cuBLAS against a Triton fusion) or in another autotuned choice.
  - X2 compiled the option's side from an empty autotune cache, while the v1 side was compiled once with its own tuning. Two independent tunings can choose differently (`references/MEASUREMENT.md` §9). See the harness finding in section 7.
  - All 9 workloads that ran slower with the option are among these 28: 0.80 to 0.9999.
    - gather-GEMM 16384: 0.80, cuBLAS against Triton;
    - decode q_len 4, head 256: 0.90, tile configurations only;
    - prefill bf16 head 256: 0.91, cuBLAS against Triton;
    - LayerNorm-GEMM: 0.96;
    - paged bf16 head 192: 0.97;
    - four at 0.997 to 0.9999, two of them models.
  - **Read as measured, without separating these:** the 34 timed changed training workloads give 1.438 (1.212 to 1.732).
  - **X2e recompiles every program the option changed (48 so far) with v1's autotune decisions** (the gate's decision reuse). A program that then becomes identical to v1's was changed by the autotuner, not by the option. *(pending)*
- **B1, the option** (rung 1).
  - **Modification:** none. A user can pass it per compile.
  - **Scope:** it turns the pass off for the whole program, so it also keeps every other vector-operand dot as a dot. In the 48 training workloads and 12 models checked so far, no other program changes structure.
  - Under the experiment's rules, a tuning finding is recorded, not patched.
- **B2, a candidate c2** (rung 2, `diagnosis.md` g2).
  - **Modification:** count the batch in the pass's size test. A batched vector-matrix dot is kept as a dot when batch × (lhs_non_contracting + rhs_non_contracting) × contracting ≥ 1e7, the existing threshold. Every q_len-1 workload of this batch passes that test.
  - **Predicted reach:** the same 20 programs. B2 only narrows where the pass applies, and the pass applies in no other workload of this batch or the suite, so B2 can change no other program. That is a prediction, which c2's gate would test.
  - **Steps needed:**
    1. a design review (a policy change of an existing pass);
    2. the implementation, with negative tests: a small batched vector product still strength-reduced; an unbatched one unchanged;
    3. the scores kept in f32 (above);
    4. the round's second evaluation set;
    5. a gate.
  - **Autotuning:** the diagnosis planned `--fresh-autotune`. B2 does not change what the autotuner considers, only which instructions exist, so decision reuse applies (MEASUREMENT §9, rules 3 and 4). The design review decides.
- **What neither B fixes.** After B, decode is still 1.49× (f16) and 1.75× (bf16) behind the experts. The rest of the gap has three causes:
  - the gathered K and V are materialized;
  - the kernels are separate;
  - the key sequence is not split across programs.

  It needs a fused decode kernel (split-KV, in-place cache reads): a larger change for a later candidate.

### A + B

- **No workload is changed by both** (checked on the records). A + B is then 1.494 (1.293 to 1.740) over the 55 training workloads, and the own-expert gap goes from 2.23 to 1.48.
- **X2d** compiles the frozen c1 together with the option and compares the programs with c1's own and with the option's. *(pending)*
- **If A is accepted, B2 is cut from that version** and gated against it (v_r = v1 + c1), not merged side by side.

## 3. Against the expert

XLA time ÷ the unit's own expert kernel time, geometric mean per family. The first column is the pairing measurement. The others divide it by each strategy's speed-up, which comes from another session (the gate, or X2), so they are indicative. The same v1 program timed in the pairing and the gate sessions agrees within 0.07%.

| Family | Units | XLA v1 | A | B | A + B |
|---|---|---|---|---|---|
| Prefill f16 | 9 | 3.15 | 1.64 | 3.15 | 1.64 |
| Prefill bf16 | 4 | 3.60 | 1.80 | 3.60 | 1.80 |
| Decode f16 | 17 | 2.06 | 2.06 | 1.49 | 1.49 |
| Decode bf16 | 6 | 4.77 | 4.77 | 1.75 | 1.75 |
| Paged f16 | 4 | 2.22 | 2.22 | 1.81 | 1.81 |
| Paged bf16 | 4 | 2.00 | 1.53 | 2.00 | 1.53 |
| Varlen, gather-GEMM, SwiGLU, LN-GEMM, BMM, fam16 | 6 | unchanged | | | |
| **All, own expert** (54) | | **2.23** | **1.86** | **1.77** | **1.48** |
| All, fastest expert | | 2.37 | 1.98 | 1.88 | 1.57 |
| Units below their own expert | | 10 | 11 | 10 | 11 |

The gate does not run the experts, so nothing here is established for the evaluation shapes.

## 4. How the strategies relate

- **A and B are separate.** They act on different workloads, with different mechanisms and no shared code.
- **B1 and B2 have the same effect where it matters.** B1 is a switch a user sets per compile, and it disables the pass everywhere. B2 makes the right choice the default, and only where the pass's size test is wrong.
- **Every candidate is cut from the current version.** A further candidate in this round gets a new evaluation set; the one opened for c1 has been seen. The round allows 3 candidates, and 1 is used.

## 5. What it cost

| | A100 node-hours | Note |
|---|---|---|
| Setup of the v2 node (FlashAttention-3 sm80 build, expert smoke tests, timing noise) | 1.9 | node job 3615866 |
| Pairing of batch 1 (experts and XLA v1) | 5.6 | 4 steps |
| Triage experiments for g1 (X1, X1b to X1d) | 1.4 | |
| Development checks of c1 | 0.4 | 3 attempts and matcher debugging |
| Gate of c1 | 2.45 | preparation, gate, G6 |
| B's experiments (X2, X2b, X2c) | 3.65 | X2c was cut off by the node's 16 h limit |
| Between steps | 0.6 | |
| **Node job 3615866** (gpu-a100, a full node) | **16.0** | **48 SU** at 3 SU per node-hour |
| Replacement node 3617034 (X2c rest, X2e, X2d) | at most 2.5 | pending; at most 7.5 SU; it ends 10 min after its queue empties |

- **CPU jobs of c1** (development queue): 6 build and test jobs (one failed build attempt) and 1 hlo-opt job, 0.99 node-hours.
- **Allocation balance:** 28,043 SU on 2026-11-27.
- **Agent usage since run v2 began** (2026-11-26 07:50Z; this session's transcripts; `tools/usage.py report --since`):
  - evolution work: 333.3 million tokens, almost all read from cache, of which 1.42 million were output; at most 15.0 active hours, including waits for jobs;
  - setup of run v2: 67.3 million tokens and 2.4 hours.
- **c1 itself:** 3 build-fix attempts, 1 design revision, 1 of the round's 3 candidates.

## 6. What is not established

- **B on shapes that were not seen:** there are no evaluation-shape numbers for B. The round's first evaluation set is spent on c1.
- **Whether the 28 other programs changed only by the autotuner's choice** *(X2e)*. Also open: whether the option changes any of the 7 training workloads X2 has not reached (6 prefill f16 and the variable-length one) *(X2c rest)*.
- **c1 and the option compiled together** *(X2d)*.
- **The cause of B's larger numerical error**, and whether B2 can keep the scores in f32 without losing the gain.
- **Repeatability of B's tuning:** each new GEMM of B was tuned once (one compile per workload).
- **c1 on GPUs other than the A100.** Its rule admits compute capability 8.0 and later.
- **c1's exclusion paths in horizontal fusion and the cost-model statistics:** no test asserts them.
- **Times at a free-running clock:** every time here is at the base clock.
- **Transfer to families the experiment has not seen.** Run v2's batches cover all 9 contract families of the v1 run, so the v1 run's held-out split is not an untouched test for run v2 (reported 2026-11-26).

## 7. Recommendation, and the decisions that are the user's

**Recommendation** (the agent's; the choice is the user's):

1. **Accept A (c1) as the next version.**
   - For it:
     - It is the only strategy with evidence on unseen shapes.
     - It passed every gate condition with nothing slower and no new oracle failure.
     - It lowers memory instead of raising it.
     - It closes most of the prefill gap: 3.15 and 3.60 down to 1.64 and 1.80 of the expert.
   - Against it: a design score of 3.25, whose cause is the thin negative tests of its matcher, and 2301 new lines.
   - A revised c1 with one negative test per rejection class would score 3.40. But it would be a new candidate, with a new evaluation set and a new gate.
2. **Make B2 the next candidate (c2), cut from the accepted version.**
   - Decode is the largest remaining gap (2.06 and 4.77 of the expert), and B shows 2.07× on its 17 workloads with nothing slower.
   - The change is small: the policy of an existing pass.
   - Its design must keep the attention scores in f32, because B's error rises to 0.97 of the bound.
   - Cost: about 3 A100 node-hours with the gate.
3. **Record B1 as a tuning finding,** with X2e's reading once it is in.
4. **Leave for later:** a fused decode kernel (the decode gap left after B), gather-GEMM (10.35, one unit), and prefill with head 192 and 256.

**The decisions that are the user's:**

1. **M7 for c1:** merge it as the next version, decline it, or ask for a revised candidate. The tools name the next version "v2", although this copy of the experiment is also called run v2. Here the copy is called "run v2" and the version "v2".
2. **Whether B2 becomes candidate c2 now.** That means round r01 goes on with its second of 3 candidates. The alternative is to close the round after the decision on c1 and take decode up later.
3. **Whether the decode precision requirement (scores in f32) is a design constraint for c2,** or only a risk to report.

**Findings that concern the harness and the other stacks:**

- **The harness compiled every experiment's option side from an empty autotune cache.** `references/TOOLS.md` said every later side starts from the cache of the side before it. So a v1/option difference could be the autotuner's choice alone. That is the likely source of the 9 apparent slowdowns above, and X2e tests it.
  - Fixed with an opt-in `--exp-seed` (`versions/ledger.jsonl`, harness_fix). Without the option the behaviour is unchanged.
  - The v1 run's experiments used the same code and are not reassessed here.
- **The node's 16 h limit cut off one experiment step (X2c).** Its partial timing directory was moved aside with its bytes unchanged. Nothing was overwritten, and the step's rest was requeued (ledger, `node_job_end`).

## 8. Hardware notes (added 2026-11-27, about 03:20Z; the agent's reading)

Records: `inspect/hw_notes/`.
- `hw_view.txt`: per-kernel ncu medians and static PTX counts.
- `roofline.txt`: achieved rates.
- `c1_loop_mix.txt`: the instruction mix of c1's key loop.

**How the rates are computed.**
- **Peaks** at the 765 MHz base clock that every time here uses: 169 TFLOP/s dense f16/bf16 tensor MMA (2048 FLOP per clock per SM, 108 SMs), and 1.555 TB/s DRAM (the device's rated peak). The ridge point is 109 FLOP/byte.
- **Strategy times** are v1's pairing time ÷ the strategy's speed-up, so the rates are cross-session and indicative.
- **Work counted:** prefill FLOPs count only the unmasked half of a causal workload. Decode bytes are the K and V rows read once, plus q and the output.

| Workloads | Bound by | v1 | Strategy | Own expert |
|---|---|---|---|---|
| A: the 8 prefill | tensor cores | 5–20% | c1 26–49% | 27–70% (fastest 38–71%) |
| B: the 7 grouped-query decode and paged decode | DRAM | 3–15% | 16–27% | 23–39% (fastest 23–53%) |
| B: the 6 multi-head decode, batch 8 or 16 | DRAM | 11–14% | 28–29% | 57–76% |
| B: the 4 multi-head decode, batch 1, 16 heads | DRAM | 54–73% | 59–78% | 54–72% |

**A (c1).**
- **What it emits** (PTX: `candidates/c1/s6_dev/g6_ptx.md`, `c1_loop_mix.txt`):
  - one kernel with 4 warps;
  - `mma.sync.m16n8k16`, f16 or bf16 in, f32 accumulate;
  - `ldmatrix` (`.trans` for V);
  - 16-byte `cp.async.cg` in a 3-stage pipeline up to head 64, 2 stages at head 128;
  - `ex2.approx` for the exponent, and `tanh.approx.f32` for a 16-bit softcap.
- **The key loop,** per thread and 64-key tile: 128 MMAs, 40 `ldmatrix` and 8 `cp.async`. It has no shared-memory store and no global store, so the probabilities stay in registers and feed the second MMA, as in FlashAttention-2.
- **On K0328** (ncu): v1 runs 1375 + 2181 + 864 µs in three kernels; c1 runs 979 µs in one.
- **Reading** (hypotheses, not profiled). c1 uses the experts' instruction set. The remaining 1.2–1.8× lies in the loop's other work and in scheduling:
  1. **About 700 non-MMA instructions for every 128 MMAs per tile.** Of these:
     - 348 are f32 arithmetic (scale and max are not folded into one FMA);
     - 68 are `ex2`;
     - 160 are f16↔f32 conversions, 128 of which round the scores to f16 and back, reproducing the program's f16 dot output;
     - 133 are compares and selects, mostly for the mask and the key bound, done on every tile. FlashAttention-2 masks only the tiles that cross the diagonal.

     On the A100 this work competes with the MMAs for issue slots.
  2. **No grouped-query packing:** each query head re-reads its KV head. FlashAttention-3 packs the group into one tile.
  3. **Head 96 is padded to 128,** so a quarter of the MMA work is padding. K0308 reaches 40% of the peak; FlashAttention-3 reaches 70%.
  4. **One program per (query tile, head),** with no split-KV and no persistent scheduling. At 112 programs on 108 SMs (the gate's 1.31× case), most SMs hold one 4-warp CTA.
- **Untested ideas for a later candidate:**
  - mask only the tiles that cross the diagonal;
  - keep the scores in f32 where `xla_allow_excess_precision` permits it (`xla.proto` field 122, default true at v1);
  - pack the query group.
- **Scope:** the rule turns c1 on for compute capability 8.0 and above, but it is tested only on the A100.

**B (decode without strength reduction).**
- **v1:** two CUDA-core reduction kernels, with no `mma` (warp shuffles and shared memory). On K0303 the p·V reduce takes 1885 of 2176 µs: it reads V with a stride of head_dim, unsplit, once per query head. The whole program runs at 3% of the DRAM peak.
- **B runs five kernels:**
  1. a copy of the selected cache rows (`loop_gather_fusion`);
  2. a Triton GEMM for q·K;
  3. a Triton softmax;
  4. a split-K Triton GEMM for p·V;
  5. a small reduce of the split-K partial sums.
- **The GEMMs** use `mma.sync.m16n8k16` with f32 accumulation and `cp.async`. But each query head is its own GEMM, with one real row of the MMA's 16 (K0303: grid of 64 heads × 256).
- **Why B is faster:** decode is far below the ridge (1 FLOP/byte multi-head, 4 grouped), so the tensor cores are not the source of the gain. The gain comes from contiguous 16-byte loads along head_dim and from split-K.
- **Where B's time goes:**
  - **The cache copy** takes 141 of 366 µs on K0303, 769 of 1207 µs on K0628, and 152 of 380 µs on paged K0310 (a transpose fusion there). It runs at 85–92% of the DRAM peak and is pure overhead: the experts index the cache in place.
  - **Multi-head shapes (K0628):** the GEMMs read K and V at 81–84% of the peak. Without the copy, B would take about 437 µs; the expert takes 466 µs.
  - **Grouped shapes (K0303):** the GEMMs reach about a third of the peak.
  - **Batch 1 (K0621):** the program has no copy kernel.
- **Precision:** the MMAs accumulate in f32, but the q·K GEMM stores the scores as f16 or bf16. Keeping f32 scores doubles their bytes: about +4% of the traffic on K0303 and +1.6% on K0628.
- **Reading:** B fixes the access pattern, not the algorithm. After B2, the steps to try, in order:
  1. let the GEMMs read the cache rows in place (on the multi-head shapes, the copy is most of the remaining gap);
  2. pack the query group into one MMA tile;
  3. only then, a fused split-KV decode kernel.

  B2's hardware risk is low: it produces the same kernels, with a narrower trigger.

**A + B.** They have no kernel in common: c1 needs q_len ≥ 64, and B acts only on q_len 1. X2d checks the combination as compiled.
