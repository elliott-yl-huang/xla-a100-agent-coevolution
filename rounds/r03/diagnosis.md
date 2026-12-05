# Round r03 diagnosis: fam11 attention prefill forward, fp16 (v_r = v3)

Every time below is a GPU kernel time at the A100's base clock (765 MHz), cold caches, median of 20 calls over both ABBA halves. Each ratio is formed inside one ABBA run, and both halves agree within 0.3% (pairing, job 3621436) or 0.4% (experiments, job 3621871).

## 1. Symptom

XLA v3 is 2.29 x to 2.87 x slower than FlashAttention-2 on the three large training shapes; at S = 233 it is level with FlashAttention-2, and cuDNN's kernel is 2.36 x faster than both (`pairing/pairing_table.json`).

| Shape B x H x S x S x D | XLA v3 µs | FA2 µs | cuDNN (torch) µs | r_expert | r_fast | Kernels per call XLA / FA2 | Label |
|---|---|---|---|---|---|---|---|
| 1 x 32 x 2463 x 2463 x 128 | 2438.5 | 954.6 | 1021.9 | 2.55 | 2.55 | 3 / 1 | gap, readable |
| 3 x 8 x 233 x 233 x 128 | 49.8 | 47.5 | 21.1 | 1.05 | 2.36 | 3 / 2 | gap, unreadable |
| 4 x 6 x 2048 x 2048 x 128 | 1131.8 | 494.5 | 541.3 | 2.29 | 2.29 | 3 / 1 | gap, readable |
| 4 x 32 x 2871 x 2871 x 128 | 14260.2 | 4968.1 | 5191.5 | 2.87 | 2.87 | 3 / 1 | gap, readable |

Geometric means: r_fast 2.51, r_expert 2.05. The scaled kind (4 x 6 x 2048, scaled) passes the oracle on every side. The label does not depend on the cache state (warm ratios within 1% of cold).

**Reproduce:**

```
sbatch --export=ALL,FAMILIES=fam11,XLA_SNAP=v3,PAIR_OUT=$REPO/rounds/r03/pairing tacc/pair_families.slurm
```

**Expert evidence:** corpus units K0301 to K0333 (FlashAttention@cc7b69d4, corpus family A02); the module run is `csrc/flash_attn/src/flash_fwd_hdim128_fp16_sm80.cu`, the same template as the FA2 units (`inspect/fam11/expert.md` §1).

## 2. Mechanism, expert against XLA

- **Expert** (`inspect/fam11/expert.md` §2-5): one kernel, one CTA per (128-row query block, batch, head), looping over 64-row key blocks: S = Q·Kᵀ into f32 registers, online softmax (running row max and sum, the f32 output accumulator rescaled when the max rises), P converted to fp16 in registers and used at once for O += P·V, one division by the row sum at the end (`src/flash_fwd_kernel.h:387-445`, `src/softmax.h:137-166`). **No S x S tensor reaches global memory.** Split-KV plus a combine kernel when the query blocks cannot fill the GPU (S = 233).
- **XLA v3** (`inspect/fam11/xla.md` §2-5): three kernels, a Triton GEMM writing s (fp16, B·H·S²), a `__triton` softmax fusion reading s and writing p (fp16), a Triton GEMM reading p. Four S x S passes through device memory: 0.81 GB at S = 2048, 1.55 GB at 2463, 8.44 GB at 2871.
- **In one sentence:** XLA hands the scores and the probabilities between three kernels through device memory, where the expert keeps both in registers by making the softmax incremental over key blocks.
- **A second difference, at S not a multiple of 8** (2463, 2871, 233): S·2 bytes is not a multiple of 16, so every XLA kernel that touches s or p uses 2-byte accesses (128 scalar `st.global` per thread in GEMM s, scalar loads and stores in the softmax, 32 scalar `ld.global` instead of `cp.async` for p in GEMM o). GEMM o then runs at 57 to 62 TFLOP/s, against 120 at S = 2048. The expert's accesses run along D = 128 and are 16-byte vectors at every S.

## 3. First divergent phase and pass

**P2, HLO optimization: no pass recognises dot → softmax → dot**, so the subgraph reaches P3 as three separate computations; **P3, fusion**, then has no fusion kind that holds a dot, a row reduction and a dot (gap r01-g3 of round r01, same structure in the attention backward).

- XLA has the backend for the fused form: the cuDNN flash-attention custom call `__cudnn$fmhaSoftmax` (`xla/service/gpu/cublas_cudnn.h:221-222`), turned into a cuDNN graph by `BuildGraphForCustomCallToForwardFMHA` (`xla/backends/gpu/transforms/cudnn_custom_call_compiler.cc:106-207`) and compiled by `CuDnnCustomCallCompiler` (`xla/service/gpu/nvptx_compiler.cc:382`). Only a frontend that emits the custom call reaches it.
- An option of a former rewriter is reserved in the pinned proto (`reserved "xla_gpu_enable_cudnn_fmha"`, `xla/xla.proto:2114`). XLA's maintainers removed the pattern-matching rewriters on purpose: they "tend to be fairly brittle and lead to annoying performance cliffs as the compiler makes even slightly different decisions", and attention is to be dispatched to the custom call "at the framework level" (openxla/xla issue 23389). The frontend here is fixed (P0), so that route is closed to this experiment.
- The softmax tile (P4) is the cost model's first choice and is never measured (r01-g2, r01-g4): an additional, smaller effect (X3 below).

The divergence is not in P0: the frontend's module is the op-by-op composition every exporter of `scaled_dot_product_attention`'s math path produces (`make_modules.py --check-orig` rebuilds it byte for byte).

## 4. Discriminating experiments

All of them use v3 with the change against v3 (`inspect/experiments/`, job 3621871, node v330-021, `tacc/knob_experiments.slurm`); the exp side is never seeded with v3's autotune cache. **Every one passes the float64 oracle on all 5 workloads, normal and scaled.**

| Experiment | What it tests | 2463 | 233 | 2048 | 2871 | Geomean |
|---|---|---|---|---|---|---|
| **X1** cuDNN flash attention through XLA's existing custom call (edited module, `_cudnn`) | what a rewriter to `__cudnn$fmhaSoftmax` would give: no S x S tensor | **2.229** | **1.360** | **1.958** | **2.476** | **1.96** |
| X2 the softmax's division moved after the second product (edited module, `_defer`) | whether XLA then keeps p out of memory by fusing exp into GEMM o | 0.789 | 0.769 | 0.950 | 0.827 | 0.83 |
| X3 `xla_gpu_fusion_autotune_top_k_configs=8` (option) | a measured softmax tile (r01's T1) | 0.994 | 1.048 | 1.257 | 1.110 | 1.10 |

Speed-up = v3 time ÷ experiment time; ABBA halves, X1: (2.229, 2.226), (1.358, 1.360), (1.959, 1.957), (2.477, 2.476).

**X1, per kernel** (µs, `X1_cudnn_fmha/<shape>/t_cold_*_exp.csv`):

| Shape | q scale (`loop_multiply_fusion`) | cuDNN `…sdpa_sm80_flash_fprop_wmma_f16_knob_1_64x64x128_4x1x1…` | Total | ÷ FA2 | torch's cuDNN kernel |
|---|---|---|---|---|---|
| 2463 | 32.0 | 1057.0 | 1089.1 | 1.14 | 1021.9 (`knob_3`) |
| 233 | 7.1 | 29.7 | 36.7 | 0.77 | 21.1 (`knob_3`) |
| 2048 | 21.7 | 555.2 | 576.9 | 1.17 | 541.3 (`knob_3`) |
| 2871 | 137.4 | 5599.6 | 5737.0 | 1.15 | 5191.5 (`knob_3`) |

- The whole attention is one cuDNN kernel. The second kernel is the frontend's `q / f16(sqrt(D))`, which the edited module kept in front of the custom call (fmha_scale 1.0). A rewriter can fold that scalar into `fmha_scale`; without it the speed-ups would be, derived from the measured kernel times, 2.30, 1.68, 2.03 and 2.54 (geomean 2.11).
- XLA's cuDNN (9.28, `venvs/xla`) picks engine `knob_1` (256 threads); torch's cuDNN (9.10.2) picks `knob_3` (128 threads), 3% to 40% faster. XLA's compiler does not pass the config's `tuning_knobs` to cuDNN; the plan comes from cuDNN's heuristics inside `GetCudnnFlashAttentionOperationGraph` (no `knob`, `plan` or `algorithm` use in `cudnn_custom_call_compiler.cc`).
- **Numerics:** oracle error 0.17 to 0.33 of the bound (v3: 0.49 to 0.66). The scores stay in f32 (v3 rounds s to fp16) and the normalisation comes after P·V, as in FlashAttention-2.
- **Memory:** total buffer bytes 60 MiB against v3's 432 MiB at 2048, 96 against 818 MiB at 2463 (memory-usage reports of the compile records): the two S x S buffers are gone.
- **Compile time:** 6.5 to 7.1 s against v3's 8.8 to 9.7 s; 125.7 s for the first compile of the job (S = 233), the cold start of the job's first process with cuDNN (not established which part).
- **Work per thread / hardware safety:** the kernel is a cuDNN binary; there is no PTX of ours to read. Its correctness on the most adverse shapes was checked: the largest (2871, 2.1 GB per S x S tensor in v3), both odd lengths, the scaled kind. Bit-identical repeat runs are not yet established.

**X2 is negative, and it says why the cheaper route fails.** With the division deferred, XLA does not fuse the exponential into GEMM o's operand: it makes four kernels (2048: GEMM s 367.8, a `__triton` fusion writing e = f16(exp(s − max)) 330.8, the GEMM on e, now a cuBLAS `ampere_s16816gemm_fp16_128x256` with f32 output 221.3, and a fusion that reads s again, recomputes max and sum and divides 269.5 µs). s is read twice and e is written and read: more S x S traffic than v3. Keeping p out of memory needs the fused kernel, not an algebraic rewrite.

**X3 changes the softmax kernel only** (2048: 549.1 → 322.6 µs; 2871: 5316.6 → 3885.6; 2463: 704.7 → 701.2; 233: 16.9 → 14.9). The GEMM changes in X3 (2048: GEMM o becomes cuBLAS, 214.0 → 208.4) are autotuner choices of an unseeded compile. Same tuning opportunity as r01's T1, now on a second family.

## 5. Gaps

### r03-g1: attention runs as three kernels with two S x S tensors through device memory; the expert keeps them on chip (graph/fusion, readable)

- **Workloads:** all 5 training workloads (the scaled kind shares the 2048 program). With r01-g3 (fam20, attention forward and backward, 5 workloads) the same structure is now seen in **two families**.
- **Corpus units:** K0301 to K0333 (this round); K0141 to K0172 (r01).
- **First divergent phase:** P2 (no rewrite to the fused backend) and P3 (no fusion kind for dot-softmax-dot), §3.
- **Three explanations:**
  1. *The S x S traffic and the three-kernel split* (chosen). Evidence: X1 removes both and gains 1.96 to 2.48 x on the large shapes; at S = 2048 the traffic alone (GEMM s's extra 155 µs to write s, the softmax's 549 µs) is 62% of v3's time; GEMM o alone runs at 71% of the base-clock tensor peak, so the GEMMs' code is not the problem.
  2. *The softmax tile.* Falsified as the main cause: X3 recovers at most 1.26 x, all of it in the softmax kernel, and leaves the S x S traffic.
  3. *A better tensor-core schedule in the expert.* Falsified as the main cause: XLA's two GEMMs at S = 2048 take 583 µs together without the softmax, near FA2's whole 494.5 µs; FA2 runs at 104 to 109 TFLOP/s on both products, XLA's GEMM o at 120.
- **Counterexamples:**
  - *Must not fire, program identical:* fam20 (the backward contract): its softmax p has two users (dv's operand and ds), so a forward dot-softmax-dot rule cannot match. All 11 fam20 programs must stay identical to v3's.
  - *Must not fire, program identical:* the 12 models: every dot and softmax there is f32 (`before_optimizations.txt` of L3_32, L3_46, L3_29 and L3_45 compiled at v1: L3_32 has 6 f32 attention blocks over 2 tokens, L3_46 an f32 dot-softmax-dot); fam01 and fam17 have no softmax.
  - *Fires, benefit predicted to shrink:* small B·H·S, where launches dominate: at S = 233, X1 gives 1.36 x (1.68 derived with the scale folded), against 1.96 to 2.48 on the large shapes.
- **Proposed rung:** L3, a pass that rewrites a matched subgraph into XLA's existing cuDNN custom call (as `CudnnNormRewriter` does for layer norm, `nvptx_compiler.cc:305-311`); it adds no opcode, fusion kind or kernel. The alternative that follows the expert's mechanism in XLA's own code generator, a fused-attention Triton emitter, is L4/L5 (a new fusion kind and an emitter of online softmax); not emulable without building it.
- **Rule (for the L3 route):** on sm_80 and newer, a `dot` whose result, converted to f32, feeds a row softmax over its last dimension (reduce-max, subtract, exp, reduce-add, divide, nothing else), whose fp16 or bf16 result has a single user, a second `dot` contracting that dimension with the sequence dimension of a third operand; operands fp16 or bf16, rank 4 or batch-flattened rank 3, head dim ≤ 128 and a multiple of 8; no mask, bias or dropout in between → one `__cudnn$fmhaSoftmax` call, a scalar multiply or divide of q folded into `fmha_scale`.
- **Predicted changed:** the 5 fam11 training workloads; the round's 6 evaluation shapes of fam11 if their head dim is 128 (the contract's D is fixed at 128). **Predicted unchanged:** fam01, fam17, fam20 and the 12 models (identity check).
- **Experiment:** X1 (above), on the largest shape and both odd lengths, normal and scaled.
- **Risks:**
  - XLA's own maintainers removed rewriters of this kind as brittle; a matcher that misses a slightly different HLO form gives no gain (not a loss), and one that matches too much changes numerics (the rule's exact form and negative tests carry this).
  - The speed comes from a vendor kernel whose engine is chosen by cuDNN's heuristics (3% to 40% slower than torch's choice here); no XLA option chooses it.
  - Numerics change (f32 scores, normalisation after P·V); measured error is lower than v3's.
  - It does not change autotuning of the other kernels; cuDNN's plan is fixed by its heuristics at compile time.

### r03-g2: rows of S x S that are not 16-byte aligned make XLA's kernels use 2-byte accesses (codegen/emitter)

- **Workloads:** fam11 at S = 2463, 2871 and 233 (3 of 4 timed shapes).
- **Evidence:** `inspect/fam11/xla.md` §4-5 (PTX counts); GEMM o at 57 to 62 TFLOP/s against 120 at S = 2048.
- **Phase:** P5 code generation (Triton's vectorisation needs the contiguous dimension's byte stride to be a multiple of 16).
- **Attribution:** no proposal this round. Strategy A removes it for attention (no S x S tensor); for GEMMs in general it would need padding the contiguous dimension (a layout change with its own memory cost). No training workload of the suite outside fam11 has a misaligned contiguous dimension.

### r03-g3: the softmax tile is never measured (backend-selection/configuration)

Same as r01-g2: an existing option closes part of it (X3, geomean 1.10). Tuning opportunity T1 (`tuning_opportunities.md`); recorded, not patched.

### Unreadable: at S = 233, only cuDNN is fast

FlashAttention-2's split-KV path is as slow as XLA (47.5 against 49.8 µs; the combine kernel is 47% of it); cuDNN's single kernel takes 21.1 µs. Recorded; no mechanism claim. (X1 reaches 36.7 µs there with XLA's cuDNN choice.)

## 6. Proposed interventions

| Gap | Intervention | Status |
|---|---|---|
| r03-g1 | Strategy A: rewrite matched attention to XLA's existing cuDNN flash-attention call (L3) | **the user's choice** (`strategies.md`) |
| r03-g1 | Strategy B: a fused-attention Triton emitter (L4/L5) | the user's choice; not emulated |
| r03-g2 | none this round | recorded |
| r03-g3 | T1 again | tuning opportunity |

## 7. Not established

- Whether a rewriter's output equals the edited module's program (the rewriter would fold the scale; X1 kept it).
- Bit-identical repeat runs of the cuDNN kernel.
- The source of the 125.7 s first compile.
- How the evaluation shapes (sealed) behave.
