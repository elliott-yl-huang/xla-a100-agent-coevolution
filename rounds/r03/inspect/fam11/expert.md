# fam11 (attention prefill forward, fp16): the expert side

Round r03, stage S2 (Inspect). Written 2026-11-29 from the pinned FlashAttention clone (`third_party/kernel_refs/flash-attention` at `cc7b69d4`, read-only) and the round's pairing records (`rounds/r03/pairing/`, job 3621436, `ncu --clock-control base`, cold caches, median of 20 calls over both ABBA halves).

Citations are relative to `csrc/flash_attn/` of that clone. "Derived" marks arithmetic from a cited formula, not a number in the source. The forward kernel's traits, staging and online softmax were read in round r01 (`rounds/r01/inspect/fam20/expert.md` §2–5); this file repeats what fam11 needs and adds the forward's launch logic, which r01 did not need in detail.

## 1. What was timed, and how it relates to the corpus

- The expert side `E1_fa2_fwd` calls FlashAttention-2's own extension module, built out of tree for sm_80 (`inputs/expert_wrappers/build_fa2_sm80.sh`): `fwd(q, k, v, None, None, 0.0, 1/sqrt(D), False, -1, -1, 0.0, False, None)`, head dim 128, fp16, non-causal, no dropout, inputs as [B, S, H, D] views of the contract's [B, H, S, D] tensors (`tools/harness/references.py`, `fam11_fa2`).
- Corpus units of this family: **K0301 to K0333** (33 units, corpus family A02, batch b04), FlashAttention forward instantiations for sm_80: 7 in `csrc/flash_attn/src/` (FA2) and 26 in `hopper/instantiations/` (FA3's sm80 path). The instantiation the module runs, `src/flash_fwd_hdim128_fp16_sm80.cu`, is in the inventory (class `sm80-native`) but not among the 33. It instantiates the same template (`run_mha_fwd_hdim128`, `src/flash_fwd_launch_template.h:249`) as the FA2 units, which differ from it in head dim (32, 64, 192, 256), element type and the causal flag.
- What varies across the 33 units: head dim (32 to 256), fp16 or bf16, causal, softcap, paged KV, split-KV. What never varies: one kernel per (query block, batch, head), the 16x8x16 MMA atom with f32 accumulation, online softmax, and no sequence x sequence tensor in global memory.

Kernels per call and cold times:

| Shape B x H x S x S x D | Kernels | Kernel and grid | µs |
|---|---|---|---|
| 1x32x2463x2463x128 | 1 | `flash_fwd_kernel<Flash_fwd_kernel_traits<128,128,64,4,…>>`, grid (20, 1, 32) | 954.6 |
| 3x8x233x233x128 | 2 | `flash_fwd_splitkv_kernel<…<128,64,128,4,…>>` (4, 2, 24): 25.0; `flash_fwd_splitkv_combine_kernel` (1398): 22.5 | 47.5 |
| 4x6x2048x2048x128 | 1 | `flash_fwd_kernel<…<128,128,64,4,…>>`, grid (16, 4, 6) | 494.5 |
| 4x32x2871x2871x128 | 1 | `flash_fwd_kernel<…<128,128,64,4,…>>`, grid (23, 4, 32) | 4968.1 |

(`rounds/r03/pairing/runs/fam11__<shape>__normal/cold_{a,b}_E1_fa2_fwd.csv`.) The torch backend `V_sdpa_flash` runs the same kernels 2 to 4% slower (its wrapper adds a copy); `V_sdpa_cudnn` runs one cuDNN kernel, `cudnn_generated_fort_native_sdpa_sm80_flash_fprop_wmma_f16_…`, 3 to 9% slower than FA2 on the three large shapes and 2.25 x faster at S = 233 (21.1 µs).

## 2. Work decomposition and launch

- On the A100 (compute capability 8.0, so `is_sm8x` is false) a non-causal hdim-128 forward without dropout takes `Flash_fwd_kernel_traits<128, 128, 64, 4, false, false, T>`: 128 query rows per CTA, 64 key rows per inner step, 4 warps (128 threads). The source comment: "1st ones are good for H100, A100". `src/flash_fwd_launch_template.h:249-276`
- Grid `(ceil(S_q / 128), B, H)`: one CTA owns one query block of one (batch, head) and loops over all key blocks, last block first. `src/flash_fwd_launch_template.h:64`; `src/flash_fwd_kernel.h:93, 276, 387`
- Shared memory per CTA: Q (128 x 128) and K, V (64 x 128 each), fp16: derived 32 + 32 = 64 KiB (`kSmemSize = kSmemQSize + kSmemKVSize`, `src/kernel_traits.h:107-109`). Two CTAs fit in the A100's 164 KiB per SM (derived), which matches the `num_sm * 2` below.
- **Split-KV for small grids.** With no dropout, `set_params_splitkv` computes `num_splits = num_splits_heuristic(B·H·ceil(S_q/64), 2·num_SMs, ceil(S_k/128), 128)` (`flash_api.cpp:318-337`). The heuristic returns 1 when the query blocks fill 80% of the CTA slots, and otherwise the smallest split count whose wave efficiency is within 85% of the best (`flash_api.cpp:282-316`). Derived with 108 SMs (216 slots): 3x8x233 has 96 query blocks of 64, so 2 splits (efficiency 0.44 for 1, 0.89 for 2); the other three shapes have 768 to 5,760 blocks and take 1 split. That matches the kernels in the table.
- The split path uses `kBlockM = 64` and `kBlockN = 128` for head dim 128 (`src/flash_fwd_launch_template.h:182-186`), writes per-split f32 partial outputs and log-sum-exp (`flash_api.cpp:338-341`), and a combine kernel with 4 query rows per CTA merges them (`src/flash_fwd_launch_template.h:140-143`: grid `ceil(B·H·S_q / 4)` = 1398 at 3x8x233). At this shape the combine kernel takes 47% of the expert's time.

## 3. Data staging

- Global to shared memory: `cp.async` of 16 bytes (8 fp16 values) per load for Q, K and V (r01 `expert.md` §3; `src/kernel_traits.h:111-133`). The next K block is loaded while the current block's softmax is computed, and the next V block while P·V runs (`src/flash_fwd_kernel.h:343-349, 390-394`).
- Shared memory layout: `Swizzle<3,3,3>` over an 8 x 64 atom; Vᵀ is a layout view of V's bytes, so no transpose is copied. `src/kernel_traits.h:60-100`
- Accesses along the head dim are always full 16-byte vectors: D = 128 is a multiple of 8, and a sequence length that is not a multiple of the block is handled by predicated row copies and a -inf mask on the last key block (`Is_even_MN`, `src/flash_fwd_launch_template.h:66`; `src/flash_fwd_kernel.h:337-339`). Row length S never sets the vector width.

## 4. Instruction choice

- Both products use `SM80_16x8x16_F32F16F16F32_TN` (fp16 operands, f32 accumulators) through `ldmatrix`. `src/kernel_traits.h:29-41`
- The exponential is `exp2f(x · scale·log2(e) − max·scale·log2(e))`, one FMA and one `ex2` per score. `src/softmax.h:76-89`
- Row max and row sum within a row's 4 threads use warp shuffles; the sum's cross-thread reduction is deferred to the epilogue. `src/softmax.h:159-162`; `src/utils.h:111-131`

## 5. The fused computation, per CTA

For each key block (`src/flash_fwd_kernel.h:387-438`):
1. S = Q·Kᵀ into f32 registers (`flash::gemm`, :396-399); scale not yet applied.
2. Online softmax (`softmax_rescale_o`, `src/softmax.h:137-166`): the new row maximum; the running sum and the f32 output accumulator are rescaled by `exp2((m_old − m_new)·scale·log2 e)`; the scores become unnormalised probabilities `exp2(s·scale·log2 e − m·scale·log2 e)`.
3. P is converted to fp16 in registers (`convert_type`, :418) and used at once as the A operand of O += P·V (`gemm_rs`, :437). P never enters shared or global memory.

Epilogue: O is divided by the row sum and converted to fp16 (`normalize_softmax_lse`, :442-445); the log-sum-exp is written for the backward.

**Global memory traffic** (derived): Q, K, V and O, plus K and V re-read once per query block (from L2 for most of them). **No S x S tensor is written or read.** The probabilities are rounded to fp16 *before* the normalisation, and the normalisation is one division per output element at the end.

## 6. What matters for XLA

- The mechanism is one kernel holding both products and the softmax between them, with the softmax made incremental (running max and sum, rescaling of the accumulator) so that the key dimension can be tiled. A plain row softmax cannot sit between two tiled products without that rewrite.
- The fp16 rounding of P before normalisation, and the f32 scores (never rounded to fp16), are part of the expert's numerics. The contract's oracle bound is met by it at 0.09 to 0.10 of the bound on every training shape (`rounds/r03/pairing/records/`).
- Shape dependence: one fixed tile configuration for every training shape; split-KV only when the query blocks cannot fill the GPU. At 3x8x233 the expert is weak (`expert_weak`: cuDNN 2.25 x faster), so that shape's gap is labelled unreadable.

## Not established

- CuTe internals behind the copy and MMA atoms (as in r01).
- The FA3 sm80 path (`hopper/`, 26 of the 33 units) was not read; it is the same algorithm in a different code base.
