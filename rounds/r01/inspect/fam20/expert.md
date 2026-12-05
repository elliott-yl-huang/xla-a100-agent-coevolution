# fam20 (attention forward + backward, fp16): the expert side

Round r01, stage S2 (Inspect). Written 2026-11-25 from the pinned FlashAttention clone (`third_party/kernel_refs/flash-attention` at `cc7b69d4`, read-only) and the round's pairing records (`rounds/r01/pairing/`, job 3613526, node v330-024, `ncu --clock-control base`).

Citations are relative to `csrc/flash_attn/` of that clone. "Derived" marks arithmetic from a cited formula, not a number in the source. The source was read by a delegated read-only agent; I checked these lines myself: `src/flash_bwd_kernel.h:466-475, 536, 583-595, 635-636, 655-656, 666-679, 689-690`, `src/flash_bwd_preprocess_kernel.h:36-49`, `src/kernel_traits.h:29-34`, `src/softmax.h:76-89`, `flash_api.cpp:282-296`, `src/flash_fwd_launch_template.h:249-275`, `src/flash_bwd_launch_template.h:231-261`.

## 1. What was timed, and how it relates to the corpus

- The expert side `E1_fa2_fwdbwd` calls FlashAttention-2's own extension module, built out of tree for sm_80 (`inputs/expert_wrappers/build_fa2_sm80.sh`, module sha256 `9227d5ef…`): `fwd(...)` then `bwd(...)`, head dim 128, fp16, non-causal, no dropout (`tools/harness/references.py`, `fam20_fa2`).
- The contract's outputs are dq, dk and dv. FlashAttention's backward needs the forward's output and log-sum-exp, so the expert's time includes a forward pass that XLA's program does not need. The pairing compares the two as they are: this is the cost of the expert's way of computing the same three gradients.
- Corpus units of this family: K0141 to K0172 (32 units, corpus family A01, batch b02), all FlashAttention backward instantiations for sm_80. The instantiation the module runs here, `src/flash_bwd_hdim128_fp16_sm80.cu`, is in the inventory (class `sm80-native`) but is not one of the 32 selected units. It instantiates the same kernel template with the same traits as unit **K0147** (`src/flash_bwd_hdim128_bf16_sm80.cu`), with `half_t` in place of `bfloat16_t`. K0153 is the fp16 head-dim-128 instantiation of the FlashAttention-3 sm80 path, which this module does not contain.
- What varies across the 32 units: head dim (32, 64, 96, 128, 192, 256), element type (fp16, bf16), causal or not, softcap, FA2 or FA3 path. What never varies: the kernel template, the 16x8x16 MMA atom with f32 accumulation, online softmax, and that no sequence x sequence matrix reaches global memory.

Kernels per call and cold times (median of 20 calls, both ABBA halves):

| Shape B x H x S x S x D | Kernels | Forward | dot_do_o | dq_dk_dv | convert_dq | Total µs |
|---|---|---|---|---|---|---|
| 1x8x139x139x128 | 5 | 16.4 + 11.8 (split-KV + combine) | 10.3 | 46.8 | 9.9 | 95.3 |
| 3x16x199x199x128 | 4 | 35.2 | 14.8 | 62.1 | 13.7 | 125.7 |
| 2x8x571x571x128 | 5 | 55.4 + 32.6 (split-KV + combine) | 14.3 | 111.8 | 12.8 | 226.7 |
| 4x6x2048x2048x128 | 4 | 493.7 | 38.7 | 1349.6 | 35.6 | 1917.6 |

## 2. Work decomposition

- Forward traits `Flash_fwd_kernel_traits<128, 128, 64, 4, false, false, half_t>`: 128 query rows per CTA, 64 key rows per inner step, 4 warps (128 threads), Q not kept in registers. `src/kernel_traits.h:49-77`
- Backward traits `Flash_bwd_kernel_traits<128, 64, 128, 8, 2, 4, 2, false, false, half_t>`: 64 query rows per inner step, 128 key rows per CTA, 8 warps (256 threads), V in shared memory, Q double-buffered. `src/kernel_traits.h:161-184, 277-278`
- The same 8 warps are laid out differently for each product: S and dP use 2 warps along query rows x 4 along key columns; dK and dV use 4 x 2; dQ uses 2 x 4. `src/kernel_traits.h:190-208`
- Forward grid `(ceil(S_q / 128), B, H)`: one CTA owns one query block of one (batch, head) and loops over all key blocks. `src/flash_fwd_launch_template.h:63-64`; `src/flash_fwd_kernel.h:276, 387`
- Backward main kernel grid `(ceil(S_k / 128), B, H)`: one CTA owns one key block and loops over the query blocks (`Seq_parallel = true`). `src/flash_bwd_launch_template.h:74-85, 111, 124`; `src/flash_bwd_kernel.h:457, 826-837`
- `dot_do_o` and `convert_dq` use `(ceil(S_q / 64), B, H)`. `src/flash_bwd_launch_template.h:74-85`

## 3. Data staging

- Global to shared memory for Q, K, V and dO: `SM80_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>`, 16 bytes (8 fp16 values) per load. `src/kernel_traits.h:111-133, 292-311`; `src/flash_bwd_kernel.h:181-187`
- Shared memory layout: `Swizzle<3,3,3>` over an 8 x 64 row-major atom. Transposed operands (Vᵀ, Kᵀ, Qᵀ, dOᵀ, Pᵀ, dSᵀ) are layout views of the same bytes, so no transpose is ever copied. `src/kernel_traits.h:70-95, 210-257`
- Shared memory to registers: `SM75_U32x4_LDSM_N` for plain operands, `SM75_U16x8_LDSM_T` for transposed ones. `src/kernel_traits.h:39-41`
- Backward shared memory per CTA: sQ x 2, sdO, sK, sV, sdS, sP; derived 147,456 bytes (144 KiB), which is why the launch code asks for `max_smem_per_block >= 144 * 1024`. `src/flash_bwd_kernel.h:156-177`; `src/flash_bwd_launch_template.h:230-257`
- Pipelining: the next Q block is loaded with `cp.async` into the other sQ buffer while the current block's dS is computed; the next dO block is loaded while dQ is computed. `src/flash_bwd_kernel.h:577-595, 611-656`

## 4. Instruction choice

- Every product uses `SM80_16x8x16_F32F16F16F32_TN`: fp16 operands, f32 accumulators. `src/kernel_traits.h:29-34`
- The exponential is `exp2f(x * scale - max_scaled)` with the scale multiplied by log2(e) on the host; the source comment says this lets the compiler emit one fused multiply-add. `src/softmax.h:76-89`
- Row reductions across the threads of a row use warp shuffles (`__shfl_xor_sync`). `src/utils.h:111-131`

## 5. Softmax in the forward

- Online softmax: per-thread f32 running row maximum and row sum; when a later key block raises the maximum, the row sum and the f32 output accumulator are rescaled before the new block is added. `src/softmax.h:128-166`
- The unnormalised probabilities are converted to fp16 in registers and used at once as the left operand of P·V. They never enter shared or global memory. `src/flash_fwd_kernel.h:418, 436-437`
- The epilogue writes O (fp16) and the log-sum-exp per row (f32, `[B, H, S_q]`). `src/softmax.h:169-186`; `src/flash_fwd_kernel.h:482-502`

## 6. Backward, one 64 x 128 tile

1. S = Q·Kᵀ into f32 registers. `src/flash_bwd_kernel.h:466-475`
2. P overwrites S in the same registers, computed from the stored log-sum-exp: `scale_apply_exp2</*scale_max=*/false>(scores, lse, params.scale_softmax_log2)`. No maximum or sum pass in the backward. `src/flash_bwd_kernel.h:536`
3. dP = dO·Vᵀ into f32 registers. `src/flash_bwd_kernel.h:560-580`
4. dS = P x (dP - dP_sum[row]) in f32, overwriting dP: `return p * (!Is_dropout || p >= 0 ? dp - d : d);`. `src/flash_bwd_kernel.h:583-595`
5. dP_sum[row] = Σ_d dO·O was produced by the small kernel `flash_bwd_dot_do_o_kernel` (`dP_sum_cur += do_fp32(mi, ni) * o_fp32(mi, ni);`). It replaces the row sum Σ_j dP·P that the op-by-op formula needs, and needs only S x D data. `src/flash_bwd_preprocess_kernel.h:36-49`
6. P and dS are converted to fp16 and stored to shared memory (sP, sdS). `src/flash_bwd_kernel.h:548-555, 622-628`
7. Three more products, all with f32 accumulators: dV += Pᵀ·dO, dQ = dS·K, dK += dSᵀ·Q. `src/flash_bwd_kernel.h:635-636, 655-656, 689-690`

**P is computed once per tile and feeds both gradient paths** (dV directly, dQ and dK through dS). **No sequence x sequence matrix is written to global memory**: S and dP live only in registers, P and dS only as fp16 tiles in shared memory.

## 7. Accumulation of dQ, dK, dV

- dQ: each key-block CTA adds its f32 tile to a global f32 buffer `dq_accum` with one `atomicAdd` per element; `flash_bwd_convert_dq_kernel` then scales it and converts it to fp16. `src/flash_bwd_kernel.h:666-679`; `src/flash_bwd_preprocess_kernel.h:241-267`
- dK and dV stay in f32 register accumulators across the CTA's whole query loop and are written once as fp16. One CTA owns each key block, so nothing is combined across CTAs. `src/flash_bwd_kernel.h:736-793`
- The softmax scale is applied once at the end, to dK in the epilogue and to dQ in `convert_dq`. `src/flash_bwd_kernel.h:728-733`; `src/flash_bwd_preprocess_kernel.h:250`

## 8. Unaligned sizes and shape dependence at launch

- `Is_even_MN` is a template flag: sequence lengths that are multiples of the block sizes run a different instantiation from the others (derived: of the four training lengths only 2048 is even). `src/flash_bwd_launch_template.h:91-97`
- Unaligned: predicated row copies with zero fill, out-of-range rows get `lse = INFINITY`, and S is set to -inf for key columns beyond the sequence in the last key block. `src/flash_bwd_kernel.h:385-430, 497-508`; `src/mask.h:14-36`
- Forward split-KV: with no dropout the host picks `num_splits` from `(B·H·ceil(S_q/64), SM count, ceil(S_k/128))`; one split when the query blocks nearly fill the SMs (`batch_nheads_mblocks >= 0.8f * num_SMs`). Derived with 108 SMs: 1 split at 3x16x199 and 4x6x2048, 2 at 1x8x139, 3 at 2x8x571, which matches the kernels seen under ncu. `flash_api.cpp:282-337, 498-500`
- The backward has no such heuristic; only grids, `Is_even_MN` and buffer rounding depend on the shape. `src/flash_bwd_launch_template.h:74-97`
- On the A100 (compute capability 8.0) the forward takes the `128 x 64` traits (`is_sm8x` is false at minor version 0) and the backward takes the `64 x 128` traits (shared memory per block >= 144 KiB). `src/flash_fwd_launch_template.h:248-265`; `src/flash_bwd_launch_template.h:230-257`

## Not established

- CuTe and CUTLASS internals behind the atoms named above (the PTX of `cp_async_fence`, the swizzle) were not read; the statements rest on the atom names and FlashAttention's own comments.
- The order of elements inside a `dq_accum` block (a source TODO says the layouts differ). `src/flash_bwd_preprocess_kernel.h:102-103, 236-246`
