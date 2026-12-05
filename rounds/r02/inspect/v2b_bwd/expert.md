# v2b_bwd_f16, v2b_bwd_bf16 — expert mechanisms (r02, S2 Inspect, expert side)

Shape = [B, Hq, Hkv, S, D, causal, softcap]; the workload is the forward recomputed from q, k, v plus the backward
(outputs dq, dk, dv; `tools/harness/workloads_v2.py` attn_bwd_compose). A100 = sm_80, 108 SMs, 164 KB opt-in shared
memory per block. Read-only sources, cited `file:line`, at flash-attention cc7b69d4 (`third_party/kernel_refs/flash-attention`):
F2lt `csrc/flash_attn/src/flash_bwd_launch_template.h`, F2k `csrc/flash_attn/src/flash_bwd_kernel.h`, F2tr `csrc/flash_attn/src/kernel_traits.h`;
F3lt `hopper/flash_bwd_launch_template.h`, F3ml `hopper/mainloop_bwd_sm80.hpp`, F3k `hopper/flash_bwd_kernel_sm80.h`.
Units of batch 2: FA2 `flash_bwd_hdim{32,64,96,128,192,256}_{fp16,bf16}[_causal]_sm80.cu` (K0144, K0147, K0149–K0152,
K0154, K0157, K0163, K0164, K0169) and FA3's sm80 path `hopper/instantiations/flash_bwd_hdim*_sm80.cu` (K0143, K0145,
K0146, K0153, K0161, K0165, K0168, K0171, K0172). Each instantiation file only selects one template; the units differ in
head size, dtype, causal and softcap, not in mechanism. The sides that run them are `E_fa2_fwdbwd` and `E_fa3_fwdbwd`
(the forward of the same library, then its backward).

## Kernels per call (pairing records, ncu)

- FA2: forward kernel, then `flash_bwd_dot_do_o_kernel` (D = rowsum(dO * O), clears the f32 dQ accumulator),
  `flash_bwd_dq_dk_dv_loop_seqk_parallel_kernel` (the backward proper), `flash_bwd_convert_dq_kernel` (dQ accumulator to
  dtype, times the scale) (F2lt:73-125): 4 kernels; 6 with grouped-query heads, where dK and dV are computed per query
  head and summed over the group afterwards.
- FA3 sm80: forward, preprocess, backward, postprocess (F3lt; F3k): 4-5 kernels; 8-9 with grouped-query heads.
- XLA v2: 7-12 kernels (rounds/r02/diagnosis.md §1).

## Checklist

**Work decomposition.** The backward kernel has one CTA per (key/value block n, batch, head): grid
(ceil(S/kBlockN), B, H) (F2lt:76-82). Each CTA keeps its K and V tile and walks the query blocks from the last to the
first (F2k:317-318, :457 `for (; m_block >= m_block_min; --m_block)`); causal CTAs stop at the diagonal block
(F2k:318 m_block_min), so masked tiles are never computed. Per (query block, key block) pair it does 5 GEMMs:
S = Q K^T (F2k:474), dP = dO V^T (F2k:577), dV += P^T dO (F2k:635), dQ_partial = dS K (F2k:655), dK += dS^T Q (F2k:689).
FA3 sm80: the same loop and GEMMs per n_block (F3ml:684-, gemm at F3ml:736, :777; dV at F3ml:822-829; dQ in
`do_mma_dQ` from F3ml:833).
Tiles (kBlockM x kBlockN, warps), chosen by head size at launch from the device's shared memory (F2lt:136-302):
hd 32: 128 x 128, 8 warps, V in registers when smem >= 104 KB (F2lt:147-154); hd 64: 128 x 128, 8 warps (F2lt:178-179,
>= 144 KB); hd 96: 64 x 128, 8 warps (F2lt:217-222); hd 128: 64 x 128, 8 warps (F2lt:247-248); hd 192: 64 x 64, 8 warps
(F2lt:276-277); hd 256: 64 x 64, 8 warps, no double buffering on the A100 (F2lt:298-299). FA3 sm80 (the `else` branches):
hd 64: 128 x 128 (F3lt:328), hd 96 and 128: 64 x 128 (F3lt:341, :358), hd 192: 64 x 80 (F3lt:371), hd 256: 64 x 64
(F3lt:385), 2 MMA warp groups (8 warps).

**Data staging.** Q and dO tiles of the current query block are streamed into shared memory with cp.async, double
buffered (F2k:367-372 `Double_buffer && m_block % 2 == 1`; FA3: kStages_dO, F3ml:691-718); K and V stay resident for the
whole loop; P and dS are written to shared memory (F2k:555, :627; F3ml:808-818) because the dV and dK GEMMs need them as
the transposed operand.

**Instructions.** `mma.sync m16n8k16`, 16-bit inputs, f32 accumulate, for all five GEMMs; three tiled MMAs with their
own warp layouts: TiledMmaSdP (F2tr:195-198), TiledMmadKV (F2tr:200-203), TiledMmadQ (F2tr:205-); `exp2f` with the
scale folded into the exponent (F2k:536 `scale_apply_exp2(scores, lse, params.scale_softmax_log2)`; F3ml:765).

**Reductions and accumulation.** The forward writes LSE per query row; the backward recomputes P = exp2(S * scale_log2 -
LSE) tile by tile (F2k:536; F3ml:765), so no [S, S] matrix is ever stored. D_i = rowsum(dO_i * O_i) is computed once
per query row before the loop (dot_do_o, F2lt:84-88), not from dP and P. dS = P * (dP - D) (F2k:584-593;
F3ml:791-802), times dtanh = 1 - tanh^2 under softcap (F2k:487-488, :592; F3ml:753-755, :802). dV and dK accumulate in
f32 registers across the query blocks; dQ is a sum over key blocks, so every CTA adds its partial dQ into an f32
global accumulator with `atomicAdd` (F2k:676-677, Seq_parallel) and a last kernel converts and scales it
(F2lt:120-124; FA3: dQaccum, F3ml:429-457, postprocess kernel). Deterministic mode instead gives each CTA its own
accumulator slice and sums them in the convert kernel (F2lt:78-81, :124).

**Layout transforms and fusion.** Everything between the GEMMs (softmax recompute, mask, softcap derivative, dS) is in
registers; P and dS cross shared memory only to be re-read as transposed MMA operands. Precision: S is never rounded to
the input dtype (it stays f32 from the GEMM to the exponent), P and dS are rounded to the input dtype before their
GEMMs (F2k:548-555, F3ml:808 `convert_type_out`).

**Remainders.** Even/uneven templates on S and on the head size (F2lt:93-94: Is_even_MN, Is_even_K; hd > 128 forces the
uneven template, F2lt:105). Causal masking applies only on the diagonal blocks (F2k:509-522).

**Launch configuration vs shape.** Tile from head size and the device's opt-in shared memory, read at run time
(F2lt:140-142 and every hdim branch); grid from S, B, H; deterministic mode bounds the grid to the SM count (F2lt:78-81).

## Mechanisms XLA would need to match
1. No [S, S] intermediate in memory: recompute P from per-row statistics inside the backward GEMM loop (F2k:474-536).
2. Skip the tiles that the causal mask removes entirely (F2k:317-318).
3. dV, dK accumulated on chip across query blocks; dQ summed over key blocks (atomics, or a separate pass).
4. Per-row D computed once (F2lt:84-88) instead of a second pass over the [S, S] gradient.
5. Head-size-specific tiles, 8 warps, m16n8k16, cp.async double buffering (F2lt:136-302).
