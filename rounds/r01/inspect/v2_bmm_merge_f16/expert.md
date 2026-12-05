# v2_bmm_merge_f16 — expert mechanisms (r01, S2 Inspect, expert side)

Shape = [Bt, H, M, N, K]: a [Bt*H, M, K], b [Bt*H, K, N] fp16 -> d [Bt, M, H, N] fp16 = (a @ b) viewed [Bt,H,M,N] and permuted [0,2,1,3] (the attention "merge heads" step; `tools/harness/references_v2.py:344-353,365-368`). A100 sm_80, 108 SMs.
Aliases: CU = `third_party/kernel_refs/cutlass` (e13f5cd4); E39 = `CU/examples/39_gemm_permute/gemm_permute.cu`; PERM = `CU/include/cutlass/layout/permute.h`; PTI = `CU/include/cutlass/epilogue/threadblock/predicated_tile_iterator.h`; GUK = `CU/include/cutlass/gemm/kernel/gemm_universal.h`; SWZ = `CU/include/cutlass/gemm/threadblock/threadblock_swizzle.h`; MMS = `CU/include/cutlass/gemm/threadblock/mma_multistage.h`; WR39 = `inputs/expert_wrappers/v2/cutlass39_bmm_merge.cu`.

## Unit and the kernel that runs

| unit | training shapes | side | kernel that runs (template configuration WR39:20-30) | CTA tile, warps, stages; grid | splits | flags |
|---|---|---|---|---|---|---|
| K0889 | [8,12,384,64,384] (normal, scaled); [16,12,1024,64,1024] (normal) | E_cutlass39 | `GemmUniversal<half RowMajor A, half RowMajor B, half RowMajor C/D, float acc, OpClassTensorOp, Sm80, 128x128x32, warp 64x64x32, mma 16x8x16, LinearCombination<half,8,float,float>, GemmIdentityThreadblockSwizzle<8>, 4 stages, align 8/8, no gather/scatter, PermuteDLayout = Tensor4DPermuteBMM0213RowMajor<12>>` in `kBatched` mode, batch_count = Bt*12, D batch stride 0 (WR39:37-48) = the example's `TTTGemmBatchedPermuteD` (E39:774-806,1091-1095; D1 = 12, E39:106) | 128x128, 4 warps (2x2 of 64x64), 4-stage cp.async; per batch (M/128, ceil(N/128)) = (3,1) and (8,1) tiles, swizzle log_tile = 0 because N has one tile (SWZ:110-128) -> grid (3,1,96) = 288 and (8,1,192) = 1536 CTAs; K loop 12 / 32 steps | none | H must be 12 (compile-time D1; WR39:17,36); alpha 1, beta 0 |

## Checklist
**Work decomposition.** One CTA per (128-row tile of M, the single 128-column tile of N, batch = b*12 + h); the batch index is the grid z / tile offset k and selects A and B by batch stride (GUK:505-507). N = 64 fills only half of the 128-wide CTA tile: with 2x2 warps of 64x64, the warps of the second column half see only out-of-range columns; their B tiles are zero-filled by predicated `cp_async_zfill` (MMS:311,346) and their outputs are not stored, but their MMAs are still issued (derived from the configuration; no early exit for an all-OOB warp tile in MMS).
**Data staging.** 16-byte `cp.async` global->smem (128-bit accesses, so `cp.async.cg`: CU `include/cutlass/gemm/threadblock/default_mma.h:524-532`), 4 stages, `cp_async_wait<kStages-2>` (MMS:489); ldmatrix to registers (CU `include/cutlass/arch/memory_sm75.h:132`).
**Instructions.** `mma.sync m16n8k16` f16 -> f32 (CU `include/cutlass/arch/mma_sm80.h:452`).
**Reductions.** K reduced in fp32 inside the CTA (K = 384 or 1024; no split-K).
**Layout transforms and fusion (the point of this kernel).** The head-merge permutation is folded into the epilogue's store addresses: with PermuteD, the output iterator computes every vector's address as `permute_layout_(col, row)` (PTI:426-436; set up at PTI:257) and `Tensor4DPermuteBMM0213RowMajor<12>` maps element (row k, col l) of batch `blockIdx.z` = i*12 + j to `i*batch_stride + k*stride + (l + j*N)` with `stride = ldd*12`, `batch_stride = M*stride` (PERM:300-331). So each 64-element output row goes straight to d[i, k, j, :] (8-element vector stores, AlignmentC 8); no [Bt,H,M,N] intermediate and no transpose kernel. Since beta = 0 the epilogue does not read C (`is_source_needed()` false, CU `include/cutlass/epilogue/thread/linear_combination.h:429-430`; CU `include/cutlass/epilogue/threadblock/epilogue.h:343,403,423`).
**Remainders.** Predicated A/B tile iterators and output guards handle M, N, K edges; both training shapes have M and K multiples of 128/32 and N = 64 (the half-tile case above).
**Launch config vs shape.** Fixed tile/stages; grid (ceil(M/128)*2^log_tile, ceil(ceil(N/128)/2^log_tile), Bt*12) with log_tile from the N tile count (SWZ:110-128); the permutation constant 12 is baked into the template (WR39:17).

## Mechanisms XLA would need to match
1. Fold the output transpose/reshape [Bt,H,M,N] -> [Bt,M,H,N] into the batched GEMM's epilogue store addressing (per-batch head offset j*N, row stride N*H) instead of a separate transpose (PERM:316-331; PTI:426-436).
2. A batched tensor-core GEMM (128x128x32, 4 stages, fp32 accumulation) with the batch on grid z (GUK:505-507).

Note (not a mechanism to match): at N = 64 the expert's 128-wide N tile issues MMAs for a half tile of out-of-range columns (see Work decomposition), so its tensor-core work is about 2x the useful work on both training shapes.
