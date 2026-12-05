# v2_gather_gemm_f16 — expert mechanisms (r01, S2 Inspect, expert side)

Shape = [N, K, M, I]: x [N,K] fp16, w [K,M] fp16, c [N,M] f32, idx [I] int32 (unique rows) -> d [N,M] f32 with d[idx] = x[idx] @ w + c[idx] and every other row 0 (`tools/harness/references_v2.py:339-341,369-372`; WR36:7-10). A100 sm_80, 108 SMs.
Aliases: CU = `third_party/kernel_refs/cutlass` (e13f5cd4); E36 = `CU/examples/36_gather_scatter_fusion/gather_scatter_fusion.cu`; GU = `CU/include/cutlass/gemm/device/gemm_universal.h`; GUK = `CU/include/cutlass/gemm/kernel/gemm_universal.h`; DM = `CU/include/cutlass/gemm/threadblock/default_mma.h`; PTAI = `CU/include/cutlass/transform/threadblock/predicated_tile_access_iterator.h`; PTI = `CU/include/cutlass/epilogue/threadblock/predicated_tile_iterator.h`; MMS = `CU/include/cutlass/gemm/threadblock/mma_multistage.h`; WR36 = `inputs/expert_wrappers/v2/cutlass36_gather_gemm.cu`.

## Unit and the kernel that runs

| unit | training shapes | side | kernel that runs (template configuration WR36:15-21) | CTA tile, warps, stages; grid | splits | flags |
|---|---|---|---|---|---|---|
| K0578 | [8192,4096,4096,2048] (normal, scaled); [16384,2048,5632,4096] (normal) | E_cutlass36 | `cudaMemsetAsync(d, 0)` then one `GemmUniversal<half ColumnMajor A, half ColumnMajor B, float ColumnMajor C/D, float acc, OpClassTensorOp, Sm80, 128x128x32, warp 64x64x32, mma 16x8x16, LinearCombination<float,4,float,float>, GemmIdentityThreadblockSwizzle<>, 5 stages, align 8/8, GatherA=false, GatherB=true, ScatterD=true>` launch (WR36:29-47) = the example's `Gemm` (E36:239-262), alpha = beta = 1 (E36:334-335) | 128x128, 4 warps (2x2 of 64x64), 5-stage cp.async; kernel problem (I, M, K) (see mapping) -> grid (I/128, M/128) = (16,32) = 512 and (32,44) = 1408 CTAs; K loop 4096/32 = 128 and 2048/32 = 64 steps | none | gather rows of x and c, scatter rows of d, by the same idx |

Mapping: the wrapper passes the column-major problem (M, I, K) with A = w (M x K), B = x (K x N), C = c, D = d (M x N), gather-B and scatter-D indices = idx (WR36:30-37; as the example, E36:342-361). For a column-major C/D the device class runs the transposed row-major problem and swaps the gather flags (GU:347-349; GUK:236-241: swaps M/N, ptr_A/ptr_B and the gather index pointers). So in the kernel: A = x [N,K] row-major gathered by rows (kernel M = I selected rows), B = w [K,M], D = d [N,M] row-major scattered by rows; every gathered/scattered row is contiguous, which keeps the 8-element (16-byte) accesses (E36:51-53).

## Checklist
**Work decomposition.** One CTA per 128 gathered rows x 128 output columns; identity rasterization (`GemmIdentityThreadblockSwizzle<>`, N = 1: no swizzle). 4 warps of 64x64. K fully reduced in each CTA (split_k_slices = 1, WR36:32).
**Data staging (gather fused into the A loader).** The A operand iterator is `PredicatedTileAccessIterator<..., Gather=true>` (DM:543-546). For each 16-byte access it takes the access's strided coordinate (the row within the tile), replaces it with `indices[row]`, and computes the address `indices[row]*stride + column` (PTAI:563-581; indices member PTAI:408-414); the access is a 16-byte `cp.async.cg` straight from that row of x into smem (DM:524-532; MMS:311,346). 5-stage pipeline, `cp_async_wait<kStages-2>` (MMS:489); ldmatrix to registers (CU `include/cutlass/arch/memory_sm75.h:132`).
**Instructions.** `mma.sync m16n8k16` f16 -> f32 (CU `include/cutlass/arch/mma_sm80.h:452`); epilogue `alpha*acc + beta*c` in fp32 (LinearCombination<float,4>).
**Reductions.** K reduced in fp32 inside the CTA; no split-K, no atomics.
**Layout transforms and fusion (scatter fused into the epilogue).** With ScatterD, the epilogue's tile iterator computes each row's address as `indices[row_offset + thread_start_row] * stride` both when it loads the source C (PTI:336-340) and when it stores D (PTI:414-418); beta = 1, so c[idx] is read through the same indices. 128-bit stores of 4 floats. Neither x[idx] nor the [I,M] product is materialized, and there is no separate index_copy.
**Remainders.** Predicated iterators (`valid()` returns nullptr for masked accesses, PTAI:567-571); indices are not range-checked (E36:59-60). The rows of d not in idx are produced by the memset, not by the kernel (WR36:8-10,29).
**Launch config vs shape.** Fixed tile and stages; grid from (I, M); both training shapes are multiples of 128 (I = 2048/4096, M = 4096/5632) and of 32 in K.

## Mechanisms XLA would need to match
1. Gather fused into the GEMM operand load: index lookup per 16-byte access and async copy from the selected row, with no x[idx] temporary (PTAI:563-581; DM:543-546).
2. Scatter (and the matching gather of the bias/source c) fused into the epilogue addressing, with no [I,M] temporary and no scatter kernel (PTI:336-340,414-418).
3. Ampere tensor-core GEMM (128x128x32, 2x2 warps of 64x64, 5-stage cp.async, fp32 accumulate and fp32 output) (WR36:15-21).
4. A zero fill of the untouched output rows (the expert does it as a memset inside the timed call, WR36:29).
