# v2_swiglu_bf16 — expert mechanisms (r01, S2 Inspect, expert side)

Shape = [M, N, K]: x [M,K], w0, w1 [N,K], b0, b1 [N] bf16 -> y [M,N] = silu(x @ w0^T + b0) * (x @ w1^T + b1), bf16 (RV2 `tools/harness/references_v2.py:329-330,356-361`). A100 sm_80, 108 SMs.
Aliases: CU = `third_party/kernel_refs/cutlass` (e13f5cd4); E45 = `CU/examples/45_dual_gemm/`; DK = `E45/kernel/dual_gemm.h`; DMM = `E45/threadblock/dual_mma_multistage.h`; DMB = `E45/threadblock/dual_mma_base.h`; DE = `E45/threadblock/dual_epilogue.h`; LSM = `E45/thread/left_silu_and_mul.h`; ACT = `CU/include/cutlass/epilogue/thread/activation.h`; WR45 = `inputs/expert_wrappers/v2/cutlass45_swiglu.cu`.

## Unit and the kernel that runs

| unit | training shapes | side | kernel that runs (template configuration from WR45:24-31) | CTA tile, warps, stages; grid | splits | flags |
|---|---|---|---|---|---|---|
| K0288 | [4096,4096,8192] (normal, scaled); [2048,11008,4096] (normal) | E_cutlass45 | one launch of `cutlass::Kernel<DualGemmKernel>` (E45/device/dual_gemm.h:451-467) for `DualGemm<bf16 RowMajor A, bf16 ColumnMajor B0, ColumnMajor B1, bf16 RowMajor C/D, float acc, OpClassTensorOp, Sm80, 128x64x32, warp 64x32x32, mma 16x8x16, Op0=Op1=LinearCombination<bf16,8,float,float,NoBetaScaling>, Op2=LeftSiLUAndMul<bf16,8,bf16,float>, GemmIdentityThreadblockSwizzle<1>, 3 stages, StoreD0=false, StoreD1=false, SplitKSerial=false>` | 128x64 per CTA, 4 warps (2x2 warps of 64x32), 3-stage cp.async; grid (M/128, N/64) = (32,64) = 2048 CTAs and (16,172) = 2752 CTAs; K loop 8192/32 = 256 and 4096/32 = 128 steps | none (no split-K) | bias on both GEMMs; only D2 stored |

Configuration provenance: the example's `run_fused_gemm_f16_sm80_shmem` (E45/dual_gemm.cu:213-244: 128x64x32 / 64x32x32 / 16x8x16, swizzle<1>), kStages = 3, kSplitKSerial = false, kUseBias = true (E45/dual_gemm.cu:69-71); the wrapper takes the example's bf16 element types with float accumulation (the `#if 0` branch, E45/dual_gemm.cu:75-80; the default branch accumulates in half_t, :82-86) and turns off the D0/D1 stores (the documented option at E45/dual_gemm.cu:218). (WR45's header quotes these as :67-77; at e13f5cd4 they are :69-80.)

## Checklist
**Work decomposition.** Identity rasterization: `GemmIdentityThreadblockSwizzle<1>` gives log_tile 0, grid (tiles_m, tiles_n, 1) (CU `include/cutlass/gemm/threadblock/threadblock_swizzle.h:110-128`). Each CTA owns the same 128x64 output tile of **both** GEMMs and keeps two fp32 accumulator fragments, `accum0` and `accum1` (DK:376-390); 4 warps each own 64x32 of both.
**Data staging.** Shared memory holds one A buffer and two B buffers per stage: A (128 x 32*kStages), B0 and B1 (32*kStages x 64) (DMB:127-149) = 3 x (4096 + 2 x 2048) x 2 B = 48 KB before any policy padding. Each k-step issues 16-byte `cp.async` for the A tile once and for B0 and B1 (DMM:235-334; prologue DMM:363-458), waits with `cp_async_wait<kStages-2>` (DMM:530-532). Warp level: A, B0, B1 fragments are double-buffered in registers (`warp_loaded_frag_*[2]`, DMM:536-541); the **same A fragment** feeds `warp_mma0` (with B0) and `warp_mma1` (with B1) (DMM:546-567,599-640). smem->register loads use ldmatrix (CU `include/cutlass/arch/memory_sm75.h:132`).
**Instructions.** `mma.sync m16n8k16` bf16 x bf16 -> f32 (CU `include/cutlass/arch/mma_sm80.h:385`); epilogue sigmoid as `1/(1+expf(-x))` (ACT:408-418; `fast_exp(float)` = `expf`, CU `include/cutlass/fast_math.h:877-879`; tanh form only with `CUTLASS_USE_TANH_FOR_SIGMOID`, ACT:413-414).
**Reductions.** K reduced inside each CTA in fp32 (no split-K, no atomics); two independent accumulations share the operand traffic of A.
**Layout transforms and fusion.** Epilogue (DE): both accumulator tiles go through smem (DE:277-306), then per 8-element vector: `D0 = bf16(acc0 + b0)`, `D1 = bf16(acc1 + b1)` (LinearCombination with NoBetaScaling: alpha*acc + C, where C is the bias read through a zero row stride, WR45:45-50) and `D2 = LeftSiLUAndMul(D0, D1)` = bf16(silu(float(D0)) * float(D1)) (DE:404-414; LSM:111-128). Note the expert rounds both GEMM outputs to bf16 before the SiLU-product. Only D2 is written (`kStoreD0`/`kStoreD1` false; DE:331-342): neither [M,N] intermediate reaches memory.
**Remainders.** Predicated tile iterators guard M/N/K edges (DK:342-362 iterator extents); `can_implement` requires the 8-element (128-bit) alignment (WR45:61). Both training shapes are multiples of the 128x64x32 tile.
**Launch config vs shape.** Fixed tile and stages; only the grid scales with M and N; workspace only for serial split-K (unused) (WR45:55-60).

## Mechanisms XLA would need to match
1. Fuse the two GEMMs that read the same activation x into one kernel: per k-step load the x tile once (global->smem and smem->registers) and issue MMAs against both weight tiles into two accumulators (DMB:145-149; DMM:599-640).
2. Fuse bias + SiLU(gate) * up into that kernel's epilogue so the two [M,N] GEMM outputs are never written (DE:404-414; DE:331-342).
3. Ampere tensor-core mainloop: 128x64x32 CTA tile, 2x2 warps of 64x32, 3-stage 16-byte cp.async pipeline, ldmatrix, m16n8k16 bf16 with fp32 accumulation (WR45:27-31).
