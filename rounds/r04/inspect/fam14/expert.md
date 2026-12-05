# fam14 (grouped GEMM fp16, per-group M): the expert side

Round r04, stage S2 (Inspect). Written 2026-11-29.

Sources:
- the CUTLASS clone on Lonestar6 (`$WORK/xla_a100/src/cutlass`, commit `e13f5cd4`, read only);
- the built library `expert_builds/cutlass_pairing/libcutlass_fam14.so` (sm_80; CUDA 12.8 `cuobjdump`);
- the wrapper `inputs/expert_wrappers/fam14/cutlass_fam14.cu`;
- `tools/harness/references.py`;
- the fam14 entry of the pairing table.

**No timing exists yet.** Conventions are as in `../fam04/expert.md`:
- "derived" means arithmetic from cited formulas;
- paths are relative to `include/cutlass/` unless they start with `examples/`;
- SASS counts are static;
- occupancy follows CUDA 12.8 `cuda_occupancy.h` (256-register warp allocation units, 4 sub-partitions, 1 KiB reserved shared memory per CTA, 164 KiB per SM).

Shape encoding: (N, K; M_1 … M_G).

## 1. What is timed

- **Expert side `E1_cutlass24`** (`references.py:151-184`). It runs example 24's grouped kernel with the example's configuration unchanged (`examples/24_gemm_grouped/gemm_grouped.cu:1512-1537`):
  - fp16 A, B and C, column-major, f32 accumulation;
  - `OpClassTensorOp`, `arch::Sm80`, tiles 128×128×32 / 64×64×32 / 16×8×16, 4 stages, alignment 8;
  - `GemmBatchedIdentityThreadblockSwizzle`, default scheduler `kDeviceOnly`;
  - `threadblock_count = Gemm::sufficient(problems, G)`, as at `gemm_grouped.cu:1239` (wrapper :15-21, :33).
- **Setup (untimed).** It builds the per-group problems (N, M_i, K), each column-major C_i^T = B_i^T A_i^T, and device arrays of pointers and leading dimensions (`references.py:156-173`):
  - A' = B_i with ld N;
  - B' = the A_i rows of A_cat with ld K;
  - D' = the C_i rows of C_cat with ld N.
- **Timed call** (`references.py:175-179`):
  - host side: `sufficient()` (cudaGetDevice, cudaDeviceGetAttribute, cudaFuncSetAttribute and cudaOccupancyMaxActiveBlocksPerMultiprocessor; `gemm/device/base_grouped.h:212-241, 288-345`), `can_implement`, workspace size (0 for kDeviceOnly; `gemm/kernel/grouped_problem_visitor.h:320-324`) and `initialize` (no precompute, but cudaFuncSetAttribute again; `base_grouped.h:350-389`);
  - then `run`: **one kernel launch for all G groups** (`base_grouped.h:415-449`).

  Whether this host work falls inside the measured interval depends on the pairing's timing method, which was not inspected here.
- **tuned_for.** The kernel is built with `cutlass::arch::Sm80` (wrapper :17), and the library holds only sm_80 SASS and PTX. The harness records `tuned_for="sm_80 family"`, `static_class="sm80-native"`, unit K0465 (`references.py:181-184`). The pairing table lists one sm80-native unit for this family.
- **Vendor sides** (timed, never inspected):
  - `V_cublas_per_group` makes G separate `torch.matmul(x, w, out=o)` calls into row slices of one output (`references.py:187-202`): G host calls and **at least G kernel launches**, that is 4, 2, 6 and 4 for the four shapes. The number of kernels per call (for example, a cuBLAS split-K reduction, or a GEMV path for M_i = 1) is not established.
  - `V_torch_grouped_mm` makes one `torch._grouped_mm` call with int32 cumulative row offsets (`references.py:205-211, 331-332`). Its kernel count is not established.
  - Naming mismatch: the pairing table calls the two references `V_cublas_loop` and `V_grouped_mm`.

## 2. The kernel as built: the caller's swap is undone inside

- **The internal transpose.** `LayoutC = ColumnMajor` sets `kInternalTranspose` (`gemm/kernel/default_gemm_grouped.h:198-248`). `MapArguments` then exchanges A and B and transposes all three layouts (`gemm/kernel/gemm_transpose_operands.h:91-111`). The only kernel in the library is therefore row-major inside: `GemmGrouped<MmaMultistage<GemmShape<128,128,32>, PredicatedTileAccessIterator<MatrixShape<128,32>, half_t, RowMajor, …>, … MatrixShape<32,128>, half_t, RowMajor …>, …, GroupScheduleMode 0 (kDeviceOnly), Transposed = true>` (from the mangled name).
- **The swap back on the device.** Each problem (N, M_i, K) becomes (M_i, N, K) (`gemm/kernel/gemm_grouped_problem_visitor.h:69-73`; `grouped_problem_visitor.h:161-165`). Pointers and strides are exchanged as well (`gemm/kernel/gemm_grouped.h:333-337`).
- **What the kernel computes.** C_i = A_i·B_i, row-major, with **CTA M = M_i**. The caller's swap and the internal one cancel. The tiny M_i lands on the 128-row M tile, not on a 128-wide N tile. Tile counts would be the same either way, because the tile is square.
- **Warps.** 2×2 warps of 64×64, 128 threads (`gemm_grouped.h:116`).

## 3. Scheduling

- **Persistent grid** of `(threadblock_count, 1, 1)` × 128 threads (`base_grouped.h:425-436`), where `sufficient()` = min(total tiles, SMs × max active CTAs per SM) (`base_grouped.h:288-345`; with G = 1 it returns the total tiles).
- **Max active CTAs per SM (derived)** = 2, by both limits:
  - Shared memory: the mainloop needs A 128 × (32·4) halves + B (32·4) × 128 halves = 65,536 B (`gemm/threadblock/mma_base.h:147-165`). It shares a union with the epilogue's 32 × 136 × 4 B = 17,408 B, plus an empty problem-visitor struct (`gemm_grouped.h:267-275`; `grouped_problem_visitor.h:214`), for ≈65.5 KB in total. Adding the 1 KiB reservation, 2 CTAs fit in 164 KiB and 3 do not.
  - Registers: 255 per thread, so 8 warps per SM, which is 2 CTAs of 4 warps.

  That gives 216 slots. The call computes this at run time through the occupancy API.
- **Tile visitation** (kDeviceOnly; `grouped_problem_visitor.h:115-152, 203-318`):
  - CTA b starts at linear tile b and strides by gridDim.x (`gemm_grouped.h:319, 446`).
  - To find a tile's problem, each warp loads up to 32 problem sizes, one per lane, and transposes each. The tile count per problem is ⌈m/128⌉·⌈n/128⌉ (`gemm_grouped_problem_visitor.h:61-80`).
  - The warp then takes a warp-wide inclusive prefix sum with `__shfl_up_sync`, and locates the problem with ballot/popc.
  - Within a problem, tile t maps to m-tile t / tiles_n and n-tile t % tiles_n, so N runs fastest (`gemm_grouped.h:327-330`).
  - There is no host precompute and no workspace. The swizzle template argument is only a typedef (`gemm_grouped.h:61, 71`).
- **Every r04 shape has fewer tiles than 216** (§4), so each CTA computes exactly one tile and the persistent loop body runs once per CTA (derived).
- **No balancing.** Every tile costs ⌈K/32⌉ mainloop iterations of full 128×128×32 MMA work, whatever its M_i.

## 4. Tiles per training shape and the tiny-M waste (derived)

| (N, K; M_i) | N tiles (cols in last) | M tiles per group | tiles = CTAs | of 216 slots | rows used in each group's last M tile | useful / computed | K iters (first tile k) |
|---|---|---|---|---|---|---|---|
| 528, 2000; 1, 2, 8, 36 | 5 (16) | 1, 1, 1, 1 | 20 (5 per group) | 0.09 | 1, 2, 8, 36 | 7.6% | 63 (16) |
| 752, 400; 2, 459 | 6 (112) | 1, 4 | 30 (6 + 24) | 0.14 | 2, 75 | 70.5% | 13 (16) |
| 1928, 728; 249, 60, 556, 52, 11, 3 | 16 (8) | 2, 1, 5, 1, 1, 1 | 176 (32+16+80+16+16+16) | 0.81 | 121, 60, 44, 52, 11, 3 | 62.2% | 23 (24) |
| 2120, 1000; 1, 5, 1, 25 | 17 (72) | 1, 1, 1, 1 | 68 (17 per group) | 0.31 | 1, 5, 1, 25 | 6.1% | 32 (8) |

"Useful / computed" is ΣM_i·N / (tiles·128·128). For example, 47·528 / (20·16384) = 0.076.

**Tiny M_i (from the code, not measured).**
- **The MMAs still run at full width.** For M_i = 1, rows 1-127 of the A tile are predicated off: zero-filled in the prologue, and stale shared memory in later stages that is never stored. Yet the warps issue the full 128×128×32 of MMA work per K tile: 4 warps × 64 HMMA.16816 = 256 per CTA (no row skipping anywhere in `gemm/threadblock/mma_multistage.h:496-610`). The warp row covering rows 64-127 computes only padding.
- **About 92-94% padding.** On (528, 2000; 1, 2, 8, 36) and (2120, 1000; 1, 5, 1, 25), 92 to 94% of the issued MMA work lands on padding rows (1 − 7.6% and 1 − 6.1%). Only 20 and 68 CTAs run on 108 SMs.
- **B is streamed once per M tile.** Each tile reads its K×128 slice of B_i once. Per group B_i is K·N·2 bytes: 2,112,000 B for (528, 2000) and 4,240,000 B for (2120, 1000). With M_i ≤ 128 there are no repeated B reads. For M_i > 128 (459, 249, 556) each slice is read ⌈M_i/128⌉ = 4, 2 and 5 times. Whether the repeats hit in L2 is not established.
- **Net effect.** On the two tiny-M shapes the expert is a GEMV-like weight stream running on a 128-row GEMM tile.

## 5. Data staging

- **Global → shared.**
  - Every access is a 16-byte `cp.async.cg` of 8 halves (`gemm/threadblock/default_mma.h:524-532`: Global for 128-bit accesses). Each thread issues 4 for A_i and 4 for B_i per stage.
  - The thread maps are `PitchLinearWarpRakedThreadMap<…, 128, …, 8>` (`gemm/threadblock/default_mma_core_sm80.h:1740-1756`, row/row tensor-op core :1670-1777).
  - SASS: `LDGSTS.E.BYPASS.LTC128B.128` × 32 = 8 per stage × 4 stages.
- **Pipeline.** The same multistage mainloop as fam04's (`mma_multistage.h`): 3 prologue stages with zero-fill (:363-445), then `cp_async_wait<2>` and `__syncthreads` per K tile (:486-491). There is no staged accumulation (`arch/mma.h:264-271` enables it only for the FastF32 operators).
- **Shared-memory layouts.** A is `RowMajorTensorOpMultiplicandCrosswise<16,32>` (K-contiguous) and B is `RowMajorTensorOpMultiplicandCongruous<16,64>` (N-contiguous) (`default_mma_core_sm80.h:1726-1733`; mangled name). Both are XOR-swizzled (`layout/tensor_op_multiplicand_sm75.h:185-188`), with no padding (:1773).
- **Shared → registers.** `ldmatrix.x4` for A (LDSM.16.M88.4 × 12) and `ldmatrix.x4.trans` for B (LDSM.16.MT88.4 × 12) (`arch/memory_sm75.h:132, 208`; `gemm/warp/mma_tensor_op_tile_iterator.h:85`).
- **Epilogue.** The f32 accumulators pass through shared memory with `TileIteratorTensorOpMixed` / `SharedLoadIteratorMixed` (f32, padding <0,8>, 2 fragments per iteration). `LinearCombination<half_t, 8>` converts with round to nearest (`FloatRoundStyle` value 2 in the name; `numeric_conversion.h:62-71`). Stores are 128-bit (8 halves) and predicated.

## 6. Instructions in the built kernel (static SASS)

| total | HMMA.16816.F32 | LDGSTS | LDSM M88.4 / MT88.4 | LDS.128 / STS.64 | STG.E.128 | F2FP.PACK_AB | SHFL.UP / .IDX | CALL.REL | regs |
|---|---|---|---|---|---|---|---|---|---|
| 2064 | 64 | 16 B (.cg) × 32 | 12 / 12 | 64 / 128 | 32 | 128 | 6 / 6 | 10 | 255 |

- **HMMA.** 64 = (64/16)·(64/8)·(32/16): one K-tile body per warp. The instruction is `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (`arch/mma_sm80.h:452`).
- **Epilogue instructions.** LDS.128, STS.64 and F2FP belong to the epilogue's shared-memory staging and f32→f16 packing; both the source-C and the no-source paths are emitted.
- **Scheduler instructions.** The SHFLs belong to the problem visitor's prefix sum and broadcasts.
- **Calls.** The CALL.REL, I2F.RP and F2I instructions look like an integer-division subroutine (tile index / grid.n), but they were not traced.
- **Spills.** None: `LOCAL:0`.

## 7. Reductions, remainders and alignment

- **Reduction.**
  - One CTA owns one 128×128 output tile and runs over the full K in f32 accumulators. There is no split-K.
  - The partial K tile is processed first (`transform/threadblock/predicated_tile_access_iterator.h:35-38, 189-220`): its depth is 16, 16, 24 and 8 for K = 2000, 400, 728 and 1000. Full 32-deep tiles follow in ascending k.
  - The summation order inside an m16n8k16 is not established.
  - Groups are fully independent: no reduction crosses groups.
- **Edges.**
  - Rows beyond M_i and columns beyond N in the last N tile (16, 112, 8 and 72 valid columns) are predicated per 8-half vector, on loads and on stores.
  - K beyond the end exists only in the zero-filled first tile.
- **Alignment.**
  - There is no runtime check: `GemmGrouped::can_implement` returns `kSuccess` unconditionally (`gemm_grouped.h:287-293`). Alignment 8 is a precondition on the caller (the contract's "N % 8 == 0 and K % 8 == 0").
  - For r04 (derived), all four shapes satisfy it.
  - Every per-group offset is a multiple of 16 bytes: offs_i·K·2 for A_cat with K·2 = 4000, 800, 1456 and 2000 B; offs_i·N·2 for C_cat with N·2 = 1056, 1504, 3856 and 4240 B; and i·K·N·2 for B.
  - A misaligned future shape would not be refused; it would fault.

## 8. Launch configuration and its dependence on shape

- **One launch per call for any G.**
  - Grid = total tiles while that is at most 216: 20, 30, 176 and 68 CTAs for the four shapes, with 128 threads per CTA and ≈64 KiB of dynamic shared memory.
  - When the tiles exceed 216, the grid caps at 216 and each CTA loops over several tiles.
- **Shape-independent tiles.** The tile shape and stage count never depend on the shape.
- **The vendor per-group side** needs G host calls and at least G launches (§1).

## 9. What XLA would have to do to match (mechanisms only)

1. **One kernel for all groups** with a device-side tile scheduler over ragged M:
   - per-group tile counts from (M_i, N), a prefix sum, then (group, m-tile, n-tile) from a linear tile index;
   - a persistent grid of min(tiles, 2 × 108), not one launch per group.
2. **Direct per-group addressing.** Use per-group base pointers into A_cat, B[G] and C_cat, with no padding, slicing or concatenation copies. M_i only bounds the row predicates.
3. **The tile machinery:**
   - a 128×128×32 CTA tile with 2×2 warps of 64×64;
   - `mma.sync` m16n8k16 f16→f32;
   - `ldmatrix` (`.trans` for the N-contiguous B);
   - XOR-swizzled shared memory and a 4-stage 16-byte `cp.async.cg` pipeline;
   - an f32→fp16 round-to-nearest epilogue with 128-bit predicated stores.
4. **On the tiny-M shapes the bar is low** (an observation from tile arithmetic, not a measurement). The expert spends 92 to 94% of its MMA work on padding rows and launches only 20 or 68 CTAs. An M tile sized to M_i (16 or 32 rows) or a weight-streaming GEMV-style path would issue far less work. Matching the expert needs only the single-launch grouped mechanism.
