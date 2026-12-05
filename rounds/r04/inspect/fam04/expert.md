# fam04 (GEMM, f32 accuracy): the expert side

Round r04, stage S2 (Inspect). Written 2026-11-29. Sources: the CUTLASS clone on Lonestar6 (`$WORK/xla_a100/src/cutlass`, commit `e13f5cd4`, read only), the built library `expert_builds/cutlass_pairing/libcutlass_fam04.so` (sm_80; CUDA 12.8 `cuobjdump --dump-resource-usage` and `-sass`), the wrapper `inputs/expert_wrappers/fam04/cutlass_fam04.cu` and `tools/harness/references.py`. **No timing exists yet** (the pairing jobs are queued). Nothing below is a measured time or a measured error.

Conventions. "Derived" means arithmetic from the cited formulas and the resource dump. CUTLASS paths are relative to `include/cutlass/` unless they start with `cute/` (`include/cute/`), `examples/` or `test/`. "SASS" counts are static instruction counts in the built kernels, not dynamic counts. Occupancy follows CUDA 12.8 `cuda_occupancy.h`. Registers are allocated per warp in units of 256 (:671-690). There are 4 sub-partitions of 16,384 registers each, so warps/SM = 4 × floor(16384 / regs_per_warp) (:698-712, :1476-1539). Each CTA reserves 1 KiB of shared memory on top of its dynamic size, rounded up to 128 B (:1368-1370, :613-630). The SM budget is 164 KiB (this assumes the maximum carveout), with at most 2048 threads and 32 CTAs. Every kernel reports `SHARED:0`, so all of its shared memory is dynamic and the sizes below are derived.

## 1. The seven configurations

| cfg | side | unit | CTA tile | warps (tile) | thr | math | stages | access width A/B/C | regs | smem (derived) | CTAs/SM (limit) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | E1_K0434_simt128x128 | K0434 | 128×128×8 | 4×2 (32×64×8) | 256 | FFMA | 3 | 1/1/1 | 129 | 24,576 B | 1 (regs) |
| 1 | E1_K0449_simt128x256 | K0449 | 128×256×8 | 2×4 (64×64×8) | 256 | FFMA | 3 | 1/1/1 | 255 | 36,864 B | 1 (regs) |
| 2 | E1_K0445_simt64x64 | K0445 | 64×64×8 | 2×1 (32×64×8) | 64 | FFMA | 3 | 1/1/1 | 130 | 12,288 B | 6 (regs) |
| 3 | E1_K0440_simt32x64 | K0440 | 32×64×8 | 1×1 (32×64×8) | 32 | FFMA | 4 | 1/1/1 | 128 | 12,288 B | 12 (smem) |
| 4 | E1_K0810_3xtf32 | K0810 | 128×64×16 | 2×2 (64×32×16) | 128 | 3× HMMA.1688.F32.TF32 | 3 | 4/4/4 | 255 | 36,864 B | 2 (regs) |
| 5 | E1_K0810_3xtf32_align1 | K0810 | 128×64×16 | 2×2 (64×32×16) | 128 | 3× HMMA.1688.F32.TF32 | 3 | 1/1/1 | 255 | 36,864 B | 2 (regs) |
| 6 | E1_K0447_cute_simt | K0447 | 128×128×16 on (N, M, K) | 16×16 threads, 8×8 each | 256 | FFMA (UniversalFMA) | 3 | 2/1/1 | 255 | ≈49,332 B | 1 (regs) |

- **Kernels.** Each kernel is mapped to its cfg by its mangled name: `GemmShape<128,128,8>`, `<128,256,8>`, `<64,64,8>` and `<32,64,8>` are cfg 0 to 3. The two `GemmShape<128,64,16>` kernels with `MmaTensorOpFastF32` are cfg 4 (`Array<float,4>`, `CacheOperation::Global`) and cfg 5 (`Array<float,1>`, `CacheOperation::Always`). `device_kernel<GemmUniversal<… MainloopSm80CpAsync<3> … UniversalFMA>>` is cfg 6. No kernel uses local memory (`LOCAL:0`, `STACK:0`) and none spills (no LDL/STL instructions).
- **Registers (derived).** 255 regs × 32 = 8160, rounded to 8192 per warp, which allows 2 warps per sub-partition and 8 warps per SM: one 8-warp CTA or two 4-warp CTAs. 128 regs give 4096 per warp and 16 warps per SM. 129 and 130 regs give 4128 and 4160, rounded to 4352, and 12 warps per SM: cfg 0 fits floor(12/8) = 1 CTA and cfg 2 fits floor(12/2) = 6. cfg 3 would fit 16 CTAs by registers but only floor(167,936 / (12,288 + 1,024)) = 12 by shared memory.
- **Shared memory (derived).** The mainloop allocates (TM + padA) × (TK·S) for A and (TK·S) × (TN + padB) for B (`gemm/threadblock/mma_base.h:147-165`). The SIMT padding is `MatrixShape<TK/32, 0>` = 0 at TK = 8 (`gemm/threadblock/default_mma_core_sm80.h:2561`); the tensor-op padding is <0,0> (:1773). The epilogue storage is smaller in all six CUTLASS 2 kernels (`epilogue/threadblock/epilogue_base.h:153-162`; for example cfg 0 uses 16 rows × (128 + 17) × 4 B = 9,280 B) and shares a union with the mainloop (`gemm/kernel/gemm.h:139-142`). The sizes are: cfg 0, (128·24 + 24·128)·4; cfg 1, (128·24 + 24·256)·4; cfg 2, (64·24 + 24·64)·4; cfg 3, (32·32 + 32·64)·4; cfg 4/5, (128·48 + 48·64)·4. cfg 6 uses 128·16·3·4 = 24,576 B for A plus a padded B atom (128,16):(1,129) with a cosize of 2,063 floats, × 3 stages × 4 B = 24,756 B (`gemm/collective/sm80_mma_multistage.hpp:414-430`). That is above 48 KiB, so the adapter sets the attribute on every call (`gemm/device/gemm_universal_adapter.h:273-286`).
- **tuned_for.** All seven are instantiated with `cutlass::arch::Sm80` (wrapper :46, :55, :62). The library holds sm_80 SASS and sm_80 PTX only (`cuobjdump --list-elf`). The harness records `tuned_for="sm_80 family"`, `static_class="sm80-native"` (`references.py:145-147`).
- **No shape-dependent choice.** Each cfg is a separate side (wrapper :111-124; `references.py:116-127, 324-325`). The expert's only response to shape is the menu of four SIMT tiles.
- **Provenance.** Unit K0810 (example 27, cfg 4/5) is not among fam04's 32 corpus units: the pairing table's `experts_a100.unit_ids` list K0433-K0464. The contract's original expert list does name example 27, but classes it `static_class: "portable: warp MMA"`, `tuned_for: "other: sm_80"`. The harness labels it `sm80-native` / "sm_80 family" (`references.py:145-147`). Whether cfg 4/5 pass the expert filter in CLAUDE.md therefore rests on that label; the triage should confirm it. cfg 0-5 change the units' B layout to row-major, as the wrapper's header states (:17-20). Example 27 itself is tn (`examples/27_ampere_3xtf32_fast_accurate_tensorop_gemm/27_ampere_3xtf32_fast_accurate_tensorop_gemm.cu:242-302`).

## 2. Refusals per training shape

`device::Gemm::can_implement` (`gemm/device/gemm.h:360-370`) calls `kernel::Gemm::can_implement` (`gemm/kernel/gemm.h:153-199`). That call requires the pointer and every stride of A (ld K), B (ld N), C and D (ld N) to be divisible by the access width (`tensor_ref.h:399-412`; the wrapper's refs are at :84). The SIMT default width is 1 (`gemm/device/default_gemm_configuration.h:81-82`).

| shape (M, N, K) | N mod 4 | K mod 4 | N mod 2 | cfg 0-3 | cfg 4 | cfg 5 | cfg 6 |
|---|---|---|---|---|---|---|---|
| 43, 2549, 28 | 1 | 0 | 1 | run | **refuse (rc 1)** | run | not refused; fault expected |
| 949, 25, 227 | 1 | 3 | 1 | run | **refuse** | run | not refused; fault expected |
| 1775, 4322, 952 (normal and scaled) | 2 | 0 | 0 | run | **refuse** | run | run |
| 3277, 181, 51 | 1 | 3 | 1 | run | **refuse** | run | not refused; fault expected |

Two corrections to the wrapper header:
- **cfg 4 refuses all four shapes, not three.** 4322 = 4·1080 + 2. Example 27's exact configuration yields no measurement in r04; only cfg 5 measures 3xTF32.
- **cfg 6 never returns 1.** `GemmUniversal::can_implement` checks only the mode and the tile scheduler (`gemm/kernel/sm70_gemm.hpp:149-153`; `static_tile_scheduler.hpp:129-131` only requires `max_swizzle_size >= 0`). The adapter adds nothing (`gemm/device/gemm_universal_adapter.h:232-239`), and the sm80 collective has no `can_implement`.
  - A' is the contract's B viewed as a column-major [N, K] with ld N. It is copied with `SM80_CP_ASYNC_CACHEALWAYS<uint64_t>`, an 8-byte copy (`test/unit/gemm/device/default_gemm_configuration.hpp:936-942`; `cute/arch/copy_sm80.hpp:47-62`; SASS `LDGSTS.E.LTC128B.64`). The vector at (m', k) starts at byte 4·(k·N + m') with m' even, so for odd N and odd k the address is 4 mod 8 (derived).
  - PTX requires cp.async addresses to be aligned to the copy size, so the expected outcome on odd N is a misaligned-address fault. `fam04_gemm` would return 0 because the launch itself succeeds; the error appears in `fam04_last_error` and is sticky for the process's CUDA context. **Not established by a run.** The pairing job should guard cfg 6 with `N % 2 == 0`.
  - Independently, the predicate is taken per 2-element vector from its first element (`sm80_mma_multistage.hpp:531-534`). With an odd M' (= N), the last vector of each column would read one element past it.

## 3. Work decomposition and launch

- **cfg 0-5 grid.** The grid is (⌈M/TM⌉, ⌈N/TN⌉, 1) (`gemm/threadblock/threadblock_swizzle.h:65-74, 110-113`). `GemmIdentityThreadblockSwizzle<1>` has log_tile 0 (:117-130), so blockIdx.x is the M tile and blockIdx.y is the N tile (:132-141): a plain raster. The block is `kThreadCount` and the dynamic smem is `sizeof(SharedStorage)` (`gemm/device/gemm.h:477-495`). There is no split-K: the wrapper passes `split_k_slices = 1` (:84) and `SplitKSerial` defaults to false (`gemm/device/gemm.h:205-225, 362-364`).
- **cfg 6 grid.** The problem is (N, M, K) and the grid is (⌈N/128⌉, ⌈M/128⌉, 1) with 256 threads (`gemm/kernel/sm70_gemm.hpp:106, 170-186`).
- **Per-thread work.**
  - SIMT warps are 4×8 lanes (`default_mma_core_sm80.h:2521-2531`). Each thread computes 8×8 outputs (cfg 0, 2, 3) or 16×8 (cfg 1), as 4×4 lane sub-tiles in a `RowMajorInterleaved<2>` lane layout (:2527-2531).
  - In 3xTF32, a warp covers 4 × 4 m16n8k8 positions per 8-deep k-group: 64/16 by 32/8.
  - In cfg 6 the TiledMMA is a 16×16 thread layout. Its M permutation `Tile<Layout<Shape<_16,_2>,Stride<_2,_1>>>` gives each thread pairs of adjacent M' values (`default_gemm_configuration.hpp:930-933`), and each thread computes 8×8 outputs.

CTAs = grid size; "w" = CTAs / (108 × CTAs per SM); "u" = useful fraction of the computed tile area, M·N / (⌈M/TM⌉·TM·⌈N/TN⌉·TN). There are 108, 108, 648, 1296, 216 and 108 slots for cfg 0, 1, 2, 3, 4/5 and 6. Derived:

| shape | cfg 0 128×128 | cfg 1 128×256 | cfg 2 64×64 | cfg 3 32×64 | cfg 4/5 128×64 | cfg 6 (N,M) 128×128 |
|---|---|---|---|---|---|---|
| 43×2549×28 | 1×20 = 20; w 0.19; u 33% | 1×10 = 10; 0.09; 33% | 1×40 = 40; 0.06; 67% | 2×40 = 80; 0.06; 67% | 1×40 = 40; 0.19; 33% | 20×1 (fault) |
| 949×25×227 | 8×1 = 8; 0.07; 18% | 8×1 = 8; 0.07; 9% | 15×1 = 15; 0.02; 39% | 30×1 = 30; 0.02; 39% | 8×1 = 8; 0.04; 36% | 1×8 (fault) |
| 1775×4322×952 | 14×34 = 476; 4.41 → 5 waves; 98% | 14×17 = 238; 2.20 → 3; 98% | 28×68 = 1904; 2.94 → 3; 98% | 56×68 = 3808; 2.94 → 3; 98% | 14×68 = 952; 4.41 → 5; 98% | 34×14 = 476; 4.41 → 5; 98% |
| 3277×181×51 | 26×2 = 52; 0.48; 70% | 26×1 = 26; 0.24; 70% | 52×3 = 156; 0.24; 93% | 103×3 = 309; 0.24; 94% | 26×3 = 78; 0.36; 93% | 2×26 (fault) |

- **Small shapes do not fill the GPU.** On the three small shapes no configuration fills one wave. The most parallel option is cfg 3, whose CTAs are single warps: at most 309 warps in total on 108 SMs.
- **The K dimension is never split.** For 949×25×227, every configuration launches at most 30 CTAs (derived).

## 4. Data staging

**SIMT (cfg 0-3).**
- **Global → shared.** Each element is copied with a 4-byte `cp.async.ca` (`kCacheOpA/B = Always`, `default_mma_core_sm80.h:2451-2452`; `arch/memory_sm80.h:112-132`, zero-fill variant :151-171), with the L2 128 B hint (SASS `LDGSTS.E.LTC128B`). Per stage, each thread copies 4 A + 4 B elements (cfg 0), 4 + 8 (cfg 1), 8 + 8 (cfg 2) or 8 + 16 (cfg 3). Those per-stage counts times the stage count match the static LDGSTS counts of 24, 36, 48 and 96.
- **A layout.** A is mapped with a stripmined thread map that places consecutive threads on consecutive k (`transform/pitch_linear_thread_map.h:141-145`). It is written transposed into an M-contiguous column-major tile (:2480, :2490-2497) without padding. Derived: one warp's 32 writes cover 4 M rows × 8 k at addresses k·TM + m, which fall in 4 banks (an 8-way conflict on the cp.async shared-memory side; not measured).
- **B layout.** B is N-contiguous in both global and shared memory (:2483).
- **Pipeline** (`gemm/threadblock/mma_multistage.h`).
  - The prologue issues Stages − 1 tiles with zero-fill (:363-445).
  - Each mainloop iteration spreads the next stage's copies across the warp k-groups (:288-355, :551-592), then waits with `cp_async_wait<Stages-2>` + `__syncthreads` (:486-491).
  - Fragments are double-buffered in registers across k (:505-514). Shared memory is read with LDS.128, 4 floats per lane sub-tile: 36 static (cfg 0/2/3) and 54 (cfg 1).

**3xTF32 (cfg 4/5).**
- **Global → shared.** The thread maps use 128-bit vectors (`default_mma_core_sm80.h:1704, 1740-1756`).
  - cfg 4 issues one 16-byte `cp.async.cg` per vector (Global when the access is 128 bits, `gemm/threadblock/default_mma.h:524-532`; SASS `LDGSTS.E.BYPASS.LTC128B.128` × 18 = 6 per stage × 3).
  - cfg 5 accesses `Array<float,1>`, so `kAccessesPerVector = 4` (`transform/threadblock/predicated_tile_access_iterator.h:87`). Each 16-byte shared-memory vector becomes four 4-byte `cp.async.ca`, each with its own predicate (SASS `LDGSTS.E.LTC128B` × 72 = 4 × 18).
- **Shared-memory layouts.** A is `RowMajorTensorOpMultiplicandCrosswise<32,16>` and B is `RowMajorTensorOpMultiplicandCongruous<32,32>` (:1726-1733). Both are XOR-swizzled (`layout/tensor_op_multiplicand_sm75.h:185-188`; the 32-bit congruous layout uses `c ^ (2*s)`, :405-418) and unpadded.
- **Shared → registers.** A is read with `ldmatrix` (LDSM.16.M88.4 × 12; `gemm/warp/mma_tensor_op_tile_iterator.h:85`). B is read with 32-bit LDS through the TF32 congruous iterator (:482-505; 27 static LDS in cfg 4).
- **Split location.** The f32 → (big, small) split runs in registers after the shared-memory load (`warp_mma_.transform`, `mma_multistage.h:516-523, 598-605`). Global and shared traffic stay f32; there is no pre-split pass.

**CuTe SIMT (cfg 6).**
- **A'.** A' is M'-major and copied 2 floats per 8-byte cp.async, with a 32×8 thread layout and 2×1 values (`default_gemm_configuration.hpp:936-942`; SASS `.64` × 12). The shared-memory layout is (128,16):(1,128) per stage, unpadded.
- **B'.** B' is the contract's A, K-major. It is copied one float per 4-byte cp.async with 16×16 threads of stride (16, 1), so consecutive threads run along K (:945-951; SASS × 24). It is stored N'-major in shared memory with a padded stride of 129 (:945-947), a transpose on the way into shared memory.
- **Pipeline.** `MainloopSm80CpAsync<3>` (:929). The shared-memory tiles are cleared once before the prologue (`sm80_mma_multistage.hpp:546-547`), with a wait and barrier per k-tile (:638-639, :661-662). Shared memory is read with LDS.64 for A pairs (64 static) and scalar LDS for B (143).

**Epilogue.**
- **cfg 0-5** stage the accumulators through shared memory: warp store, `__syncthreads`, then shared load (`epilogue/threadblock/epilogue.h:335-351`). The SIMT padding is 4·4 + 1 = 17 columns (`epilogue/warp/tile_iterator_simt.h:105-111`; `MatrixShape<0,17>` in the kernel names). Stores are predicated: scalar `STG.E` (cfg 0-3, 5) or `STG.E.128` (cfg 4).
- **cfg 6** has no epilogue shared memory (`epilogue/collective/default_epilogue.hpp:93`). It stores each element directly from registers under an element predicate (:211-240).
- **Source C.** With beta = 0 the source-C path is not taken at run time (`is_source_needed`).

## 5. Instructions in the built library (static SASS counts)

| cfg | total | FFMA | HMMA.1688.F32.TF32 | LDGSTS | LDS / .64 / .128 / LDSM | STG | FADD | LOP3 |
|---|---|---|---|---|---|---|---|---|
| 0 | 2472 | 576 | 0 | 4 B × 24 | 140 / 0 / 36 / 0 | .E × 128 | 0 | 40 |
| 1 | 4376 | 1152 | 0 | 4 B × 36 | 277 / 0 / 54 / 0 | .E × 256 | 0 | 59 |
| 2 | 2648 | 576 | 0 | 4 B × 48 | 149 / 0 / 36 / 0 | .E × 128 | 0 | 74 |
| 3 | 3064 | 576 | 0 | 4 B × 96 | 149 / 0 / 36 / 0 | .E × 128 | 0 | 127 |
| 4 | 1680 | 64 | 96 | 16 B (.cg) × 18 | 27 / 0 / 32 / 12 | .E.128 × 32 | 200 | 139 |
| 5 | 2712 | 64 | 96 | 4 B × 72 | 155 / 0 / 0 / 12 | .E × 128 | 200 | 206 |
| 6 | 2888 | 1088 | 0 | 8 B × 12 + 4 B × 24 | 143 / 64 / 0 / 0 | .E × 128 | 0 | 46 |

Reading the counts (derived):
- **One body per kernel.** Each mainloop body is emitted once.
- **SIMT FFMA** = thread tile × TK, plus the epilogue's alpha/beta paths: 8·8·8 = 512 + 64 for cfg 0, 2 and 3; 16·8·8 = 1024 + 128 for cfg 1; 8·8·16 = 1024 + 64 for cfg 6.
- **3xTF32 HMMA.** 96 = (64/16)·(32/8)·(16/8) = 32 positions per warp per K tile × 3 products. That is exactly three: **small×small is not issued** (k4xTF32 would give 128).
- **FADD.** 200 = 2 staged-accumulation sites × 64 accumulators + 3 split sites × 24 operand values. The arithmetic is consistent, but the instructions were not traced one by one.
- **Tensor cores.** The SIMT kernels contain no HMMA.

## 6. 3xTF32 (cfg 4/5): the split, the products and the accuracy argument

- **Dispatch.** `OpMultiplyAddFastF32` on float operands selects `MmaTensorOpFastF32` over `arch::Mma<16×8×8, tfloat32_t row, tfloat32_t col, float, OpMultiplyAdd>` (`gemm/warp/default_mma_tensor_op_sm80.h:203-228`). That is `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32` (`arch/mma_sm80.h:217-255`), which appears as HMMA.1688.F32.TF32 in the SASS.
- **The split, per f32 element x** (`numeric_conversion.h:750-790`):
  - big = `x & 0xffffe000`, which is round toward zero: sign, exponent and the top 10 mantissa bits (:727-741).
  - small = `round_half_ulp_truncate(x − float(big))`. It adds 0x1000 (half a TF32 ulp) to the bit pattern when the value is finite and does not clear the low 13 bits (`tfloat32.h:86-101`).
  - The rounding styles are fixed by `FastF32<round_toward_zero, round_half_ulp_truncate, …, k3xTF32>` (`gemm/warp/mma_tensor_op_fast_f32.h:256-266`). The source comment calls this a trade-off between speed and accuracy (:256-259).
  - The design relies on the tensor core ignoring the low 13 bits of each TF32 register, which would make the result round-half-away on magnitude. That hardware behaviour is **not established** from these sources.
- **Products.** D = C; D += small_A·big_B; D += big_A·small_B; D += big_A·big_B (`mma_tensor_op_fast_f32.h:351-375`). The fourth product (small·small) runs only under k4xTF32 (:70-82, :372-373). All three go into the same f32 accumulators, the two corrections first. Each product visits the 4×4 MMA positions in serpentine order (:378-423).
- **Staged accumulation.** `UseStagedAccumulation` is true for FastF32 (`arch/mma.h:264-271`). Each run of 16 consecutive k (2 MMA steps × 3 products) is accumulated into a freshly cleared `tmp_accum_`, then added to the running accumulator with FADD (`mma_multistage.h:156-160, 526-539, 643-661`). This adds a second set of 64 f32 accumulators per thread (64×32 / 32 lanes; derived) on top of the first.

**Accuracy (derived worst-case bound per product; no measured error exists yet).**
1. **Representing x.** For x in [2^E, 2^(E+1)), the residue r = x − big satisfies |r| < 2^(E−10) and is computed exactly, since it is x's low 13 mantissa bits.
   - small keeps 11 significant bits of r, so |r − small| ≤ 2^(E−22): a representation error of at most 2^−22·|x| ≈ 2.4e-7·|x|.
   - |small| ≲ 2^−10·|x|, so the dropped term satisfies |a_s·b_s| < 2^−20·|a·b| ≈ 9.5e-7·|a·b|.
2. **Error per product.** It is at most 2^−20 + 2·2^−22 = 1.5·2^−20 ≈ 1.43e-6 relative to |a·b|, plus the f32 accumulation (unit roundoff 2^−24 ≈ 6.0e-8 per add, shared with SIMT). The tensor core's internal accumulation rounding is **not established**. The bound is 1e-4 / 1.43e-6 ≈ 70 times below the tolerance.
3. **Plain TF32 for comparison** (round to nearest): ≤ 2^−11 ≈ 4.9e-4 per operand, so up to ≈ 9.8e-4 per product. The rms for uniform rounding errors is √2·2^−11/√3 ≈ 4.0e-4. Both exceed 1e-4, which is why the contract excludes plain TF32.
4. **Truncating big** instead of rounding it to nearest doubles the bound on |small|, so the bound on the dropped small·small term is 4 times larger. CUTLASS chose truncation for speed (:256-259).
5. **The scaled kind** (A×100) leaves the bound unchanged: the split is relative to each element's exponent, and TF32 keeps f32's 8-bit exponent.

**Cost (static).**
- Per 16×8×8 of useful work: 3 HMMA instead of 1.
- Per operand value: a LOP3 for big, plus an FADD and an add for small.
- Per accumulator: one FADD every 16 k.
- 255 registers per thread, which allows 2 CTAs per SM.

## 7. Reduction order

- **One CTA per output tile, over the full K.** No configuration uses split-K, stream-K or atomics: `gemm_k_size` covers all of K when grid.k = 1 (`gemm/kernel/gemm.h:129-132`).
- **The partial K tile comes first.** CUTLASS 2 iterators put the residue at the first tile (`predicated_tile_access_iterator.h:35-38, 189-220`). CuTe shifts gA and gB by `k_residue` so that tile 0 is the partial one (`sm80_mma_multistage.hpp:498-501, 549-566`). The full tiles then follow in ascending k.
  - First-tile depth for K = 28, 227, 952, 51: with TK = 8 it is 4, 3, 8, 3; with TK = 16 it is 12, 3, 8, 3.
  - K iterations: 4, 29, 119, 7 with TK = 8; 2, 15, 60, 4 with TK = 16.
- **SIMT (cfg 0-3).** Each output is one sequential f32 FFMA chain over k: the k loop is outermost and m/n are visited in serpentine order (`gemm/thread/mma_sm50.h:148-232`). cfg 6 does the same, one `cute::gemm` per k_block (`sm80_mma_multistage.hpp:633-698`).
- **3xTF32.** Each 8-deep MMA's internal summation order is **not established**. Per step the three MMAs run in the order small·big, big·small, big·big, and the 16-k chunks are staged as in §6.

## 8. Remainder handling

- **M/N edges.** CUTLASS 2 computes the predicates twice, once for the residue tile and once for the steady state (`predicated_tile_access_iterator.h:35-38, 87-102`).
  - Prologue copies zero-fill: cp.async with src-size 0 (`mma_multistage.h:395, 421`).
  - Mainloop copies are predicated off with `@p cp.async` (`arch/memory_sm80.h:112-132`) under `SharedMemoryClearOption::kNone` (as the kernel names show). Stale shared memory can therefore reach the accumulators of out-of-range outputs only, and those are never stored.
  - Epilogue stores are predicated per access (1 or 4 elements).
- **K edge.** Only the first tile is partial and it is zero-filled, so the steady state has no K predicates. In CuTe, tile 0 copies only k ≥ −k_residue, after a clear of shared memory (`sm80_mma_multistage.hpp:546-566`).
- **Granularity decides refusals.** cfg 5's one-element predicates and 4-byte copies let it run every shape; cfg 4's 4-element vectors need N and K divisible by 4. cfg 6's 2-element A' vectors need an even N, both for alignment and for predication (§2).

## 9. What XLA would have to do to match (mechanisms only)

1. **f32 accuracy without plain TF32.** Either use SIMT FFMA, or apply the 3xTF32 rewrite:
   - split each f32 operand in registers after the shared-memory load: big = mask 0xffffe000, small = TF32(x − big);
   - issue three m16n8k8 TF32 MMAs (small·big, big·small, big·big) into f32 accumulators and drop small·small;
   - stage the accumulation every 16 k.
2. **A multistage cp.async pipeline**: 3 or 4 stages, `wait_group Stages−2`, one barrier per k-tile. On r04's shapes only 4-byte copies are legal; 16-byte `cp.async.cg` needs N and K divisible by 4, which no r04 shape satisfies.
3. **SIMT register blocking.** Each thread computes an 8×8 (or 16×8) outer product per k, from 128-bit shared-memory fragment loads, with A transposed to M-contiguous in shared memory.
4. **For the tensor-op path:** XOR-swizzled shared memory, `ldmatrix` for the K-contiguous A, and 32-bit LDS for the N-contiguous B.
5. **Edge handling:** the partial K tile first with zero-fill, per-access M/N predicates, and predicated scalar stores for odd N.
6. **Shape-dependent tile choice**, the expert's only adaptation: 32×64 and 64×64 tiles give 2 to 4 times more CTAs on the skinny shapes (M = 43, N = 25, N = 181). The expert never splits K.
7. **Epilogue:** a shared-memory-staged epilogue (cfg 0-5) or direct predicated stores from registers (cfg 6), with alpha 1 / beta 0 and no fused operations.
