# fam19 (transposed conv2d, stride 2, fp16): the expert side

Round r05, stage S2 (Inspect). Written 2026-12-03.

Sources:
- the CUTLASS clone on Lonestar6 (`$WORK/xla_a100/src/cutlass`, commit `e13f5cd4`, read only);
- the built library `expert_builds/cutlass_pairing/libcutlass_fam19.so` (two sm_80 cubins and sm_80 PTX; CUDA 12.8 `cuobjdump`);
- the wrapper `inputs/expert_wrappers/fam19/cutlass_fam19.cu`;
- `tools/harness/references.py` and `tools/harness/workloads.py` (fam19 entries only).

**No timing exists yet.** Conventions are as in `../../../r04/inspect/fam14/expert.md`:
- "derived" means arithmetic from cited formulas; SASS counts are static;
- paths are relative to `include/cutlass/` unless they start with `examples/` or `test/`. Short names: "kernel" = `conv/kernel/implicit_gemm_convolution_strided_dgrad.h`, "device" = `conv/device/implicit_gemm_convolution.h`, "ps.h" = `conv/conv2d_problem_size.h`, "A-it" = `conv/threadblock/conv2d_dgrad_output_gradient_tile_access_iterator_optimized.h` (kStrided, :86-462), "B-it" = `conv/threadblock/conv2d_dgrad_filter_tile_access_iterator_optimized.h` (kStrided, :84-363), "epi-it" = `epilogue/threadblock/predicated_tile_iterator_strided_dgrad.h`;
- occupancy follows CUDA 12.8 `cuda_occupancy.h` (256-register warp allocation units, 4 sub-partitions, 1 KiB reserved shared memory per CTA, 164 KiB per SM).

Shape encoding (N, H, W, C, K, R); y is [N, 2H, 2W, K].

## 1. What is timed

- **`E1_cutlass34`** (unit K0890; `references.py:102-106`). Example 34's kernel (`examples/34_transposed_conv2d/34_transposed_conv2d.cu:63-128`) with one amendment: f32 accumulator and epilogue compute instead of the example's half_t (:66-67; wrapper :5-7, :16-23). Sm80 tensor op, 128×128×32 / 64×64×32 / 16×8×16, 3 stages, `StridedDgradIdentityThreadblockSwizzle<1>`, kOptimized, kStrided, alignment 8 / 8 (template defaults, `conv/kernel/default_conv2d_dgrad.h:77-79`), epilogue `LinearCombination<half_t, 8, float, float>`.
- **`E1_K0884_sdgrad_swz4`** (unit K0884; `references.py:107-112`). `test/unit/conv/device/conv2d_strided_dgrad_implicit_gemm_swizzling4_sm80.cu:44-80` unchanged (wrapper :51-66): 128×64×32 / 64×32×32 / 16×8×8, 3 stages, `StridedDgradIdentityThreadblockSwizzle<4>`, kOptimized, kStrided, alignment A 8 / B 2, epilogue `LinearCombination<half_t, 2, float, float>`.
- Both instantiate the Sm80 kOptimized/kStrided specialization (`conv/kernel/default_conv2d_dgrad.h:705-802`): `ImplicitGemmMultistage` mainloop (:772-782), `DefaultEpilogueTensorOpStridedDgrad` (:787-793), kernel `ImplicitGemmConvolutionStridedDgrad` (:796-801). The two kernel names in the library match these configurations (demangled).
- **Timed call** (`references.py:67-84`): one C call. Host side: `Conv2dProblemSize`, `can_implement`, `get_workspace_size` (0, since split_k_slices = 1; device :224-255), `initialize` (Params with FastDivmods, kernel :231-262; E1 also calls `cudaFuncSetAttribute` on every call because its 49,152 B of shared memory is ≥ 48 KiB, device :288-298; K0884's 36,864 B is not). Then **one kernel launch** (device :324-348). y is allocated untimed with `torch.empty` (`references.py:104, 110`), so the kernel must write every output element itself.
- **tuned_for.** Both are built with `arch::Sm80` (wrapper :20, :61); the harness records `tuned_for="sm_80 family"`, `static_class="sm80-native"` (`references.py:83-84`).
- **Vendor side** `V_cudnn` is `torch.nn.functional.conv_transpose2d` on channels-last views (`workloads.py:418-422`; `references.py:345`). It is timed, never inspected.

## 2. Transposed conv → strided dgrad → four phase GEMMs

- **Problem.** The wrapper builds `Conv2dProblemSize(input = (N, 2H, 2W, K), filter = (C, R, R, K), pad R/2, stride 2, dilation 1, output = (N, H, W, C), kCrossCorrelation)` (wrapper :29-34; constructor ps.h:136-153). In dgrad terms:
  - dy = x (P = H, Q = W, "K" = C);
  - the "KRSC" filter is the CRSK weight as stored ("K" = C, "C" = K);
  - dx = y, with height (H−1)·2 − 2·(R/2) + R + 1 = 2H for R ∈ {1, 3} (wrapper :32).

  Cross-correlation means no filter flip (kernel :315-318).
- **Implicit GEMM** (ps.h:339-345): **M = N·2H·2W** output pixels, **N = K**, **K = R²·C**.
- **Phases.** The output pixels split by (h mod 2, w mod 2) into 4 phases, indexed by the "starting filter position" (start_r, start_s) ∈ {0,1}².
  - Phase rows: (start_h + 2p, start_w + 2q) with p < H, q < W, so N·H·W rows per phase (A-it :206-231; epi-it :248-256, :379-389). Here start_h = |2 − (pad mod 2 − start_r)| mod 2 (ps.h:635-653).
  - Taps: only r = start_r, start_r + 2, … < R, and likewise for s: ⌈(R − start_r)/2⌉·⌈(R − start_s)/2⌉ taps (ps.h:305-319; kernel :344-345).
  - Each phase is a dense GEMM of N·H·W × K × (taps·C), with no zero insertion.

| R (pad) | phase (start_r, start_s) | output pixels (h, w) | taps (r × s) | count |
|---|---|---|---|---|
| 3 (1) | (0,0) / (0,1) | odd, odd / odd, even | {0,2}×{0,2} / {0,2}×{1} | 4 / 2 |
| 3 (1) | (1,0) / (1,1) | even, odd / even, even | {1}×{0,2} / {1}×{1} | 2 / 1 |
| 1 (0) | (0,0) | even, even | {0}×{0} | 1 |
| 1 (0) | (0,1), (1,0), (1,1) | odd h or odd w | none | 0 |

- **A rows.** For tap (r, s), the A row of output pixel (h, w) is x[n, (h + pad − r)/2, (w + pad − s)/2, c0 : c0+32] (A-it :230-236).
  - The next tap moves the pointer by −1 input row or column (conv_sign = −1 for cross-correlation; `conv/threadblock/conv2d_params.h:613-623`).
  - Reads that fall off the image are masked by per-r and per-s bit masks, built once (A-it :245-277).

## 3. Grid and blockIdx → (phase, tile) (derived per training shape)

- **Tile counts.**
  - T = ⌈N·H·W / kM⌉ M tiles per phase (ps.h:618-631).
  - The M grid is 4T, "inflated" to cover every phase, "even those that may fall out of valid MMA" (`conv/threadblock/threadblock_swizzle.h:54-82`).
  - tile_n = ⌈K / kN⌉ (:151-152), and z = split_k_slices = 1.
- **Grid** = (4T·2^L, ⌈tile_n / 2^L⌉, 1) (`gemm/threadblock/threadblock_swizzle.h:110-113`).
  - L = 0 for Swizzle<1>. For Swizzle<4>, L = 2 if tile_n ≥ 3, 1 if tile_n ≥ 2, else 0 (:117-128).
  - The tile is (m, n) = (bx >> L, (by << L) + (bx & (2^L − 1))) (:132-140; kernel :285-286).
- **Phase.** phase = m / T, start_r = phase / 2, start_s = phase mod 2 (kernel :299-310). The row within the phase is (m·kM + row) mod (T·kM) (`conv2d_params.h:609-611`; A-it :215; epi-it :134, :379). So blockIdx.x runs phase (0,0) first, then (0,1), (1,0), (1,1).

| shape | GEMM M × N × K | N·H·W per phase → T | E1 grid (tile_n) | K0884 grid (tile_n, L) | K tiles per CTA, phases (0,0)/(0,1)/(1,0)/(1,1) |
|---|---|---|---|---|---|
| (1,32,32,32,16,3) | 4096 × 16 × 288 | 1·32·32 = 1024 → 8 | (32,1,1) = 32 (1) | (32,1,1) = 32 (1, 0) | 4 / 2 / 2 / 1 |
| (1,79,9,8,24,3) | 2844 × 24 × 72 | 79·9 = 711 → 6 | (24,1,1) = 24 (1) | (24,1,1) = 24 (1, 0) | 4 / 2 / 2 / 1 |
| (6,21,12,128,24,3) | 6048 × 24 × 1152 | 6·21·12 = 1512 → 12 | (48,1,1) = 48 (1) | (48,1,1) = 48 (1, 0) | 16 / 8 / 8 / 4 |
| (9,30,103,8,240,1) | 111240 × 240 × 8 | 9·30·103 = 27810 → 218 | (872,2,1) = 1744 (2) | (3488,1,1) = 3488 (4, 2) | 1 / 0 / 0 / 0 |

- **Arithmetic.**
  - Grid x = 4·⌈N·H·W/128⌉: 4·8 = 32, 4·6 = 24, 4·12 = 48, 4·218 = 872.
  - tile_n for shapes 1-3 is ⌈16 or 24 / 128⌉ = ⌈16 or 24 / 64⌉ = 1, so L = 0.
  - Shape 4: E1 ⌈240/128⌉ = 2 gives (872, 2). K0884 ⌈240/64⌉ = 4 ≥ 3 gives L = 2 and (872·4, ⌈4/4⌉) = (3488, 1).
  - K tiles per CTA = ⌈C/32⌉ · taps (`implicit_gemm_k_iterations`, ps.h:404-408, scaled at kernel :344-345).
- **No out-of-range CTAs.** On these shapes no CTA takes the out-of-range exit (kernel :288-293).
- **Swizzle<4> is active only for K0884 on shape 4.** There, 4 consecutive CTAs share one M tile (the same x rows) and cover the 4 N tiles. Everywhere else the mapping is the identity.

## 4. R = 1: the three tap-less phases are written as zeros by the epilogue

- For R = 1 (pad 0), num_gemm_k_filter_r(1) = (1 − 1 + 1)/2 = 0 (ps.h:305-307), so only phase (0,0) has work: y[n, 2p, 2q, :] = x[n, p, q, :]·W[:, 0, 0, :]. Every output with odd h or odd w must be 0.
- **Accumulators.** Every CTA clears its f32 accumulators (kernel :332-334).
- **Mainloop.** It runs only if start_r < R and start_s < S (kernel :341-382). CTAs of phases (0,1), (1,0) and (1,1) skip it: they build no A/B iterators and issue no cp.async, ldmatrix or MMA.
- **Epilogue.** These CTAs still run it, with iterator_D placed on their own phase's pixels (kernel :408-422). β = 0 (wrapper :37), so `is_source_needed()` is false (`epilogue/thread/linear_combination.h:199-207`; ScaleType 0 = Default in the mangled name). The no-source path (kernel :457-461) therefore stores α·0 = 0 as fp16 to every in-range pixel of the phase.
- **So the zeros come from the kernel's own epilogue stores.** There is no memset, and y is never read.
- **CUTLASS's own comment names the cost.** Launching only contributing CTAs "leads up to 2x speeds … for stride > filter, i.e., stride={2x2} and filter={1x1}". It would require a zero-initialized output and β = 0 (`conv/threadblock/threadblock_swizzle.h:66-79`), and is not done.
- **Shape 4.** 3·218·2 = 1,308 of 1,744 E1 CTAs and 3·218·4 = 2,616 of 3,488 K0884 CTAs do no MMA. They write 3/4 of y: 3·27,810·240·2 B = 40.0 MB of zeros.
- **R = 3.** Every phase has at least one tap, so no CTA is MMA-free. The early return for start_h ≥ dx height (kernel :328-330) cannot fire, since start_h ≤ 1 < 2H.

## 5. Data staging

- **Pipeline.** `ImplicitGemmMultistage` with 3 stages:
  - the prologue fills 2 stages (`conv/threadblock/implicit_gemm_multistage.h:284-353`);
  - then each K tile runs `cp_async_wait<1>` and `__syncthreads` (:358-360, :479-483).
  - **Predicated loads.** Every access is `cp_async_zfill`: a predicated-off access copies 0 source bytes and zero-fills shared memory (`arch/memory_sm80.h:151-176`).
  - **Stages past the last K tile.** These loads (the prologue always issues 2 stages, :289-290) read channel blocks ≥ C, which the channel predicates zero-fill (A-it :375-382; B-it :296-307).
- **A (x), both kernels.**
  - Thread map `PitchLinearWarpRakedThreadMap<32×128, 128 thr, 4×8, 8>` (`gemm/threadblock/default_mma_core_sm80.h:1740-1744`): 4 × 16 B per thread per stage.
  - `cp.async.ca` with L2 128 B prefetch, since A is CacheOperation Always (`conv/kernel/default_conv2d_dgrad.h:776`). SASS: `LDGSTS.E.LTC128B.128`.
  - Each A row is 32 consecutive channels of one input pixel (64 B). With C = 8, only 1 of its 4 vectors is real.
- **B (w), E1.** 4 × 16 B per thread per stage, `cp.async.cg`: CacheOperation Global, because 16 bits · 8 = 128 bits (`default_conv2d_dgrad.h:766-769`). SASS: `LDGSTS.E.BYPASS.LTC128B.128`.
- **B (w), K0884.** The access type is 2 halves, so each 8-half thread-map vector is issued as 4 sub-accesses (B-it :111). That gives 2 vectors × 4 = 8 × 4 B per thread per stage, `cp.async.ca` (32 bits ≠ 128). SASS: `LDGSTS.E.LTC128B`, without `.128`.
- **Shared layouts** (`default_mma_core_sm80.h:1726-1733`, confirmed in both mangled names):
  - A: `RowMajorTensorOpMultiplicandCrosswise<16,32>`;
  - B: `RowMajorTensorOpMultiplicandCongruous<16,64>`;
  - both XOR-swizzled, with no padding (:1773-1774).

  Registers are loaded with `ldmatrix.x4` for A and `ldmatrix.x4.trans` for B (`arch/memory_sm75.h:132, 208`).
- **Epilogue.**
  - The f32 accumulators pass through shared memory, padded <0,8> (`epilogue/threadblock/default_epilogue_tensor_op.h:692-693`).
  - α·acc is computed in f32, then converted to fp16 round-to-nearest-even (FloatRoundStyle 2 in both names; `numeric_conversion.h:63-66`).
  - Each row is remapped to the pixel (n, start_h + 2p, start_w + 2q) and stored (epi-it :379-404).
  - E1 uses the Mixed tile/shared-load iterators, 2 fragments per iteration, and 16 B stores. K0884 uses the plain ones, 1 fragment, and 4 B stores.
  - Consecutive rows of a phase land 2 pixels apart, so each CTA writes runs of K·2 B (32, 48 and 480 B) interleaved with another phase's runs.

## 6. Instructions in the built kernels (static SASS)

| kernel | total | HMMA | LDGSTS A / B | LDSM M88.4 / MT88.4 | STS.64 / LDS | STG | F2FP.PACK_AB | BAR.SYNC | I2F.RP, MUFU.RCP, F2I | regs |
|---|---|---|---|---|---|---|---|---|---|---|
| E1 | 5576 | 64 × .16816.F32 | 14 × 16 B .ca / 14 × 16 B .cg | 12 / 12 | 128 / 64 × .128 | 32 × .128 | 128 | 37 | 21 each | 254 |
| K0884 | 7552 | 64 × .1688.F32 | 13 × 16 B .ca / 28 × 4 B .ca | 10 / 5 | 64 / 64 × .64 | 64 × 32-bit | 64 | 37 | 21 each | 202 |

- **HMMA.** Each count is one K-tile body per warp:
  - E1: (64/16)·(64/8)·(32/16) = 64 × `mma.sync…m16n8k16.row.col.f32.f16.f16.f32` (`arch/mma_sm80.h:452`), 131,072 MACs per warp per K tile;
  - K0884: (64/16)·(32/8)·(32/8) = 64 × `m16n8k8…f32.f16.f16.f32` (`arch/mma_sm75.h:184`), 65,536 MACs.

  Both accumulate in f32.
- **Epilogue counts** (STS, LDS, F2FP, STG) cover both the source and the no-source path, so one path is half: E1 issues 16 × 16 B stores per thread, K0884 32 × 4 B.
- **Integer division.** The 21 I2F.RP/MUFU.RCP/F2I sequences are software 32-bit divisions. They come from the `/` and `%` by runtime P·Q and Q in the A-iterator constructor (A-it :215-222) and in every epilogue row remap (epi-it :312-316, :379-385).
- **Serial split-K code** (LDG.E.STRONG.GPU, MEMBAR, ERRBAR) is compiled but unreachable, since grid z = 1 (kernel :399, :444, :467).
- **No spills:** LOCAL 0 and STACK 0 for both kernels.

## 7. Reduction order and split-K

- **One CTA, one accumulation.** A CTA owns one kM × kN tile of one phase and runs all of its taps·⌈C/32⌉ K tiles into one set of f32 accumulators.
- **K-tile order.** s varies fastest (start_s, start_s + 2, …), then r, then the 32-channel block (A-it :331-377; B-it :258-293 step identically).
  - Example, shape 3 phase (0,0): (c0-31; r0 s0), (r0 s2), (r2 s0), (r2 s2), then c32-63, …, for 16 tiles in total.
  - Within a tile, channels go in ascending k-steps: 16 for E1 (2 per tile), 8 for K0884 (4 per tile) (`gemm/threadblock/mma_base.h:116-117`).
  - The summation order inside one mma is not established.
- **No split-K.** The wrapper leaves split_k_slices = 1 (ps.h:144). `can_implement` returns kErrorNotSupported for split_k_slices > 1 with stride > 1 (device :190-196). Phases never reduce into each other, because each output pixel belongs to exactly one phase.

## 8. Layout, remainders and alignment

- **Layouts.** x, w and y are used in place:
  - x is read as NHWC dy and w as the KRSC filter; y is written as NHWC dx;
  - there are no transposes, padding copies or zero insertion;
  - a B row is one input channel c at one tap: w[c, r, s, k0 : k0+kN], contiguous in k, with a row stride of R·R·K·2 B (B-it :199-230; `conv2d_params.h:729`).
- **Remainders.** All predicated; nothing is refused.
  - M: rows past N·H·W in a phase's last tile have n ≥ N. A masks them (A-it :253), and the store guard mapped_row < M rejects them (epi-it :387-390; the extent is the GEMM M×N, `epilogue/threadblock/output_iterator_parameter.h:79-81`).
  - N: columns ≥ K are masked per access vector, on loads (B-it :219) and on stores (epi-it :262-268).
  - K: channels ≥ C are masked per vector (A-it :279-282, :379-382; B-it :219, :296-307).
  - Off-image taps: masked per r and per s (A-it :245-277).
- **`can_implement`** (device :105-221) requires:
  - C % 8, for x vectors of 8 halves in both kernels (A-it :451-453, kErrorInvalidProblem);
  - K % 8 for E1 and K % 2 for K0884: the filter access type (B-it :357-359) and the epilogue vector (device :178-184);
  - R, S ≤ 32 (A-it :456-458) and dilation 1 (device :198-201);
  - every tensor < 2^31 B (device :126-134), and grid y, z ≤ 65,535 (device :214-218).
- **All four training shapes pass both kernels.** C ∈ {32, 8, 128, 8} and K ∈ {16, 24, 24, 240} are all multiples of 8.

## 9. Launch configuration and occupancy (derived)

| kernel | threads (warps) | regs | dynamic smem = max(mainloop, epilogue) | CTAs/SM by regs / smem | slots on 108 SMs |
|---|---|---|---|---|---|
| E1 | 128 (2×2 of 64×64) | 254 | max(128·96·2 + 96·128·2 = 49,152; 32·136·4 = 17,408) = 49,152 B | 2 / 3 | 216 |
| K0884 | 128 (2×2 of 64×32) | 202 | max(128·96·2 + 96·64·2 = 36,864; 16·72·4 = 4,608) = 36,864 B | 2 / 4 | 216 |

- **Shared storage** is the union of the mainloop and epilogue storage (kernel :266-269; `gemm/threadblock/mma_base.h:146-165`; `epilogue/threadblock/epilogue_base.h:153-168`; warp tile rows 8, `epilogue/warp/tensor_op_policy.h:78`).
- **Registers bind for both kernels.**
  - Registers per warp: 254·32 rounds to 8,192 and 202·32 rounds to 6,656. A 16,384-register sub-partition holds 2 such warps, so 8 warps fit per SM: 2 CTAs, or 12.5% of 64 warps.
  - Shared memory alone would allow ⌊167,936 / 50,176⌋ = 3 (E1) and ⌊167,936 / 37,888⌋ = 4 (K0884).
- **Launch.** Block = 32·4 threads (device :325), one launch per call.
- **Waves** = CTAs / 216:
  - shapes 1-3: 0.15, 0.11 and 0.22 for both kernels, on at most 32, 24 and 48 of the 108 SMs;
  - shape 4: 8.07 for E1 and 16.15 for K0884.

  In shape 4 the MMA CTAs come first in each grid row (bx < 218 for E1 at each y; bx < 872 for K0884), followed by the zero-writers.

## 10. Wasted work per training shape (derived)

| shape | M fill per phase | N fill E1 / K0884 | K-depth fill C/(32⌈C/32⌉) | useful / issued MMA, E1 / K0884 | issued MACs, E1 / K0884 | MMA-free CTAs, E1 / K0884 |
|---|---|---|---|---|---|---|
| (1,32,32,32,16,3) | 1024/1024 = 1.000 | 16/128 = 0.125 / 16/64 = 0.25 | 1.00 | 12.5% / 25.0% | 37.7 M / 18.9 M | 0 / 0 |
| (1,79,9,8,24,3) | 711/768 = 0.926 | 0.1875 / 0.375 | 0.25 | 4.3% / 8.7% | 28.3 M / 14.2 M | 0 / 0 |
| (6,21,12,128,24,3) | 1512/1536 = 0.984 | 0.1875 / 0.375 | 1.00 | 18.5% / 36.9% | 226.5 M / 113.2 M | 0 / 0 |
| (9,30,103,8,240,1) | 27810/27904 = 0.997 | 240/256 = 0.9375 (both) | 0.25 | 23.4% / 23.4% | 228.6 M / 228.6 M | 1308 / 2616 |

- **Tile-area padding** (1 − M fill × N fill) is 87.5%, 82.6%, 81.5% and 6.6% for E1, and 75.0%, 65.3%, 63.1% and 6.6% for K0884.
- **Useful and issued work.**
  - "Useful" is the dense count N·H·W·R²·C·K MACs: 4.72 M, 1.23 M, 41.8 M and 53.4 M.
  - "Issued" = Σ CTAs × K tiles × kM·kN·32. For shape 3 on E1 that is 12·(16+8+8+4) = 432 tile-steps × 524,288 = 226.5 M.
  - Useful / issued = M fill × N fill × depth fill.
  - Zero-filled border taps (for example the last odd row's r = 0 tap, which reads input row H) count as useful here, so the true fraction is slightly lower.
- **The epilogue does not shrink with N fill.** E1 stages and converts all 128 columns through shared memory, then predicates off 112 of them (shape 1) or 104 (shapes 2-3) at the store.
- **Phase imbalance at R = 3.** Phase-(0,0) CTAs run 4× the K tiles of phase-(1,1) CTAs, so they set the kernel's length.

## 11. Expectations for the pairing (hypotheses, not results)

**Reference numbers.**
- A100 HBM: 1,555 GB/s.
- fp16 tensor peak: 312 TFLOP/s at the 1,410 MHz boost, which is 1,024 MAC/clk/SM. At the locked 765 MHz base, 312 × 765/1410 ≈ 169 TFLOP/s.
- Whether the clock lock also lowers the achievable HBM bandwidth is not established. The floors below assume it does not.
- Compulsory bytes (x + w + y, each once): 205,824, 151,344, 732,672 and 53,844,000 B. At 1,555 GB/s these take 0.13, 0.10, 0.47 and 34.6 µs.

**Hypotheses per shape.**
- **H1. Shapes 1 and 2, both kernels: fixed-latency bound.**
  - Each runs at most 32 CTAs (≤ 0.15 wave), with at most 4 K tiles per CTA and ≤ 0.13 µs of compulsory traffic.
  - The longest CTA's 4 K tiles need at least 4·512 clk = 2.7 µs (E1) or 4·256 clk = 1.3 µs (K0884) at 765 MHz. That assumes the full per-SM tensor rate, which a lone 4-warp CTA is unlikely to reach.
  - Launch, the 2-stage cp.async prologue and the epilogue should dominate. K0884 should be no slower than E1, since it issues half the padded N work.
  - Shape 2 also wastes 75% of every K tile (C = 8).
- **H2. Shape 3: tensor-issue/latency bound on 12 SMs.**
  - The 12 phase-(0,0) CTAs run 16 K tiles each: at least 8,192 clk = 10.7 µs (E1) or 4,096 clk = 5.4 µs (K0884) at 765 MHz.
  - For comparison, the memory floor is 0.47 µs, and all of E1's issued MMA spread over 108 SMs would take 2.7 µs.
  - 81.5% (E1) and 63.1% (K0884) of the issued MMA lands on padding, mostly N: K = 24 on a 128- or 64-wide tile.
  - K0884 should be faster here, unless HMMA.1688 sustains less than half of HMMA.16816's MAC rate per SM (not established).
- **H3. Shape 4: HBM-store bound.**
  - y is 53.4 MB of the 53.8 MB compulsory traffic, a 34.6 µs floor. The issued tensor work is 2.7 µs at base.
  - 75% of y (40.0 MB) is zeros, written by the MMA-free CTAs (§4).
  - Both kernels issue the same MMA work. K0884 launches twice the CTAs (16.2 vs 8.1 waves) and uses 4-byte stores, 4× the store instructions per byte. Whether that costs time while HBM-bound is not established.

**Common to both kernels.** Neither expert adapts its tile to the shape. For K ≤ 24, the 128-wide N tile (E1) is the largest waste; for R = 1, the zero-writing phases are.
