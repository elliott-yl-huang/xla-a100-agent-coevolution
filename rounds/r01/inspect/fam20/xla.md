# fam20 (attention forward + backward, fp16): the XLA side (v1)

Round r01, stage S2 (Inspect). Written 2026-11-25. XLA v1 = `openxla/xla@97b8433b` (snapshot `v1`). All times are kernel times at the A100's base clock (`ncu --clock-control base`), cold caches, median of 20 calls, from the round's pairing records (job 3613526, node v330-024).

Evidence files:
- `rounds/r01/inspect/fam20/xla_v1/<shape>/before_optimizations.txt`, `before_config_assignment.txt`, `optimized_hlo.txt`: copies from the compile records named in `xla_v1/PROVENANCE.txt` (`artifacts/compile/<key>/program/`, which also hold the PTX under `dump/`);
- `rounds/r01/pairing/runs/fam20__<shape>__normal/cold_{a,b}_xla.csv`: per-kernel times;
- `rounds/r01/inspect/experiments/deviceless_v1/`: the same modules compiled without a device (job 3613648, `tacc/hlo_opt_cpu.slurm`).

## 1. What XLA receives (P0, fixed frontend)

The contract's module, op by op (`tools/harness/workloads.py`, `AttnBwdModule`): `s = (q·kᵀ)·scale` in fp16, `p = softmax(f32(s))`, `ph = fp16(p)`, `dv = phᵀ·dO`, `dp = f32(dO·vᵀ)`, `ds = fp16(p·(dp - Σ_j dp·p))`, `dq = (ds·k)·scale`, `dk = (dsᵀ·q)·scale`. **The softmax `p` appears once** and has two users, `ph` and `ds` (StableHLO value `%18` of `artifacts/mlir/x64_prec-highest_sdpa-ref/fam20/<shape>/w.mlir`).

## 2. What XLA generates: 7 kernels, every shape

| # | Kernel | Computes | Reads from memory | Writes |
|---|---|---|---|---|
| 1 | `gemm_fusion_dot.5` (Triton GEMM) | s = q·kᵀ·scale | q, k | s: fp16 [B·H, S, S] |
| 2 | `gemm_fusion_dot.7` (Triton GEMM) | dp = dO·vᵀ | dO, v | dp: fp16 [B·H, S, S] |
| 3 | `fusion.12` (`__triton`) | softmax(s), then ds = p·(dp - Σ dp·p) | s, dp | ds: fp16 [B, H, S, S] |
| 4 | `gemm_fusion_dot.8` or cuBLASLt | dq = ds·k·scale | ds, k | dq |
| 5 | `gemm_fusion_dot.9` (Triton GEMM) | dk = dsᵀ·q·scale | ds, q | dk |
| 6 | `fusion.14` (`__triton`) | **softmax(s) again**, ph = fp16(p) | s | ph: fp16 [B, H, S, S] |
| 7 | `gemm_fusion_dot.6` (Triton GEMM) | dv = phᵀ·dO | ph, dO | dv |

(The two `__triton` fusions are named `fusion.11`/`fusion.14` at S = 139 and `fusion.14`/`fusion.16` at S = 199.)

- Four sequence x sequence fp16 tensors go through global memory: s, dp, ds, ph. At 4x6x2048x2048 each is 201 MB.
- Kernels 3 and 6 hold the same softmax instructions (`fused_computation.3` and `.5` in `optimized_hlo.txt`: convert, reduce-max, subtract, exponential, reduce-add, divide). Both read `gemm_fusion_dot.5` directly, and both produce an fp16 tensor of the same shape.
- Buffer sizes at the largest shape, per kernel: kernel 3 reads 402 MB and writes 201 MB; kernel 6 reads 201 MB and writes 201 MB.

## 3. Where the two softmax kernels come from (P2, P3)

1. `triton-softmax-rewriter` (P2, `xla/backends/gpu/transforms/softmax_rewriter_triton.cc`) turns the softmax into a `__triton` fusion with one output, p in f32.
2. `priority-fusion` (P3, `priority_fusion.cc:756-783`) finds that this fusion can be fused into **all** of its users and does so, which copies the softmax into each user (`CalculatePriorityForFusibleProducer`). Its Triton multi-output path (`:786-808`, behind `xla_gpu_unsupported_enable_triton_multi_output_fusion`) is only a fallback for a producer that cannot be fused into all users, so it is never reached here.
3. `multi_output_fusion` (P3, `multi_output_fusion.cc`) merges sibling fusions that read the same operand, "because common input parameters have to be read only once" (`multi_output_fusion.h:73-74`), but only loop and input fusions: `IsFusibleAsMultiOutputFusionRoot` refuses custom fusions (`xla/service/gpu/gpu_fusible.cc:920-937`: "Custom fusions cannot be fused with anything"), and generic Triton fusions are custom fusions. So the two siblings stay apart.
4. The emitter side exists: the block-level (Triton) emitter can tile a fusion with several outputs of one shape (`TilingSpace::InitializeDimensionsForSameShapeMultiOutputFusion`, `xla/codegen/tiling/tiling_space.cc:605-634`), but only behind `xla_gpu_experimental_enable_same_shape_multi_output_fusion` (default false, `:655-666`), and no pass builds such a fusion out of Triton fusions.

Without the device (job 3613648): the default compile reproduces these 7 kernels and their `__triton` tile shapes; both multi-output options together change nothing; switching `triton-softmax-rewriter` off gives 8 kernels (two reductions, one multi-output input fusion for ph and Σ dp·p, one loop fusion for ds), which read s four times.

## 4. Configurations (P4)

Tile shapes of the two `__triton` fusions come from the cost model's first choice, during priority fusion; they are not measured. `xla_gpu_fusion_autotune_top_k_configs` defaults to 1, and with 1 the configuration assigner leaves generic Triton fusions as they are (`config_assigner_pass.cc:193-211`). The GEMMs are autotuned by measurement (5 cache entries per compile).

| Shape | ds fusion: tile, warps, grid | ph fusion: tile, warps, grid | GEMM tiles chosen by the autotuner |
|---|---|---|---|
| 1x8x139x139 | [2,1,256], 2, 556 | [1,8,256], 4, 144 | s, dp: [1,64,64] 4 warps; others [1,16,32] 2 warps |
| 3x16x199x199 | [1,2,8,256], 4, 600 | [1,1,4,256], 2, 2400 | s, dp: [1,128,128]; dq: [1,128,128] 8 warps; dk, dv: [1,64,64] 2 warps |
| 2x8x571x571 | [2,8,1,1024], 8, 571 | [1,1,8,1024], 8, 1152 | all [1,64,128] 4 warps |
| 4x6x2048x2048 | [1,1,8,2048], 8, 6144 | [1,1,1,2048], 4, 49152 | [1,128,128] 4 warps, 4 stages; dq: cuBLASLt |

The tile of the reduction dimension is always the padded row length (256, 256, 1024, 2048); the number of rows per CTA varies between 1 and 16 with no visible rule across shapes.

## 5. Kernel times

| Shape | s | dp | ds fusion | dq | dk | ph fusion | dv | Total µs | Softmax kernels' share |
|---|---|---|---|---|---|---|---|---|---|
| 1x8x139x139 | 8.4 | 8.3 | 7.9 | 10.2 | 11.4 | 8.5 | 11.5 | 66.1 | 25% |
| 3x16x199x199 | 21.9 | 21.4 | 28.7 | 24.5 | 24.4 | 16.7 | 24.5 | 162.0 | 28% |
| 2x8x571x571 | 34.9 | 34.2 | 91.7 | 41.4 | 42.1 | 39.4 | 41.8 | 325.6 | 40% |
| 4x6x2048x2048 | 334.8 | 326.2 | 727.9 | 208.3 | 202.4 | 548.1 | 202.8 | 2550.5 | 50% |

At the largest shape: the five GEMMs take 1274 µs together, the two softmax kernels 1276 µs. The ph fusion moves 402 MB in 548 µs and the ds fusion 603 MB in 728 µs, both about 1.2 to 1.4 µs per MB. The GEMMs that only read a sequence x sequence operand (dq, dk, dv) take about 1.0 µs per MB read.

## 6. Generated code (P5), largest shape

Counts in `artifacts/compile/5d1fbacc072e3a95c8b7f1598f95adda/program/dump/*.ptx`:

| Kernel | `mma.sync` | `ldmatrix` | `cp.async` | `bar.sync` | `shfl.sync` | `ex2.approx` | Loads and stores per thread |
|---|---|---|---|---|---|---|---|
| each Triton GEMM | 64 | 24 | 45 | 8 | 0 | 0 | shared-memory staging; 16 `st.global` |
| ds fusion (`fusion_12`) | 0 | 0 | 0 | 11 | 192 | 64 | 16 `ld.global.nc.v4.b32`, 8 `st.global.v4.b32` |
| ph fusion (`fusion_14`) | 0 | 4 | 0 | 7 | 14 | 32 | 2 `ld.global.nc.v4.b32`, 2 `st.global.v4.b32` |

- The GEMMs use tensor cores with `cp.async` staging, as the expert does.
- The softmax kernels load and store 16 bytes (8 fp16 values) per instruction. Work per thread: ph fusion 16 elements (128 threads, one row of 2048 per CTA); ds fusion 64 output elements and 128 input elements (256 threads, 8 rows per CTA, two inputs).
- Row reductions use warp shuffles and shared memory between `bar.sync` barriers. The ph fusion also passes its loaded tile through shared memory once (`st.shared`, then `ldmatrix`), a layout change of Triton's.

## 7. Not established here

- Whether another tile shape for the `__triton` fusions is faster on the A100: experiment `topk8` (pending, job 3613627).
- Whether the native emitters do better without the Triton softmax rewriter: experiment `no_softmax_rewriter` (pending, job 3613628).
- How the time splits between memory traffic and computation inside the softmax kernels: experiment `p_once_barrier` (pending, job 3613628) computes the softmax once and pays for it with a 402 MB f32 intermediate.
