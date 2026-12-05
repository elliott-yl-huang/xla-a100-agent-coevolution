# fam14 (grouped GEMM, fp16): what XLA v4 does

Sources:
- `xla_v4/<shape>/`: the pairing's compile artifacts, with `optimized_hlo.txt`, `dump/*.ptx` and `dump/*after_optimizations*` (`xla_v4/PROVENANCE.txt`);
- kernel times: the pairing's ncu records, `../../pairing/runs/fam14__<shape>__normal/cold_a_xla.csv`, median of 10 calls, base clock.

Shapes are N x K x M_1 x ... x M_G: A_cat [ΣM, K], B [G, K, N], C_cat [ΣM, N], all fp16.

## 1. The frontend's program

For each group i, the frontend's program (`../experiments/exported/fam14/<shape>/w.mlir`):
1. slices A_cat's rows [o_i, o_i + M_i) and B[i];
2. computes one `dot_general` (f16 x f16 -> f16, precision HIGHEST);
3. concatenates the G results along rows.

The G dots are independent. XLA keeps them as G separate dots: no pass merges dots with different operands and shapes into one.

## 2. Kernels per call (v4)

| Shape | Kernel | What | Tile (M x N), warps, stages | Grid (CTAs) | µs |
|---|---|---|---|---|---|
| 1928 x 728, G = 6 (249, 60, 556, 52, 11, 3) | gemm_fusion_dot_11 | group M = 3 | 8 x 64, 4, 3 | 31 | 13.6 |
| | gemm_fusion_dot_10 | M = 11 | 8 x 64, 4, 3 | 62 | 14.3 |
| | gemm_fusion_dot_9 | M = 52 | 32 x 16, 2, 3 | 242 | 24.6 |
| | gemm_fusion_dot_7 | M = 60 | 32 x 16, 2, 3 | 242 | 26.9 |
| | gemm_fusion_dot_6 | M = 249 | 64 x 128, 4, 3 | 64 | 32.4 |
| | gemm_fusion_dot_8 | M = 556 | 128 x 128, 4, 4 | 80 | 47.0 |
| | wrapped_concatenate | copy of the 6 results into C_cat (3.6 MB) | loop | 3506 | 9.8 |
| 2120 x 1000, G = 4 (1, 5, 1, 25) | input_reduce_fusion | group M = 1 as multiply + reduce over K (Triton `__triton` reduction) | 16 | 133 | 16.7 |
| | gemm_fusion_dot_5 | M = 5 | 8 x 64, 4, 3 | 34 | 16.8 |
| | gemm_fusion_dot_7 | M = 25 | 32 x 16, 2, 3 | 133 | 24.1 |
| | input_concatenate_fusion | the other M = 1 group's multiply + reduce over K = 1000, **inside the concatenate** | input (concatenate root) | 415 | **43.5** |
| 528 x 2000, G = 4 (1, 2, 8, 36) | gemm_fusion_dot_5 | M = 2 | 8 x 64, 4, 3 | 9 | 24.5 |
| | gemm_fusion_dot_1 | M = 8, split-K 2 (f32 partials [2, 8, 528]) | 8 x 64, 4, 3 | 18 | 15.5 |
| | gemm_fusion_dot_2 | M = 36, split-K 2 (f32 partials [2, 36, 528]) | 32 x 16, 2, 3 | 132 | 20.2 |
| | input_concatenate_fusion | the M = 1 group's multiply + reduce over K = 2000, both split-K reductions, and the concatenate | input | 149 | **76.2** |
| 752 x 400, G = 2 (2, 459) | gemm_fusion_dot_2 | M = 2 | 8 x 16, 2, 3 | 47 | 9.5 |
| | gemm_fusion_dot_3 | M = 459 | 64 x 64, 4, 3 | 96 | 17.1 |
| | wrapped_concatenate | copy | loop | 2697 | 8.2 |

The kernel times of the 4 shapes sum to the pairing's XLA time per call: 168.5, 101.2, 136.2 and 34.9 µs.

## 3. Mechanisms

1. **One launch per group, one after another, each filling part of the GPU.**
   - The A100 has 108 SMs. Every group's GEMM except the two M = 52 and 60 kernels at G = 6 launches fewer CTAs than that: 9 to 96 CTAs of 64 to 128 threads.
   - The per-group tile is chosen per dot by the autotuner, so a small group cannot borrow the idle SMs of a large one.
   - Under the timing protocol (kernel time, kernels serialized by ncu), the cost is the sum of the per-group kernels.
2. **A concatenate copy after the GEMMs** (8.2 to 9.8 µs on the shapes without one-row groups). The Triton GEMM fusions write their own buffers; XLA does not place a concatenate's operands in slices of its output.
3. **A group with one row is not a GEMM.**
   - XLA rewrites a dot whose lhs has one row into multiply + reduce over K (the HLO shows `reduce(... dimensions={0})` over a [K, N] product; `xla_v4/528x2000x1x2x8x36/optimized_hlo.txt`, `%fused_concatenate`).
   - Priority fusion then puts that reduce, and at 528 x 2000 the split-K reductions of two other groups, into the concatenate's fusion. Its emitter is the concatenate (input) emitter.
   - In that fusion's PTX, a thread is bounded by the output column (`setp.gt.u32 %p1, %r4, 527`, N = 528) and loops over K. That means one thread per output element of the one-row group, 1000 or 2000 dependent loads and adds each.
   - The result is 43.5 µs of 101.2 at 2120 x 1000 and 76.2 µs of 136.2 at 528 x 2000. At 2120 x 1000 the other one-row group became a separate Triton reduction fusion (16.7 µs), so the placement depends on the fusion order, not on the shape.
   - **Where the rewrite is decided** (v4 source, `git show v4:<file>`):
     - `gpu_compiler.cc:1021` adds `DotStrengthReduction` to the optimization pipeline.
     - In `xla/backends/gpu/transforms/dot_strength_reduction.cc:689-732`, a dot is rewritten when one operand is a vector: here the one-row group after its degenerate dimension is removed. The condition is that `IsMatrixMultiplicationTooSmallForRewriting(..., threshold = 10000000)` holds, or that Triton cannot take the GEMM.
     - The option that switched the rewrite off, `xla_gpu_enable_dot_strength_reduction`, is removed (reserved at `xla/xla.proto:2118`), so no existing option covers it.
     - The later decision, fusing the reduce into the concatenate, is priority fusion's.
4. **Split-K on small groups** (528 x 2000, K = 2000). The f32 partials are reduced inside the same concatenate fusion.
5. **Tensor cores are used.** The Triton GEMM kernels are fp16 mma kernels with f32 accumulation (`__triton_nested_gemm_fusion`). The per-kernel efficiency is not the main loss, the launch structure is: at G = 6 the six GEMMs total 159 µs, while CUTLASS's one grouped kernel takes 59.2 µs and PyTorch's per-group cuBLAS loop takes 119.8 µs.

## 4. The expert, for contrast (`expert.md`)

CUTLASS example 24 runs one persistent kernel, min(tiles, 216) CTAs, that walks the tiles of all groups. It writes each tile directly into C_cat's rows; there is no concatenate. Small groups waste MMA work in 128-row tiles (7.6% and 6.1% useful on the tiny-M shapes), but they share one launch with the large ones.
