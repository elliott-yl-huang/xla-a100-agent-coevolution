# fam11 (attention prefill forward, fp16): the XLA side (v3)

Round r03, stage S2 (Inspect). Written 2026-11-29. XLA v3 = `aea7e3a5cf6b` (snapshot `v3`), the version the pairing ran. v3 differs from v1 only by r01's sibling multi-output fusion of Triton softmax fusions (it needs two softmax users; this program has one) and r02's TF32 rule for convolutions (no convolution here); the S9 rerun will show whether fam11's program is identical across versions. All times are kernel times at the A100's base clock (765 MHz), cold caches, median of 20 calls over both ABBA halves, from the round's pairing records (job 3621436).

Evidence files:
- `rounds/r03/inspect/fam11/xla_v3/<shape>/`: copies of the compile records named in `xla_v3/PROVENANCE.txt` (`optimized_hlo.txt`, `dump/*before_optimizations.txt`, `dump/*.ptx`, buffer assignment);
- `rounds/r03/pairing/runs/fam11__<shape>__normal/cold_{a,b}_xla.csv`: per-kernel times.

## 1. What XLA receives (P0, fixed frontend)

`artifacts/mlir/x64_prec-highest_sdpa-ref/fam11/<shape>/w.mlir` (`tools/harness/workloads.py`), op by op: `q' = q / f16(sqrt(128))` in fp16; `s = dot(q', kᵀ)` with an **fp16 result**; `p = f16(softmax(f32(s)))` (reduce max, subtract, exp, reduce add, divide); `o = dot(p, v)` with an fp16 result; both dots at precision HIGHEST. `rounds/r03/inspect/experiments/make_modules.py` rebuilds this text byte for byte for all four shapes (`--check-orig`).

## 2. What XLA generates: 3 kernels, every shape

| # | Kernel | Computes | Reads | Writes |
|---|---|---|---|---|
| 1 | `gemm_fusion_dot.2` (`__triton_nested_gemm_fusion`) | s = (q·c)·kᵀ, c = 0.088379 folded into the operand | q, k | s: fp16 [B·H, S, S] |
| 2 | `fusion.6` or `fusion.7` (`__triton`) | convert, row max, subtract, exp, row sum, divide, convert | s | p: fp16 [B, H, S, S] |
| 3 | `gemm_fusion_dot.3` (`__triton_nested_gemm_fusion`) | o = p·v | p, v | o |

- Two sequence x sequence fp16 tensors, s and p, go through global memory: four passes of B·H·S²·2 bytes (write s, read s, write p, read p). The expert makes none (`expert.md` §5).
- The softmax was made a `__triton` fusion by `triton-softmax-rewriter` (P2) and was not fused into either GEMM: a GEMM fusion holds a dot and elementwise neighbours, and no fusion kind holds dot, row reduction and dot (r01 `inspect/fam20/xla.md` §3, gap r01-g3).
- XLA has a backend that computes this subgraph in one kernel: the cuDNN flash-attention custom call `__cudnn$fmhaSoftmax` (`xla/service/gpu/cublas_cudnn.h:221-222`), compiled into a cuDNN graph by `BuildGraphForCustomCallToForwardFMHA` (`xla/backends/gpu/transforms/cudnn_custom_call_compiler.cc:106-207`). **Nothing in the pipeline produces it from a dot-softmax-dot subgraph**: only a frontend that emits the custom call reaches it (JAX's `jax.nn.dot_product_attention(implementation="cudnn")`). The option of a former rewriter is reserved in the pinned proto, `reserved "xla_gpu_enable_cudnn_fmha"` (`xla/xla.proto:2114`).

## 3. Configurations (P4)

| Shape | GEMM s: tile, warps, stages, grid | softmax: tile, warps, grid | GEMM o: tile, warps, stages, grid |
|---|---|---|---|
| 1x32x2463 | [1,128,128], 4, 4, 12800 | [1,1,4096], 4, 78816 | [1,128,128], 4, 4, 640 |
| 3x8x233 | [1,128,128], 4, 4, 96 | [1,1,16,256], 4, 360 | [1,64,128], 4, 3, 96 |
| 4x6x2048 | [1,128,128], 4, 4, 6144 | [1,1,1,2048], 4, 49152 | [1,128,128], 4, 4, 384 |
| 4x32x2871 | [1,128,128], 4, 4, 67712 | [1,1,4,4096], 8, 91904 | [1,64,128], 4, 3, 5760 |

- The GEMM tiles were autotuned by measurement (2 cache entries per compile). The softmax tile is the cost model's first choice (default `xla_gpu_fusion_autotune_top_k_configs` = 1; r01 gaps r01-g2 and r01-g4).
- The softmax tile's row length is S padded to a power of two: 4096 for S = 2463 (40% of the tile is padding) and for S = 2871 (30%).

## 4. Kernel times and what they imply

| Shape | GEMM s | softmax | GEMM o | Total µs | FA2 µs | XLA / FA2 | S x S tensor | softmax read + write | GEMM o rate |
|---|---|---|---|---|---|---|---|---|---|
| 1x32x2463 | 864.8 | 704.7 | 869.8 | 2439.3 | 954.6 | 2.56 | 388 MB | 1.10 TB/s | 57 TFLOP/s |
| 3x8x233 | 15.3 | 16.9 | 17.6 | 49.8 | 47.5 | 1.05 | 2.6 MB | (L2-resident) | 19 TFLOP/s |
| 4x6x2048 | 368.8 | 549.1 | 214.0 | 1131.9 | 494.5 | 2.29 | 201 MB | 0.73 TB/s | 120 TFLOP/s |
| 4x32x2871 | 4606.8 | 5316.6 | 4336.6 | 14260.0 | 4968.1 | 2.87 | 2110 MB | 0.79 TB/s | 62 TFLOP/s |

Derived (rates from 2·B·H·S²·D flops per GEMM; the A100's fp16 tensor peak at 765 MHz is about 169 TFLOP/s; HBM2 peak 1.555 TB/s):
- **At S = 2048 the S x S traffic is most of the gap.** Both GEMMs do the same flops, but GEMM s takes 155 µs longer than GEMM o, the time to write 201 MB at 1.3 TB/s; the softmax kernel moves 403 MB in 549 µs. GEMM o alone (214 µs, 71% of the base-clock peak) shows XLA's tensor-core code is not the problem: two such GEMMs (428 µs) are less than FA2's whole kernel (494.5 µs).
- **At S = 2463 and 2871 a second cause adds to it: rows of S x S that are not 16-byte aligned.** S·2 bytes is not a multiple of 16, so XLA's kernels that touch s or p fall back to 2-byte accesses (PTX of the 2463 and 2871 programs): GEMM s stores with 128 scalar `st.global` per thread (16 `st.global.v4` at S = 2048), the softmax loads and stores with 32 to 64 scalar instructions per thread (v4 at S = 2048), and GEMM o reads p with 32 scalar `ld.global` per thread instead of `cp.async`. GEMM o then runs at 57 to 62 TFLOP/s, half its rate at S = 2048. The expert's accesses run along D = 128 and are 16-byte vectors at every S (`expert.md` §3).
- **At S = 233 traffic does not matter** (2.6 MB stays in the 40 MB L2). XLA's three kernels and the expert's two (split-KV and its combine) are equally slow; cuDNN's single kernel is 2.36 x faster than XLA. That is the unreadable part of the gap.

## 5. Generated code (P5)

Counts per thread in `xla_v3/<shape>/dump/*.ptx`:

| Kernel | S = 2048 | S = 2463 | S = 2871 | S = 233 |
|---|---|---|---|---|
| GEMM s | 64 `mma.sync`, 42 `cp.async`, 16 `st.global.v4` | 64, 42, 128 scalar `st.global` | 64, 32, 128 scalar | 64, 32, 128 scalar |
| softmax | 2 `ld.global.nc.v4`, 2 `st.global.v4`, 32 `ex2` | 32 scalar loads, 32 scalar stores | 64, 64 | 32, 32 |
| GEMM o | 64 `mma.sync`, 45 `cp.async`, 0 `ld.global` | 64, 22, 32 scalar `ld.global` | 64, 24, 32 | 64, 24, 32 |

The GEMMs use tensor cores (`mma.sync` m16n8k16) with `cp.async` staging where alignment allows, as the expert does.

## 6. Not established here

- Whether XLA's cuDNN flash-attention path compiles and runs this contract on the A100, and how fast: experiment X1 (`rounds/r03/inspect/experiments/`, job 3621871).
- Whether moving the softmax's division after the second product lets XLA keep p out of memory: experiment X2.
- How much of the softmax kernel's time a measured tile recovers: experiment X3 (r01's tuning opportunity T1 on this family).
- How the misaligned rows split between the GEMMs' and the softmax's time: no experiment yet. Padding S to a multiple of 8 inside XLA would be a layout change of its own; not proposed.
