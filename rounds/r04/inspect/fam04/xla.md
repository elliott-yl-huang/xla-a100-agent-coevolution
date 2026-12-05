# fam04 (f32 GEMM at f32 accuracy): what XLA v4 does

Sources:
- `xla_v4/<shape>/`: the pairing's compile artifacts (`xla_v4/PROVENANCE.txt`);
- kernel times: `../../pairing/runs/fam04__<shape>__normal/cold_a_xla.csv`, median of 10 calls, base clock (765 MHz);
- the v4 source reading: `xla_source_v4.md`.

Shapes are M x N x K; C [M, N] = A [M, K] @ B [K, N], all f32, row-major. The contract is a relative Frobenius error ≤ 1e-4, so plain TF32 is not allowed.

## 1. The frontend's program

One `stablehlo.dot_general` with `precision = [HIGHEST, HIGHEST]` and no algorithm (`../experiments/exported/fam04/<shape>/w.mlir`). In HLO this is `operand_precision={highest,highest}`, algorithm `ALG_UNSET`.

## 2. Kernels per call (v4)

| Shape | Backend | Kernel | Tile (M x N), warps, stages | Grid | µs | Instructions (PTX) |
|---|---|---|---|---|---|---|
| 1775 x 4322 x 952 | Triton GEMM fusion (`__triton_nested_gemm_fusion`) | gemm_fusion_dot_1 | 128 x 128, 8, 4 | 476 | 1879.4 | 2048 `fma.rn.f32`, 0 `mma`, 48 `cp.async` |
| 3277 x 181 x 51 | cuBLASLt (`__cublas$lt$matmul`, ALG_UNSET, HIGHEST) | ampere_sgemm_128x32_nn | cuBLAS | (2, 103) | 20.2 | SIMT sgemm |
| 43 x 2549 x 28 | Triton GEMM fusion | gemm_fusion_dot_1 | 8 x 256, 2, 1 | 60 | 11.6 | 512 `fma.rn.f32`, 0 `mma` |
| 949 x 25 x 227 | Triton GEMM fusion | gemm_fusion_dot_1 | 16 x 8, 2, 1 | 240 | 14.6 | 256 `fma.rn.f32`, 0 `mma` |

Every shape runs on the FP32 FMA (SIMT) units. At precision HIGHEST with no algorithm, XLA's Triton GEMM emits f32 FMAs, not tensor-core instructions. The autotuner chose cuBLAS for one shape and Triton for three.

## 3. Throughput at the large shape

2 · 1775 · 4322 · 952 = 14.61 GFLOP per call.

| Side | µs | TFLOP/s | Note |
|---|---|---|---|
| XLA v4 (Triton, SIMT) | 1879.7 | 7.77 | 73% of the SIMT peak at the base clock |
| cuBLAS f32 (`torch.matmul`, TF32 off) | 1478.9 | 9.88 | 93% of that peak |
| CUTLASS SIMT, best tile (K0445, 64 x 64) | 1584.5 | 9.22 | |
| CUTLASS 3xTF32 (K0810, alignment 1) | 839.3 | 17.41 | above the SIMT peak: only tensor cores can do this |

The A100's FP32 SIMT peak is 19.5 TFLOP/s at the 1410 MHz boost clock, so 10.6 TFLOP/s at the 765 MHz base clock the timing protocol locks. TF32 tensor cores give 156 TFLOP/s at boost, 84.6 at base; 3xTF32 does 3 TF32 products per f32 product, so about 28 TFLOP/s at base before overheads.

This splits the gap at 1775 x 4322 x 952 into two parts:
1. **Mechanism** (readable): a SIMT FP32 kernel against the expert's 3xTF32 tensor-core kernel. The expert splits each f32 operand into a TF32 "big" part and a TF32 "small" remainder and sums big·big, big·small and small·big on tensor cores (`expert.md`). That is about 1.8 to 2.2 x at equal efficiency.
2. **Code quality of XLA's SIMT kernel**: 1.27 x behind cuBLAS's SIMT sgemm at the same shape. That would be autotuning or Triton's FMA code generation. Two tests: whether XLA's own cuBLAS path is faster (experiment F1), and the autotuner's records (`dump/*autotune_results.pbtxt`).

## 4. Small shapes

At 43 x 2549 x 28 and 949 x 25 x 227, XLA is the fastest side or ties with it (`../../pairing/pairing_table.json`). With K = 28 or N = 25 the problems are latency-bound. At 3277 x 181 x 51 the 3xTF32 expert is 1.13 x faster than XLA's cuBLAS sgemm (17.9 against 20.2 µs).

## 5. What v4 already has

`xla_source_v4.md`:
- `ALG_DOT_TF32_TF32_F32_X3` is supported on sm_80 for f32 operands and output (`xla/service/algorithm_util.cc:357-361`).
- The Triton dot-algorithm tests exist (`xla/backends/gpu/codegen/triton/dot_algorithms_test.cc`).
- A cuBLAS fallback computes the algorithm as plain f32 (`algorithm_util.cc:64-66`).
- No option maps HIGHEST to an algorithm.

Experiment F2 compiles the same program with the X3 algorithm set. That emulates a compiler rule that picks it, and measures whether XLA's Triton emission of 3xTF32 reaches the expert's time.
