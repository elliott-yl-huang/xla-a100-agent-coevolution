# r03 inspect: f32 2-D forward convolution (v2d_fprop2d_f32)

Expert sources: CUTLASS e13f5cd (`$WORK/xla_a100_v2/src/cutlass`, read-only, untrusted). Training workloads only
(`rounds/r03/manifest.json`); pairing records `rounds/r03/pairing/records/`. Times are cold medians at the A100's base
clock from the pairing records and their ncu CSVs (`rounds/r03/pairing/runs/<wid>/cold_{a,b}_<side>.csv`, 20 calls).

## Expert units: three kinds of arithmetic

| unit | source | arithmetic | tile (CTA / warp / instruction, stages) | result on the training shapes |
|---|---|---|---|---|
| K0891 = example 28 | `examples/28_ampere_3xtf32_fast_accurate_tensorop_fprop/ampere_3xtf32_fast_accurate_tensorop_fprop.cu` | **3xTF32** on tensor cores (`OpMultiplyAddFastF32`, :122) | 128x64x16 / 64x32x16 / 16x8x8, 3 (:81-96) | passes the oracle on the 3 shapes it accepts; fastest side on all 3 |
| K0741, K0751 | `test/unit/conv/device/conv2d_fprop_implicit_gemm_tf32nhwc_tf32nhwc_f32nhwc_tensor_op_f32_sm80.cu:57, :15` | 1xTF32 on tensor cores | 128x128x16 / 64x64x16 / 16x8x8, 3 (optimized and analytic iterators) | fail the oracle (1.16–1.48 × the bound) on every shape they accept |
| K0742, K0743 | `test/unit/conv/device/conv2d_fprop_with_broadcast_simt_sm80.cu:18, :131` | f32 FMA (SIMT), with the family's epilogues (bias-elementwise, identity) | 128x128x8 / 32x64x8, 4 | pass; 2.18× and 2.14× XLA's time |
| K0752 | `test/unit/conv/device/conv2d_fprop_implicit_gemm_f32nhwc_f32nhwc_f32nhwc_simt_f32_sm80.cu:61` | f32 FMA (SIMT) | 128x128x8 / 64x32x8, 4 | passes; 1.07–3.54× XLA's time |

**Example 28's mechanism.** `DefaultConv2dFprop` with f32 NHWC activations, filters and output (:64-72), the optimized
iterator, a `LinearCombination` epilogue, and the math operator `OpMultiplyAddFastF32`. The warp-level operator
(`include/cutlass/gemm/warp/mma_tensor_op_fast_f32.h`) converts every f32 fragment into a TF32 "big" part and a TF32
"small" remainder in registers (`NumericConverterFastF32`, :104-139; rounding: big toward zero, small to half-ulp, :256-266)
and issues three TF32 `mma.sync` per fragment pair, small·big, big·small and big·big, accumulating in f32
(:366-370; the small·small product, :373, only for the 4xTF32 variant). Products of 11-bit significands are exact in
f32, so the error is that of the two roundings of the small parts and the dropped small·small term, a few f32 units of
roundoff. The same file builds a 1xTF32 kernel with plain `OpMultiplyAdd` for comparison (:127-141). One kernel, no
workspace, channels-last end to end. It refuses the bias-ReLU and residual epilogue kinds of the family (the wrapper
implements the plain epilogue only) and C = 62 (its 128-bit accesses need C to be a multiple of 4).

What the set of units shows: on Ampere, the only way the library's authors reach tensor-core speed at f32 accuracy is
the split arithmetic; 1xTF32 is faster but not accurate enough for this contract, and FMA is accurate but slow.

## XLA v3 on the same shapes

| workload (normal) | XLA µs | XLA kernels: layout + cuDNN FMA kernel | example 28 µs | r_fast |
|---|---|---|---|---|
| 16x28x28x64x64x3x3 s1 | 122.4 | transposes 5.3 + 10.5 + 9.3; Winograd tiles 6.2 + `scudnn_winograd_128x128…tile148t` 91.1 | 66.0 | 1.856 |
| 16x56x56x64x128x3x3 s2 | 262.7 | transposes 5.8 + 20.8 + 13.8; offsets 5.1 + `scudnn_128x128_relu_small_nn` 217.3 | 114.1 | 2.303 |
| 16x56x56x64x64x3x3 s1 | 307.8 | transposes 5.4 + 21.2 + 21.4; Winograd tiles 6.2 + `scudnn_winograd_128x128…tile148t` 253.8 | 216.7 | 1.421 |

XLA gives f32 convolutions NCHW (`bf01_oi01->bf01`) and runs cuDNN's FMA engines: precision HIGHEST excludes TF32
(`xla/backends/gpu/autotuner/cudnn.cc:335-340`), and the engine filter then drops every tensor-core engine
(`xla/stream_executor/cuda/cuda_dnn.cc:2712-2735`). cuDNN has no split-precision engine. Torch's cuDNN path (no TF32
either) is slower than XLA on all three (128.3, 741.0, 626.3 µs: Winograd or FFT engines, after an NHWC→NCHW transpose).

**Mechanism difference (one sentence).** The expert computes the f32 convolution on tensor cores by splitting each
operand into two TF32 parts in registers and issuing three MMAs per product, at f32-level accuracy; XLA, held to f32
arithmetic by precision HIGHEST, can only choose among cuDNN's CUDA-core kernels.
