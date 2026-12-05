# r03 inspect: 3-D forward convolution (v2d_fprop3d_f16f32, v2d_ssr_fprop3d_f16, v2d_fprop3d_f32)

Expert sources: CUTLASS e13f5cd (`$WORK/xla_a100_v2/src/cutlass`, read-only, untrusted). Training workloads only
(`rounds/r03/manifest.json`); pairing records `rounds/r03/pairing/records/`. Times are cold medians at the A100's base
clock from the pairing records and their ncu CSVs (`rounds/r03/pairing/runs/<wid>/cold_{a,b}_<side>.csv`, 20 calls).

## Expert units

**K0269** (v2d_fprop3d_f16f32): `test/unit/conv/device/conv3d_fprop_implicit_gemm_f16ndhwc_f16ndhwc_f32ndhwc_tensor_op_f32_sm80.cu:85-118`,
`TEST(SM80_Device_Conv3d_Fprop_Optimized_ImplicitGemm_…, 128x128_32x4_64x64x32)`, the block the wrapper copies
(`inputs/expert_wrappers/v2/cutlass_conv_v2d_fprop3d_f16f32.cu:85`; the corpus entry's line, 54, falls inside the file's
first test, the analytic one of the same tile: a line-number slip of the corpus, the unit's name is the optimized test). `DefaultConv3dFprop` → `ImplicitGemmConvolution`: f16 NDHWC
activations and filters, **f32 NDHWC output**, f32 accumulators, CTA 128x128x32, warps 64x64x32, `mma.sync` 16x8x16,
4-stage `cp.async` mainloop, optimized iterator, `LinearCombination<float, 4>` epilogue. One kernel, no workspace, no
layout conversion: the activations are read in the frontend's channels-last order and the f32 result is stored by the
epilogue from the f32 accumulators (one rounding, to f32).

**K0432** (v2d_ssr_fprop3d_f16): `examples/25_ampere_fprop_mainloop_fusion/ampere_3d_fprop_mainloop_fusion.cu`
(`DefaultConv3dFpropFusion` → `ImplicitGemmConvolutionFusion`, :122-140): the same tiling (128x128x32, 64x64x32,
16x8x16, 4 stages, optimized iterator, :96-111), NDHWC everywhere (:84-87), f32 output (:82); the per-channel scale,
bias and ReLU of the activations are applied to the A tile inside the mainloop, between the shared-memory load and the
MMA, so the transformed activations are never written to memory.

**K0271, K0274, K0275** (v2d_fprop3d_f32): f32 3-D units (SIMT, and K0275 TF32); the f32 family is the counterexample
class here.

## XLA v3 on the same shapes

| workload (normal) | XLA µs, kernels | cuDNN kernel µs | layout kernels µs | torch µs | best unit µs | label |
|---|---|---|---|---|---|---|
| fprop3d_f16f32 4x16x28x28x64x64 | 189.8, 7 | 105.3 | 84.3 (44%) | 135.5 | K0269 238.0 | gap, unreadable 1.401 |
| ssr_fprop3d_f16 4x16x28x28x32x32 | 114.7, 7 | 53.9 | 60.6 (53%) | 140.1 | ex25 141.2 | parity 0.819 |

XLA's program (optimized HLO of the pairing compiles): the cuDNN call has `dim_labels=bf012_oi012->bf012` (NCDHW).
Kernels per call on fprop3d_f16f32: `wrapped_transpose_1` (filter, 5.8), `wrapped_transpose` (activations to NCDHW, 14.4),
cuDNN's `nchwToNhwcKernel` twice (activations 18.9, filter 7.5), the tensor-core kernel
`sm80_xmma_fprop_implicit_gemm_f16f16_f16f32_f32_nhwckrsc_nhwc_tilesize256x64x32_stage3_warpsize4x1x1_g1_tensor16x8x16`
(105.3), cuDNN's `nhwcToNchwKernel` (18.6) and XLA's `input_transpose_fusion` (back to NDHWC, with the f32 convert,
19.1). The cuDNN workspace is input + output + filter bytes + 16 (13066256), the buffers of its own conversions. On
ssr_fprop3d_f16 the scale-shift-ReLU is fused into XLA's activation transpose (`input_transpose_fusion.1`, 10.2 µs), so
the prologue costs XLA nothing extra; torch runs it as three elementwise kernels (44.2 µs).

**Mechanism difference (one sentence).** cuDNN's Ampere kernel is channels-last like the experts; XLA's layout
assignment hands it NCDHW tensors, so the call is wrapped in four conversions (two by XLA, two by cuDNN) plus cuDNN's
conversion of the output, which the experts and torch do not pay.

The expert units themselves are slower than cuDNN's kernel (K0269 238.0 vs 105.3 µs: a 128x128x32 tile and 4 stages
against cuDNN's 256x64x32): the readable part is the layout, not the tile.
