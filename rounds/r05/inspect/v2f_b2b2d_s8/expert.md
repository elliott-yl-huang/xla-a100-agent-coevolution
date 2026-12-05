# v2f_b2b2d_s8: inspection notes (round r05, training data only)

Contract (`tools/harness/workloads_v2.py`, B5 int8 pairs): `[N, H, W, C, K0, K1, s0, s1]`; a 3x3 convolution (padding 1) of
s8 `x` with s8 `w0`, then `h = sat8(rne(relu(2^-s0 acc0 + b0)))`, then a 1x1 convolution of `h` with s8 `w1`, then
`y = sat8(rne(relu(2^-s1 acc1 + b1)))`; exact integer arithmetic (f32 is exact at these sizes). Training shapes:
`[32, 56, 56, 64, 64, 128, 12, 9]` and `[32, 56, 56, 64, 64, 256, 12, 9]`, normal kind only.

## Expert (CUTLASS e13f5cd, example 13; untrusted, read-only)

Units: `E_cutlass13_s8_conv_rf` (`examples/13_two_tensor_op_fusion/fused_two_convs_s8_sm80_rf.cu`, the fused variant after
`run_nonfused_*`), `E_cutlass13_s8_conv_shmem` (`fused_two_convs_s8_sm80_shmem.cu:145-183`). Wrappers:
`inputs/expert_wrappers/v2/gen_b5_examples.py` (`v2ex13conv`, C1 given as a full matrix: smoke defect 5).

- **One kernel for both convolutions** (`B2bImplicitGemmConvolution`): an implicit-GEMM fprop for conv 0 whose output
  tile stays on chip and is the A operand of conv 1 (a 1x1 convolution is a GEMM over the same pixels).
- **Tiles.** RF-resident unit: threadblock 64x64x64 / warp 16x64x64 for conv 0 and 64x128x64 / 16x128x64 for conv 1
  (each warp owns all 64 channels of `h` for its 16 pixels, so `h` never leaves registers); shared-memory unit
  (`:159-163`): 64x64x64 / 32x32x64 and 64x256x64 / 64x64x64, with `SmemAccumulator = true` (`:183`): conv 0's
  accumulator tile is staged in shared memory, which allows K1 = 256 (the RF unit refuses K1 = 256: pairing record).
- **Instruction.** `InstructionShape 16x8x32`: `mma.sync` s8 x s8 -> s32 (IMMA) on tensor cores.
- **Layouts.** `TensorNCxHWx<32>` activations and `TensorCxRSKx<32>` filters (32-channel interleaving, the layout IMMA
  loads want). The harness prepares these layouts in setup (untimed); XLA receives NHWC / OHWI.
- **Epilogues.** Conv 0: `LinearCombinationRelu` with `ScaleType::OnlyAlphaScaling` (alpha 2^-s0) and the built-in per-
  channel bias; conv 1: `LinearCombinationRelu` with C1 as the source (beta 1). The int8 conversion is
  `NumericConverter<int8_t, float, round_to_nearest>`: `cvt.rni.sat.s8.f32` (`include/cutlass/numeric_conversion.h:168`),
  round to nearest even with saturation, exactly the contract's `sat8(rne(.))`.
- What it computes beyond the bare operator: both requantizing epilogues and the second convolution.

## XLA v4 (pairing session, `rounds/r05/pairing/runs/<wid>/cold_*_xla.csv`, ncu, base clocks, cold medians)

Compile record `artifacts/compile/cfc8d7d27d82e099a62105fa6140147b/program/` (shape K1 = 128). The frontend states each
requantization as `convert<s8>(clip(round_nearest_even(relu(2^-s acc + b)), -128, 127))` around f32 convolutions of
converted s8 operands (`dump/*before_optimizations.txt`). XLA folds the converts, the scale (`conv_result_scale`
2^-12), the bias and the ReLU into `__cudnn$convBiasActivationForward` with **s8 inputs and an f32 output** (layout
b01f_o01i->b01f, algo 17), and requantizes each output in a separate loop fusion.

| Kernel (K1 = 128) | us | K1 = 256 |
|---|---|---|
| `wrapped_convert` (b1 s8 -> f32) | 4.3 | 4.6 |
| cuDNN `computeOffsetsKernel` (x2) | 5.2 | 5.1 |
| conv 0: `_5x_cudnn_ampere_fp32_icudnn_int8x4_128x64_sliced1x2_..._nhwc_tn_v1` | 232.1 | 232.3 |
| `loop_convert_fusion_1` (requantize h: round, clamp, convert) | 26.6 | 26.6 |
| conv 1: `_5x_cudnn_ampere_fp32_icudnn_int8x4_128x128_..._nhwc_tn_v1` | 85.9 | 154.8 |
| `loop_convert_fusion` (requantize y) | 49.7 | 95.8 |
| **sum** (pairing t_us: 409.1 / 524.4) | 403.8 | 519.3 |
| expert (one kernel): RF / shmem | 135.6 / 251.4 | — / 265.2 |

The cuDNN kernels are the non-vectorized int8x4 family with an f32 output (conv 0 runs at about 32 TOPS: 7.4 Gop in
232 us); the expert's single kernel does both convolutions in 136 us.

**Mechanism difference.** The expert runs both convolutions on IMMA tensor cores in one kernel with the requantization
in registers; XLA runs each convolution as a cuDNN int8x4 kernel with an f32 output (the requantization is not folded
into the convolution, so the s8-output, int8x32-vectorized path is not formed) and requantizes in separate kernels
through f32 intermediates (25.7 MB and 51.4 MB at K1 = 128).

**Decision point.** `FuseConvertToS8` (`xla/backends/gpu/transforms/cudnn_fused_conv_rewriter.cc:1457`, e605e44) folds
`convert<s8>(clamp(-128, gte(conv), 127))` (or `convert<s8>(gte(conv))`) into an s8-output convolution; the
`round-nearest-even` between the convolution and the clamp makes the match fall to the "s8->f32 conv" case. Experiment X2
(`tacc/steps/r05_x2_requant.sh`, node step 260b) compiles the module without the explicit round.
