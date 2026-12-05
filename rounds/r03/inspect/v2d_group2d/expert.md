# r03 inspect: grouped convolution (v2d_group2d_f16, v2d_group2d_f16f32)

Expert sources: CUTLASS e13f5cd (`$WORK/xla_a100_v2/src/cutlass`, read-only, untrusted). Training workloads only
(`rounds/r03/manifest.json`); pairing records `rounds/r03/pairing/records/`. Times are cold medians at the A100's base
clock from the pairing records and their ncu CSVs (`rounds/r03/pairing/runs/<wid>/cold_{a,b}_<side>.csv`).

## Expert units: the configurations CUTLASS tests on Ampere

All eight units are instantiations of one kernel, `DefaultConv2dGroupFprop` → `ImplicitGemmConvolution`
(`test/unit/conv/device/group_conv2d_fprop_implicit_gemm_f16nhwc_f16nhwc_f16nhwc_tensor_op_f32_sm80.cu`), f16 NHWC
activations, filters (KRSC) and output, f32 accumulators, `mma.sync` 16x8x16 (`OpMultiplyAdd`), `cp.async` multistage
mainloop, 128-bit epilogue stores (`LinearCombination<ElementC, 128 / sizeof_bits<ElementC>>`).

| unit | file:line | group mode | iterator | CTA tile | warp tile | stages |
|---|---|---|---|---|---|---|
| K0874 | :17 | kSingleGroup | Analytic | 128x128x64 | 64x64x64 | 3 |
| K0877 | :214 | kSingleGroup | Analytic | 128x128x64 | 64x64x64 | 2 |
| K0879 | :313 | kSingleGroup | Optimized | 128x128x64 | 64x64x64 | 3 |
| K0880 | :363 | kSingleGroup | Optimized | 64x64x64 | 32x32x64 | 3 |
| K0881 | :413 | kSingleGroup | Optimized | 64x64x64 | 32x32x64 | 2 |
| K0878 | :115 | kMultipleGroup | Analytic | 128x128x64 | 64x64x64 | 3 |
| K0882 | :164 | kMultipleGroup | Analytic | 64x64x64 | 32x32x64 | 3 |
| K0875 | :264 | kMultipleGroup | Analytic | 64x64x64 | 32x32x64 | 2 |

What varies: the group mode, the iterator (analytic or precomputed "optimized" offsets; the optimized iterator only
supports kSingleGroup, `include/cutlass/conv/conv2d_problem_size.h:455-459`), the CTA tile (128 or 64 square, K tile
always 64) and the pipeline depth (2 or 3). What never varies: NHWC everywhere, f32 accumulation, the 16x8x16 MMA,
one kernel per convolution, no workspace.

**Work decomposition.** Implicit GEMM with M = N·P·Q output pixels, N = K output channels, and a reduction of
R·S·(C/groups) per output. A CTA's N tile is mapped to its group: `group_idx = tile_n · kN / k_per_group`, and the A
(activation) iterator starts at column `group_idx · channels_per_group`
(`include/cutlass/conv/kernel/implicit_gemm_convolution.h:299-304`), so a CTA reads only its group's input channels
directly from the NHWC tensor; no channel slice is copied anywhere. Mainloop iterations: R·S·⌈C_g / 64⌉
(`conv2d_problem_size.h:442, 459`).
- kSingleGroup needs k_per_group to be a multiple of the CTA's N (one CTA covers part of one group); kMultipleGroup
  needs the CTA's N to be a multiple of k_per_group (one CTA covers several whole groups, and the analytic iterator
  multiplies the mainloop by kN / k_per_group, `conv2d_problem_size.h:443-446`). `can_implement` refuses otherwise
  (`include/cutlass/conv/device/implicit_gemm_convolution.h:145-173`): this is why each training shape is run by a
  subset of the units (the refusals in the pairing records).

**Reductions and precision.** f32 accumulators over R·S·C_g, converted to f16 by the epilogue (one rounding).

**Example 42** (K0300, `examples/42_ampere_tensorop_group_conv/ampere_tensorop_group_conv.cu`, the f16→f32 family's
expert): the same kernel template (`DefaultConv2dGroupFprop`, :112-147; 64x64x64 CTA tile, 32x32x64 warps, 3 stages, analytic iterator, single- or multiple-group) with an f32 output (`ElementOutput = float`, :75).

## XLA v3 on the same shapes

XLA calls cuDNN's grouped forward on the NHWC tensors (`__cudnn$convForward`, `dim_labels=b01f_o01i->b01f`,
`feature_group_count=G`; no layout kernels), and the autotuner picks the engine:

| workload (normal) | per group C→K | XLA engine, workspace | XLA kernels | XLA µs | torch µs | best unit µs | label |
|---|---|---|---|---|---|---|---|
| 32x28x28x256x512 g2 | 128→256 | 45, 38535200 B | 6 | 358.1 | 359.6 | K0879 271.3 | gap, readable 1.320 |
| 32x28x28x256x256 g2 | 128→128 | 22, 0 | 1 | 128.4 | 216.0 | K0879 141.6 | parity 0.907 |
| 32x56x56x256x256 s2 g2 | 128→128 | 22, 0 | 1 | 133.3 | 329.3 | K0879 145.1 | parity 0.919 |
| 32x28x28x256x256 g4 | 64→64 | 22, 0 | 1 | 84.4 | 84.3 | K0880 121.2 | parity 1.001 |
| 32x28x28x256x256 g8 | 32→32 | 22, 0 | 1 | 80.5 | 80.0 | K0882 235.2 | parity 1.007 |
| 32x56x56x128x128 g2 | 64→64 | 22, 0 | 1 | 158.4 | 157.2 | K0880 236.7 | parity 1.008 |
| 32x56x56x128x128 g4 | 32→32 | 22, 0 | 1 | 147.9 | 147.1 | K0882 460.8 | parity 1.005 |
| 32x56x56x128x128 g8 | 16→16 | 22, 0 | 1 | 176.6 | 176.3 | K0882 849.1 | parity 1.002 |
| f16f32: 32x56x56x128x128 g2 | 64→64 | 22, 0 (+ f32 convert) | 2 | 220.8 | 267.6 | ex42 276.0 | parity 0.825 |

Engine 22 is a single NHWC grouped kernel (`sm80_xmma_fprop_implicit_gemm_…_nhwckrsc_nhwc_…`, 128.4 µs on the
128→128 g2 shape). On the 128→256 g2 shape, engine 45 runs the grouped convolution as one dense convolution per group:
per group `nhwcSliceCKernel` copies the group's 128 input channels out (20.7 / 21.2 µs), a dense kernel
`cutlass_tensorop_f16_s16816fprop_optimized_f16_128x128_32x3_nhwc_align8` runs (122.4 / 123.0 µs), and a second
`nhwcSliceCKernel` writes its 256 output channels into the output (35.5 / 35.2 µs). The workspace is exactly the two
gathered buffers (input 12845056 + output 25690112 + 32 bytes). Copies are 112.6 µs of 358.0 (31%); the two dense
kernels alone (245.4 µs) are faster than K0879's whole call (271.3 µs). Torch's cuDNN call runs the same six kernels
(359.5 µs).

**Mechanism difference (one sentence).** For this shape cuDNN's chosen engine gathers each group's channels into
contiguous buffers and scatters the results back, while the expert maps CTAs to groups and reads and writes the NHWC
tensors in place.

**Not established here.** Whether the autotuner had a direct engine for the 128→256 case (node step 152x, XLA's
autotune log); whether any other training workload has this per-group shape (none does: it is the only one with
K/groups > C/groups).
