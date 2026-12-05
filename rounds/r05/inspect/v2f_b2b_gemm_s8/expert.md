# v2f_b2b_gemm_s8: inspection notes (round r05, training data only)

Contract: `[M, K0, N0, N1, s0, s1]`; `h = sat8(rne(relu(2^-s0 (x w0^T) + b0)))`, `y = sat8(rne(relu(2^-s1 (h w1^T) + b1)))`,
s8 operands, exact s32 products (`tools/harness/workloads_v2.py`, `b2b_gemm_s8`); b0 f32 (integers), b1 s8. Training
shapes: `[81920, 576, 64, 128, 12, 9]` and `[81920, 576, 64, 256, 12, 9]`, normal kind only.

## Expert (CUTLASS e13f5cd, example 13; untrusted, read-only)

Units: `E_cutlass13_s8_gemm_rf` (`examples/13_two_tensor_op_fusion/fused_two_gemms_s8_sm80_rf.cu:137-161`),
`E_cutlass13_s8_gemm_shmem` (`fused_two_gemms_s8_sm80_shmem.cu:136-160`).

- **One kernel for both GEMMs** (`B2bGemm`): GEMM 0's output tile is requantized on chip and is the A operand of GEMM 1.
- **Tiles.** RF unit: 64x64x64 / warp 16x64x64, then 64x128x64 / 16x128x64 (each warp owns all N0 = 64 columns of `h`,
  kept in registers; N1 = 256 is refused). Shared-memory unit: 64x64x64 / 32x32x64, then 64x256x64 / 64x64x64 with the
  accumulator staged in shared memory.
- **Instruction.** `InstructionShape 16x8x32`: IMMA `mma.sync` s8 x s8 -> s32.
- **Layouts.** `ColumnMajorInterleaved<32>` A and C, `RowMajorInterleaved<32>` B (prepared by the harness in setup,
  untimed; XLA receives row-major x and [N, K] weights).
- **Epilogues.** `LinearCombinationRelu` (`ScaleType::OnlyAlphaScaling` for GEMM 0 with the built-in bias, `NoBetaScaling`
  style source for GEMM 1, whose C1 is the per-channel b1 given as a full matrix: smoke defect 5), int8 conversion
  `cvt.rni.sat.s8.f32` (round to nearest even, saturating).

## XLA v4 (pairing session, ncu, base clocks, cold medians)

Compile record `artifacts/compile/e26122362ddd72170d52be6f3b3e1daa/program/` (N1 = 128). Since v4 (r04 c2) the s8
converts fold into s8 x s8 -> s32 dots on Triton (IMMA).

| Kernel | N1 = 128 (us) | N1 = 256 (us) |
|---|---|---|
| `gemm_fusion_dot_2`: GEMM 0 with the whole requantization in its epilogue (s32 -> f32, x 2^-12, + b0, max 0, round-nearest-even, clamp, convert s8): s8 `[M, 64]` | 67.1 | 67.4 |
| `gemm_fusion_dot_3`: GEMM 1, epilogue s32 -> f32, x 2^-9 only: **f32** `[M, N1]` (42 MB / 84 MB) | 48.3 | 85.6 |
| `loop_convert_fusion`: + convert(b1 s8 -> f32), max 0, round-nearest-even, clamp, convert s8 | 41.8 | 79.2 |
| **sum** (pairing t_us 157.3 / 232.1) | 157.2 | 232.2 |
| expert: RF / shmem | 100.5 / 178.0 | — / 192.3 |

**Mechanism difference.** The expert keeps `h` on chip and requantizes `y` in GEMM 1's epilogue; XLA writes `h` once as
s8 (cheap: 5.2 MB) but leaves GEMM 1's requantization outside its Triton fusion, so `y` goes through an f32 intermediate
written and re-read (the loop fusion's 42-79 us, plus GEMM 1's wider stores). GEMM 0 and GEMM 1 differ in their
epilogue's side input: GEMM 0's bias is an f32 parameter, GEMM 1's is `convert(s8 parameter)`.

**Decision point (to establish).** Which pass leaves the second requantization out (priority fusion's Triton-epilogue
rule, the fusion cost model, or a Triton support check on the s8 -> f32 convert of a broadcast side input): experiment
X2D (node step 260b) compiles v4 with every pass dumped.
