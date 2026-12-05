# v2f_cgemm_c64: inspection notes (round r05, training data only)

Contract: `[M, N, K, ta, tb, tc, ca, cb]`, complex64 GEMM `D = op(A) op(B)` at the f32 rule (relative Frobenius error
<= 1e-4 against the float64 oracle). Training shapes (normal): `[2048, 2048, 2048, 1, 0, 1, 0, 0]` (XLA fastest, 0.77;
no expert accepts that layout and passes) and `[3456, 4096, 4096, 0, 1, 1, 0, 0]` (gap, readable: 1.49).

## Experts (CUTLASS e13f5cd; untrusted, read-only)

- `E_cutlass29_3xtf32` (`examples/29_ampere_3xtf32_fast_accurate_tensorop_complex_gemm/29_3xtf32_complex_gemm.cu:205-265`):
  `device::GemmComplex` with `OpMultiplyAddComplexFastF32` (`:265`): each complex f32 product as three TF32 tensor-core
  products (big x big + big x small + small x big, the operands split into a TF32 high part and a TF32 residual), f32
  accumulation; threadblock 64x64x16 (`:216-217`), warp 32x32x16 (`:219`), `mma.sync` 16x8x8 TF32 (`:221`), 3 stages
  (`:237`), A column-major, B row-major (`:205-206`; it refuses other layouts), no conjugation (`:239-240`). Passes the
  f32 rule (0.004 of the bound in smoke check3).
- `E_K0519` (`test/unit/gemm/device/gemm_cf32t_cf32n_cf32t_tensor_op_tf32_f32_sm80.cu:194-219`): the same GEMM with one
  TF32 product (`OpMultiplyAddComplex`): fails the f32 rule (2.9x the bound), as the TF32 units of earlier rounds.

## XLA v4 (pairing session, ncu, base clocks, cold medians)

| Shape | XLA | E_cutlass29_3xtf32 | V_torch |
|---|---|---|---|
| 3456x4096x4096, ta 0 tb 1 | 34186 us, one cuBLAS kernel `ampere_gcgemm_64x32_nt` | 22897 us | 44246 us (`ampere_cgemm_64x64_nt`) |

XLA sends the c64 dot (precision HIGHEST) to cuBLASLt, which runs the Gauss (3M) complex GEMM on CUDA cores in f32: 1.29x
faster than torch's cgemm, 1.49x slower than the 3xTF32 tensor-core kernel.

**Mechanism difference.** Arithmetic, not fusion or tiling: the expert emulates f32 with three TF32 tensor-core products;
XLA computes in f32 on CUDA cores. This is gap r04-g3 (ALG_DOT_TF32_TF32_F32_X3 for HIGHEST f32 dots: it changes what
HIGHEST computes and needs the user's decision; strategy B of r04, not taken) carried to complex dots, with one more
obstacle: XLA cannot run that algorithm on a complex dot even when a program asks for it. `IsSupportedDotAlgorithmOnGpu`
(`xla/service/algorithm_util.cc:268`, e605e44) lists no complex types ("We may want to add some complex types here if
people request that").
