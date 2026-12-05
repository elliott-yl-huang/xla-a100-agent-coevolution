# fam04: XLA source at v4 (f3d13caa018f) for the 3xTF32 algorithm (read with `git show v4:<file>`, 2026-11-30)

Pre-pairing source reading for triage S2-S4. No measurement; hypotheses only.

- `xla/service/algorithm_util.cc` (v4):
  - `IsSupportedDotAlgorithmOnGpu` (from :268; case at :357-361): `ALG_DOT_TF32_TF32_F32_X3` is supported on
    CUDA >= Ampere when both operands and the output are F32. So sm_80 qualifies.
  - `IsSupportedByCublasOrCublasLt` (from :204; list at :223-238) includes `ALG_DOT_TF32_TF32_F32_X3`.
  - `GetBlasComputationType` (from :43; :64-66) maps `ALG_DOT_TF32_TF32_F32_X3` to `se::blas::ComputationType::kF32`,
    and only plain `ALG_DOT_TF32_TF32_F32` to `kTF32AsF32`. A cuBLAS fallback of an X3 dot therefore computes in full
    f32 (no tensor cores); only a Triton emission can give the 3-pass TF32 tensor-core product.
- `xla/xla.proto` at v4 has no option that mentions tf32 or maps `PrecisionConfig::HIGHEST` to an algorithm (grep of that
  one file for "tf32|X3|HIGHEST").
- The Triton algorithm emitter is not at `xla/backends/gpu/codegen/triton/dot_algorithms.cc` in v4 (only
  `dot_algorithms_test.cc` is listed there); its location is still to find, by `git ls-tree`, not a recursive grep.

Open questions for triage, after the pairing table exists:
1. Does XLA v4 emit the fam04 dot (`operand_precision={highest,highest}`, algorithm unset) as a SIMT/FMA Triton GEMM? Check the
   PTX of the v4 rerun or the pairing records (mma vs fma instructions).
2. With the algorithm set to X3 (a frontend program change, so an experiment side only), does Triton emit 3 TF32 mma per
   product, and how does its time compare to E1_K0810_3xtf32_align1?
3. Is "HIGHEST f32 dot -> X3 on sm_80" a legitimate compiler rule? It changes numerics: about 1e-6 relative error against
   f32's 1e-7. The contract's 1e-4 allows it, but a compiler pass may not weaken what a user asked for with HIGHEST.
   That is the main design risk; it is for /xla-ir-review if it gets that far.
