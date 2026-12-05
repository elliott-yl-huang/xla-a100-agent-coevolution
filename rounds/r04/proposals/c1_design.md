# r04 c1 design: fold widened s8 operands into s32 dots (IntegerDotConvertFolding)

Gap r04-g1 (`rounds/r04/diagnosis.md` §1). v_r = v3 (4b036b3). Stage S5 (design review, `/xla-ir-review`).

## 1. The change

- **New:** `xla/backends/gpu/transforms/integer_dot_convert_folding.{h,cc}` and its test. `IntegerDotConvertFolding` is
  XLA's existing `ConvertOperandFolding` (`xla/hlo/transforms/simplifiers/convert_operand_folder.{h,cc}`, unchanged)
  with one override of its backend hook `CanFold`: fold only a dot (not a convolution) of two operands that are both
  s8 after folding, with an s32 result, no dot algorithm, static shapes and a contracting size of at most 2^17 − 1.
- **Pipeline:** `xla/service/gpu/gpu_compiler.cc` `RunOptimizationPasses`, immediately before `DotOperandConverter` (and
  so before `ResultCaster`, `OperandUpcaster` and the simplification pipeline that holds `DotStrengthReduction`), only
  when the device is CUDA with compute capability ≥ 8.0 (`se::GpuComputeCapability::cuda_compute_capability()`,
  `IsAtLeastAmpere()`).
- **BUILD:** one `cc_library` and one `xla_cc_test` in `xla/backends/gpu/transforms/BUILD`; one dependency of
  `//xla/service/gpu:gpu_compiler`.
- No new opcode, fusion kind, emitter, custom call, backend config, proto field or debug option.

## 2. Necessity (G1)

| Existing construct | Why it does not close the gap |
|---|---|
| A debug option | None reaches it. The option that turned dot strength reduction off is gone (`xla.proto` reserves `xla_gpu_enable_dot_strength_reduction`); with it off the s32 dot would go to the loop emitter, which the pass's own comment calls slow. |
| `xla_gpu_enable_triton_gemm`, cuBLAS fallback, autotune level | The dot never reaches the GEMM passes as a GEMM. |
| Triton or cuBLAS support for s32 x s32 | Neither has an s32 GEMM; it would run on CUDA cores anyway. |
| Changing DotStrengthReduction's s32 rule | Leaves an s32 dot that no GEMM backend takes. |
| The frontend | Fixed by the experiment; and the HLO is legitimate: any program that widens int8 values before a matmul produces it. |
| `ConvertOperandFolding` | **Used.** It is exactly the fold; the GPU pipeline does not run it. Its generic policy folds every value-preserving widening (floats, int to float, convolutions), which this change does not take on (§3). |

## 3. Semantic contract (G2, G4)

- **Values.** For s8 values a_k, b_k, the s32 dot computes Σ_k a_k·b_k in s32 with wraparound. Each product lies in
  [−16256, 16384]; with K ≤ 2^17 − 1 = 131071 terms every partial sum lies in [−2,130,690,176, 2,147,467,264] ⊂
  [−2^31, 2^31 − 1], so no accumulator,
  wrapping (HLO) or saturating (Triton's `mma.sync…satfinite.s32.s8.s8.s32`, cuBLAS), overflows, and integer addition
  is associative: the folded dot returns the same integers, bit for bit, on every input and in every summation order
  (tiles, split-K, stream-K). K ≥ 2^17 is not folded.
- **Types and layouts.** The pass runs before layout assignment; it reads no layout. The formatting ops between a
  convert and the dot (reshape, transpose, slice, broadcast, gather, dynamic-slice, element-count-preserving reduce)
  are cloned at s8 by the base pass (value-preserving element moves). Layout assignment then gives the s8 x s8 -> s32
  dot K-minor operands (`DotRequiresMinorContractingDims`), with copies where needed. Sub-byte types are not involved
  (s8 only).
- **Effects, aliasing.** None: pure ops; no instruction with side effects is touched.
- **Shapes.** Static shapes only (a dynamic contracting size cannot be bounded). Zero-element dots fold and stay
  well-defined (an empty sum is 0 either way).
- **Fallback.** A folded dot that cuBLAS does not take (`IsCublasSupportedMatMul` false, e.g. a matrix-vector product)
  is widened back by `OperandUpcaster` (its filter is `!IsCublasSupportedMatMul`), which is the original dot and path;
  `ResultCaster` fires only when the inferred element type is wider than the result (s8 inferred, s32 result: no).
  `DotStrengthReduction` still expands vector-vector and tiny dots as before (its types differ, its result is the
  same integers by the bound).
- **Target.** Added only on CUDA ≥ 8.0, where both GEMM backends run int8 on tensor cores (`mma.sync.m16n8k32`);
  pre-Ampere CUDA and ROCm keep their pipeline unchanged.

## 4. Lowering and consumers (G3, P5, P7)

| Consumer | Effect |
|---|---|
| HLO verifier | An s8 x s8 -> s32 dot is valid HLO (what JAX emits for `preferred_element_type=int32`). |
| `DotOperandConverter` | Same operand types: does not fire. |
| `ResultCaster`, `OperandUpcaster` | See fallback; the filter is unchanged. |
| `DotStrengthReduction` | The folded dot is not an s32 x s32 dot: not "favourable"; vector and tiny dots as before. |
| `GemmFusion` (Triton) | Takes it: X1's programs are `__triton_nested_gemm_fusion` with s8 operands. |
| `GemmRewriter` (cuBLAS) | Supported type combination (`matmul_utils.cc:381`); an autotuner candidate. |
| Layout assignment | `DotRequiresMinorContractingDims` for s8 x s8 -> s32. |
| Autotuner fingerprint | The folded dot is a new instruction, fingerprinted and tuned as any s8 dot. |
| Cost models, fusion | Ordinary dot of s8 operands. |

Serialized artifacts: none changes (`GpuExecutableProto`, `ThunkProto`, custom-call targets, runtime-read
`DebugOptions`): the GPU AOT compatibility rules are not engaged.

## 5. Autotuning

`changes_autotuning: false`. No autotuner code, backend, configuration table, search space or cost model changes. The
folded dots are new instructions for the existing GEMM autotuner, tuned as any s8 x s8 -> s32 dot; every other
instruction keeps its fingerprint and, under decision reuse, its decision. The gate's int8 workloads will show
`autotune_tuned_here` > 0 for their new dots: that is the change, not autotune noise.

## 6. Predicted reach (M3)

- **Changed:** the 5 int8 training workloads (`v2e_gemm_s8s32`, `v2e_gemm_s8f16`, `v2e_gemm_s8`) and those families'
  evaluation shapes: 3 families.
- **Unchanged (identity):** every other workload of the round, all 490 of `suite/cumulative.json` (attention, attention
  backward, convolutions) and the model suite: none has an s32 dot of widened s8 values.
- One-workload wins: none; the rule is a type property, not a shape list.

## 7. Test plan (G2, G3, G5, G6)

- **Unit (`integer_dot_convert_folding_test`, hardware-independent, `R"hlo"` modules):** folded: plain s8 widenings;
  a convert of a transpose (the frontend's form); a transpose of a convert, batched (the transpose cloned at s8); the
  largest safe contraction (K = 131071). Kept: s16 and u8 widenings; f16 -> f32; s8 -> f32; one widened operand; an
  s64 result; K = 131072; a convolution. Built and run by `tools/build_and_test.py --phase dev`
  (`tacc/candidate_s6.slurm`), again at M1 with `--nocache_test_results --test_output=all`.
- **S6 GPU development check:** `tools/run_workload.py --steps check` with the vr (v3) and cand sides on the 5 int8
  training workloads (changed, exact integer rule) and counterexamples that must be identical to v3's programs: one f16,
  one f16 -> f32, one bf16, one f32 and one f64 GEMM, one grouped f16 and one bias + GELU workload.
- **Gate:** M2 exact on the int8 families' evaluation shapes; identity for every other workload of the cumulative and
  model suites.
- **G6 (hardware safety):** no kernel code is added; the folded dots run XLA's existing Triton int8 GEMM (or cuBLAS).
  Plan: in the S6 check, read the PTX of the changed kernels of two training workloads (the 4096³ s8 -> s32 and the
  32-row requantized s8): `mma.sync…s32.s8.s8.s32` present, `cp.async` waits before the `ldmatrix` reads, one store per
  output element; failure condition: any other arithmetic on the s32 sums than the epilogue's (the f16 convert, the
  requantization).

## 8. Principles

| | Score | Why | Counterexample considered |
|---|---|---|---|
| P1 ergonomic | 3 | No interface; a 20-line policy on an existing pass | none |
| P2 transparent | 3 | The folded dot, its backend and config are in the optimized HLO; the pass is named in dumps | the fold is invisible to a user who reads only the StableHLO |
| P3 canonical | 3 | No new form; the folded dot is XLA's canonical int8 GEMM | none |
| P4 type-checked | 3 | `CanFold` admits one type triple, static shapes, ALG_UNSET and a bounded K; one unit test per rejection | — |
| P5 analysis-friendly | 3 | Data dependences unchanged; cloned formatting ops keep their shapes | — |
| P6 test-gated | 3 | Unit tests (4 positive, 9 negative), S6 check, gate (exact oracle, identities) | — |
| P7 analysis-consistent | 3 | Every consumer of the dot audited (§4) | a later pass that assumed s32 x s32 dots stay that way: none found |
| P8 hardware-grounded | 3 | CUDA ≥ 8.0 gate from the device description; fallback is the previous path | pre-Ampere and ROCm untested by this run, so excluded |
