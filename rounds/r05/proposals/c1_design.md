# r05 c1: keep the int8 requantization in its producer (design, S5)

Gaps r05-g2 and r05-g3 (`rounds/r05/diagnosis.md` sections 2 and 3, `rounds/r05/gaps.json`). Training evidence only; the
round evaluation set is sealed. Base: XLA v4 (`evolve/main` e605e44). Branch: `r05/c1-int8-requant-epilogue`.

## 1. What changes

Two predicates of existing passes, one mechanism: an int8 producer (a cuDNN convolution, a Triton GEMM) keeps the
requantization `sat8(rne(relu(alpha acc + b)))` in its epilogue instead of writing an f32 intermediate for a separate kernel.

**A. `FuseConvertToS8`** (`xla/backends/gpu/transforms/cudnn_fused_conv_rewriter.cc:1457`). Today it folds
`convert<s8>(clamp(-128, gte(conv), 127))` ("s8->s8 conv with clamp") and `convert<s8>(gte(conv))` ("without clamp") into an
s8-output convolution. New: the same two patterns with a `round-nearest-even` between the convolution's result and the
clamp (or the convert): `convert<s8>(clamp(-128, round-nearest-even(gte(conv)), 127))` and
`convert<s8>(round-nearest-even(gte(conv)))`, under the existing conditions (CUDA only; operands 0, 1 and 3 losslessly
convertible to s8; the GTE has one use) plus: the round has one use. The rewrite is the existing one (the round, clamp and
convert are replaced by the s8-output convolution's GTE).

**B. `ShouldFuseUser`** (`xla/backends/gpu/transforms/gemm_fusion.cc:1104-1146`). Today an epilogue op's other inputs
must be an effective parameter (`hlo_query::IsEffectiveParameter`: a parameter through bitcast or get-tuple-element), a
broadcast of one, or a broadcast scalar. New: also a `convert` of an effective parameter, and a `broadcast` of such a
convert. Nothing else changes in the loop: the user still passes `IsOutputWorthFusing` and `CanFuse` (tileability), and its
new operands go through `FuseOperandsBFS` (`ShouldFuseOperand`, `CanFuse`), which decides whether the broadcast and the
convert are fused or become fusion parameters.

## 2. Semantic contract

**A is exact.** cuDNN's int8 output conversion saturates and rounds half to even. Evidence: experiment X2 (the training
module with the explicit round removed, so that today's pattern fires): 0 mismatches of 12,845,056 and 25,690,112 outputs
against the float64 oracle of `sat8(rne(.))`, with ties about once every 2^s outputs (alpha = 2^-12, 2^-9); the XLA test
`TestFusedConvInt8RoundingDifference` (`cudnn_fused_conv_rewriter_test.cc:3306`) documents that the fused convolution rounds
to nearest. So `convert<s8>(clamp(-128, rne(x), 127)) = sat8(rne(x))` is what the fused convolution computes, for every finite
x; for x = +-inf both give 127 / -128; NaN cannot arise from s8 operands and a finite f32 scale and bias (both would give
0 if it did). Today's patterns, which have no round, hand cuDNN's rounding to an HLO that asks for truncation (the test needs
`allow_integer_rounding`); A's patterns are the case where the HLO asks for exactly that rounding. Without the clamp,
`convert<s8>` of an out-of-range value saturates on XLA:GPU as cuDNN's conversion does: XLA lowers a float-to-signed convert
as a truncating `fptosi` with selects to INT_MIN / INT_MAX and NaN -> 0
(`xla/codegen/emitters/transforms/lowering_utils.cc:143-160`, e605e44), so after the round the two agree.

**B preserves values.** The fused epilogue computes the same HLO ops on the same values: a convert of a parameter is the
same element-wise conversion inside or outside the fusion (Triton's convert follows XLA's conversion rules; the
emitter already converts s32 -> f32 and f32 -> s8 in GEMM 0's epilogue). Only where the ops run changes: the f32
intermediate `[M, N1]` is no longer written.

**Side effects and aliasing:** none (pure ops; no buffers shared or donated).

**Target legality:** A is under `FuseConvertToS8`'s existing CUDA gate and cuDNN's int8 support (the int8 path's existing
conditions, `CheckNoIllegalIntegerConvs`); B adds no target condition: an epilogue that the Triton emitter cannot tile is
refused by `CanFuse` as today, and on a device without Triton GEMMs GemmFusion does not run.

## 3. Consumers audited

| Consumer | A | B |
|---|---|---|
| HLO verifier | an s8-output cudnn custom call, as today's patterns produce | an ordinary fusion |
| `CudnnVectorizeConvolutions`, conv layout | sees an s8 -> s8 convolution as for today's patterns (X2: cuDNN ran IMMA NHWC kernels without vectorization) | — |
| Conv algorithm picker (autotuner) | the new instruction is autotuned as any s8-output convolution; search space unchanged | — |
| Triton tiling (`SymbolicTileAnalysis`) and `NestGemmFusion` | — | the convert and broadcast are element-wise / broadcast ops the analysis supports; `CanFuse` refuses what it cannot tile |
| Triton emitter | — | converts already emitted in epilogues (GEMM 0) |
| GEMM autotuner | — | the fused instruction has a new fingerprint and is autotuned with the same candidate set; no backend, table or cost model changes |
| Priority fusion | fewer loop fusions | fewer loop fusions |
| Serialized artifacts | none (no proto, thunk, custom-call target or runtime-read option) | none |

`changes_autotuning`: false. No autotuner code, backend, configuration space or cost model changes; changed instructions are
autotuned as any other, unchanged ones keep their fingerprints and, under decision reuse, their decisions.

## 4. Tests

- `cudnn_fused_conv_rewriter_test.cc` (HLO tests, `xla_cc_test`): the int8 conv with scale, bias, ReLU,
  `round-nearest-even`, clamp(-128, 127), convert s8 becomes a `__cudnn$convBiasActivationForward` with an s8 result (with
  and without the clamp); kept (f32 result plus a loop): `round-nearest-afz` instead of the round, the round with a second
  user, bounds other than -128 and 127. GPU test: the round-nearest-even pattern run against the reference evaluator with
  an **exact** ErrorSpec (no `allow_integer_rounding`).
- `gemm_fusion_test.cc` (`xla_cc_test`): an s8 x s8 -> s32 dot followed by convert, scale, `add(broadcast(convert(s8
  param)))`, max, round, clamp, convert s8 is one GEMM fusion with the whole chain; an f32 dot with `add(broadcast(convert(f16
  param)))` fuses the add; kept: `add(broadcast(exponential(param)))`, `add(broadcast(convert(reduce(...))))` (the convert's
  operand is no parameter), each leaving the add outside as today.
- Existing tests of both files unchanged and passing.

## 5. Checks before the freeze (S6) and predicted reach

`tools/run_workload.py --steps check` with vr = v4 and cand on every r05 training workload of v2f_b2b2d_s8 and v2f_b2b_gemm_s8
(exact integer rule), on one workload of each other r05 family and of each int8 family of r04 (identity expected), and on
`v2a_dec_f16/1x16x16x4x32768x32x1x0x2/normal` (the scan's one candidate site). Predicted changes: v2f_b2b2d_s8 and
v2f_b2b_gemm_s8 (training 2 + 2, evaluation 6 + 6); everything else identical. M3 by both routes (2 families; 12 evaluation
shapes).

## 6. Risks

- A: a cuDNN version whose int8 conversion did not round half to even would make the fold inexact; the GPU test with an exact
  ErrorSpec and the gate's exact integer rule on the int8 families catch it.
- B: a broadcast that `FuseOperandsBFS` does not fuse would be materialized as an f32 operand of the fusion (more traffic, not
  wrong values); the S6 check reads the fused program of GEMM 1 and its kernel times against v4.
- Neither part touches f16/f32 convolutions or GEMM epilogues whose side inputs are parameters (the cumulative suite's 730
  workloads, the model suite); the identity check confirms it.
