# r02-c1: TF32 for convolutions whose operands are exact in TF32, with NHWC on sm_80

Gap r02-g1 (`../../diagnosis.md`). Strategy A + L, chosen by the user on 2026-11-27.

## 1. Rule

On CUDA devices from Ampere (sm_80) on:

1. **Precision (A).** A new pass, `ConvTf32ExactPrecision`, runs first in the convolution canonicalization pipeline, before `ConvRewriter`.
   - It matches an HLO `convolution` that meets all of these conditions:
     - its result and both operands are F32;
     - every operand precision is `HIGHEST`, or a mix of `HIGHEST` and lower values;
     - `precision_config.algorithm` is unset;
     - both operands are **exact in TF32**.
   - It sets every operand precision above `HIGH` to `HIGH`.
2. **Layout (L).** In `HeuristicLayoutAssignment` (`layout_assignment.cc`), on the CUDA branch below Hopper, an F32 2-D convolution is assigned NHWC/OHWI/NHWC when all of these hold:
   - every operand precision is `HIGH` or lower (TF32 permitted);
   - both operands are exact in TF32;
   - the device is at least Ampere.

   Every other convolution keeps v_r's choice: NCHW for F32 below Hopper.

**Exact in TF32** is a syntactic proof on the HLO. An operand is exact in TF32 when it is one of:
- a `convert` whose operand is **F16**;
- a value-preserving op over an exact operand: `transpose`, `reshape`, `bitcast`, `copy`, `broadcast`, `slice` or `reverse`;
- a `pad` whose operand and padding value are both exact;
- a scalar F32 `constant` whose value is exact in TF32 (low 13 significand bits zero, not subnormal).

The chain depth is capped at 32.

## 2. Why it preserves the meaning of HIGHEST

- An F16 value has an 11-bit significand and exponents [-24, 15], subnormals included. TF32 has an 11-bit significand and F32's exponent range.
- So every F16 value is a **normal** TF32 number, and converting the F32 operand to TF32 loses nothing.
- The A100's TF32 MMA (`mma.sync` m16n8k8 .tf32) forms each product exactly. An 11 × 11-bit product fits F32's 24 bits. The MMA accumulates in F32.
- So the convolution computes the same products as an FP32 algorithm; only the summation order differs, as it does between cuDNN's FP32 algorithms.
- **Limit of this argument.** It holds for algorithms that multiply the operands directly: implicit GEMM, which X4 and X5 chose on every changed shape (`sm80_xmma_fprop_implicit_gemm_*tf32*`, `cutlass_tensorop_s1688fprop_*tf32*`). A TF32 Winograd or FFT algorithm transforms the operands first and would round the transformed values to TF32. That is a real loss of precision, not a reordering.
  - None was chosen in X4 or X5. The Winograd kernel at 32² is FP32 (`generateWinogradTilesKernel<float>`, `scudnn_winograd`).
  - c1 does not restrict cuDNN's list. The guards are the float64 oracle on every changed workload in the gate (1e-4 relative Frobenius), and T3, which names each changed workload's cuDNN kernel.
  - If a TF32 transform algorithm is ever picked and fails the oracle, the design must be revised to exclude transform algorithms for these convolutions.
- `HIGH` rather than `DEFAULT` states exactly what is permitted: TF32 and nothing coarser. The only reader that interprets a convolution's precision, `cudnn.cc:335`, tests `≤ HIGH`.

## 3. Scope deliberately excluded

- **BF16 sources.** BF16 subnormals are F32 subnormals, and whether TF32 MMA preserves subnormal inputs is not established here.
- **F8 sources:** they have their own fallback path (`conv_fp8_fallback`).
- **Non-F32 convolutions, 3-D convolutions in L, Hopper and newer** (which already pick NHWC for F32), and **pre-Ampere devices** (no TF32).

These can be added later with their own evidence.

## 3a. Why the layout half needs the precision half

- X1 (NHWC alone) is 0.80 to 0.97×: FP32 SIMT kernels prefer NCHW.
- X5 (TF32 with NHWC) beats X4 (TF32 in NCHW) on every training shape. In NCHW, cuDNN wraps its NHWC tensor-core kernels in `nchwToNhwc` and `nhwcToNchw` kernels.
- L is therefore conditioned on exactly the convolutions that A makes TF32-eligible.

## 4. Existing constructs considered (G1)

| Construct | Why it is not enough |
|---|---|
| `xla_gpu_force_conv_nhwc` | module-wide and layout-only; measured 0.80 to 0.97× (T1 in `tuning_opportunities.md`) |
| Frontend precision | fixed by the protocol: the module states HIGHEST |
| `tsl::tensor_float_32_execution_enabled` | a global switch that HIGHEST already overrides; unchanged |
| `OperandUpcaster` filter exemption (strategy B) | XLA has no F16 → F32 cuDNN conv path at v_r (X2 and X3 are re-upcast); would need runner support |
| `AlgebraicSimplifier` | has no convert-into-convolution rule, and a precision decision is target-specific |

No new option, opcode, fusion kind or custom-call target is introduced.

## 5. Changes autotuning

**Yes.** cuDNN's algorithm list for the matched convolutions now includes the TF32 algorithms, and the layout changes the descriptors. Every gate measurement of this candidate uses `--fresh-autotune` (MEASUREMENT §9). Unmatched convolutions keep byte-identical HLO, so their autotune keys are unchanged.

## 6. Files

- **New:** `xla/backends/gpu/transforms/conv_tf32_exact_precision.{h,cc}`, `conv_tf32_exact_precision_test.cc`.
- **Changed:**
  - `xla/backends/gpu/transforms/BUILD`: the new library and test, plus a dep of `layout_assignment`;
  - `layout_assignment.cc`: one condition;
  - `layout_assignment_test.cc`: 3 tests;
  - `xla/service/gpu/nvptx_compiler.cc`: one `AddPass`, gated on `IsAtLeastAmpere()`;
  - `xla/service/gpu/BUILD`: one dep.
