# Round r02 diagnosis: fam17 Conv2d forward (v_r = v2)

Every time below is a GPU kernel time at the A100's base clock (765 MHz), cold caches. Each ratio is formed inside one ABBA run, and both halves agree within 0.5%.

## 1. Symptom

XLA v2 is 1.55× to 3.01× slower than the CUTLASS sm80 expert on every timed training shape. The geometric mean is r_expert = 2.07 (`pairing/pairing_table.json`, job 3618341).

| Shape (N, H, W, C, K, R) | XLA v2 (µs) | CUTLASS (µs) | cuDNN reference (µs) | r_expert | Kernels per call (XLA / CUTLASS) |
|---|---|---|---|---|---|
| 1, 32, 32, 32, 32, 3 | 44.0 | 28.4 | 48.8 | 1.55 | 5 / 1 |
| 1, 131, 131, 24, 56, 3 | 76.7 | 49.2 | 84.7 | 1.56 | 5 / 1 |
| 1, 154, 154, 40, 16, 5 | 324.7 | 108.0 | 1566.5 | 3.01 | 4 / 1 |
| 30, 11, 11, 120, 168, 5 | 222.6 | 88.2 | 222.5 | 2.52 | 8 / 1 |

The gap is **readable**: the open-source expert is the fastest side on every shape.

**Reproduce:**

```
sbatch --export=ALL,FAMILIES=fam17,XLA_SNAP=v2,PAIR_OUT=$REPO/rounds/r02/pairing tacc/pair_families.slurm
```

**Expert evidence:** corpus units K0282 to K0286 and K0289 (CUTLASS@e13f5cd4, example 16; `inspect/fam17/expert.md`).

## 2. Mechanism, expert against XLA

- **Expert** (`ampere_tensorop_conv2dfprop.cu:234-266`):
  - one implicit-GEMM kernel;
  - fp16 operands on the tensor cores (`mma.sync` m16n8k16), f32 accumulation and output;
  - NHWC and KRSC layouts, 3-stage `cp.async` pipeline.
- **XLA v2:**
  - **Input** (`dump/*before_optimizations.txt`, the frontend's module, P0): transpose to NCHW, `convert` f16→f32 on both operands, `convolution` f32 × f32 → f32 with `operand_precision={highest,highest}`, transpose back.
  - **Program:**
    - two transpose+convert fusions;
    - `__cudnn$convForward` with f32 operands;
    - an output transpose.
  - **Kernel:** cuDNN can run only FP32 SIMT algorithms, for example `implicit_convolve_sgemm<float,float>`, `fft2d_*` or `winograd<float>`. No tensor core is used.

  Artifacts: `artifacts/compile/b77f2b717dbb09becc3c9c740970e867/program/` and `pairing/runs/*/cold_a_xla.csv`.

## 3. First divergent phase and pass

**P2, HLO optimization: `OperandUpcaster` and `ResultCaster` with the GPU filter at `xla/service/gpu/gpu_compiler.cc:850-879`.** The filter exempts only bf16 × bf16 → f32 dots sent to cuBLAS. Every convolution whose operand type differs from its result type is upcast to f32 × f32.

- **Evidence:** experiments X2 and X3 hand XLA the convolution with fp16 operands and an f32 result, in NCHW and in NHWC. XLA converts the operands back to f32, the converts carry the convolution's own source line, and cuDNN runs the same FP32 kernels. Speed-ups: 0.998 to 1.009.
- **The second decision follows:** `operand_precision=HIGHEST` on f32 operands excludes TF32, so cuDNN's algorithm list (P4, conv algorithm picker) holds only FP32 SIMT kernels.

No `algebraic_simplifier.cc` rule removes widening converts from convolution operands (read at 5ece36e). The frontend's converts are not the decision boundary: X2 and X3 show that removing them changes nothing.

## 4. Discriminating experiments

All of them use v2 with the change against v2; `inspect/experiments/`, jobs 3618787, 3618788 and 3619237. Every one passes the float64 oracle on all 5 workloads, normal and scaled.

| Experiment | What it tests | 32² | 131² | 154² | 30×11² |
|---|---|---|---|---|---|
| X1 `xla_gpu_force_conv_nhwc=true` | layout alone | 0.80 | 0.85 | 0.97 | 0.93 |
| X2 fp16 operands, NCHW (module) | the converts alone | same program | 1.01 | same program | 1.00 |
| X3 fp16 operands, NHWC (module) | converts and layout | 1.00 | 1.01 | 1.00 | 1.00 |
| **X4 TF32** (module: precision DEFAULT) | tensor cores | 1.00 | 1.01 | **2.55** | **1.27** |
| **X5 TF32 + NHWC** (module + `xla_gpu_force_conv_nhwc=true`) | tensor cores without the transposes | 1.02 | **1.25** | **2.86** | **1.39** |
| X4b TF32 again, fresh compile | autotune noise (MEASUREMENT §9) | 1.00 | 1.01 | 2.56 | 1.27 | | | |

X4's kernels:

- 154²: `sm80_xmma_fprop_implicit_gemm_..._tf32f32_..._nhwckrsc`;
- 30×11²: `cutlass_tensorop_s1688fprop_optimized_tf32_64x64_32x5_nhwc`;
- both with cuDNN's own `nchwToNhwc` and `nhwcToNchw` kernels around them;
- 32²: still Winograd FP32, the autotuner's pick.

## 5. Why TF32 is exact here, so HIGHEST is not weakened

- An fp16 value has an 11-bit significand (10 bits stored plus the implicit bit) and an exponent in [-24, 15], subnormals included.
- TF32 has the same 11-bit significand and f32's 8-bit exponent.
- So every fp16 value, and also every bf16 value, is exactly representable in TF32: rounding the f32 operand to TF32 changes nothing.
- The tensor core forms each TF32 × TF32 product exactly and accumulates in f32.

A TF32 convolution of operands that are widening converts from fp16 or bf16 therefore computes the same products as an f32 convolution. Only the summation order differs, and that also differs between cuDNN's FP32 algorithms. The oracle check agrees: X4 passes with the same tolerance, 1e-4 relative Frobenius.

The condition must be **proved from the HLO**. Both operands must be `convert(f16 or bf16 → f32)`, possibly through transposes, bitcasts, copies or reshapes, which change no value. An f32 parameter, or a narrowing convert such as f64 → f32, must not qualify.

## 6. Three explanations

1. **Chosen: precision.** The convolution runs as an FP32 SIMT algorithm because the upcast and HIGHEST exclude the tensor cores. This explains why X4 wins exactly where the convolution's arithmetic dominates (154², 30×11²). It also explains why X4 does nothing at 32², where the autotuner keeps Winograd FP32 and the transposes and launches dominate.
2. **Layout and transposes.** XLA's NCHW choice and its transposes cost the time. Ruled out as the main cause: X1 alone is slower, and the transposes are 5 to 12 µs each, against a 217 µs gap at 154².
3. **Algorithm choice.** cuDNN's autotuning picks a poor FP32 algorithm. Partly true, since the cuDNN reference is 4.8× slower than XLA at 154². But no FP32 algorithm reaches the expert's tensor-core speed, and X4 closes most of that gap with the same autotuner.

**Remaining gap after X4:** 1.55, 1.56, 1.19 and 2.00 against CUTLASS.

- **After X5,** with TF32 in NHWC, it is 1.51, 1.25, 1.05 and 1.80.
- **NHWC helps only together with tensor cores:** X1 alone is slower (0.80 to 0.97), while X5 beats X4 on every shape. With NHWC, cuDNN's own `nchwToNhwc` and `nhwcToNchw` kernels disappear. At 30×11², kernels per call fall from 7 to 5.
- **X4b reproduces X4** within 0.5% from a fresh compile, so the effect is not autotune noise.
- **What is left:** at 32², the autotuner keeps Winograd FP32 and launches dominate. At 30×11², the expert's fp16 m16n8k16 issues twice the math of TF32 m16n8k8.

## 7. Counterexamples (checkable)

- **The rule must not fire:**
  - f32 convolutions in the model suite whose operands are f32 parameters or narrowing `convert(f64→f32)`;
  - L3_6, L3_10, L3_27 and L3_45 have such convolutions (scratchpad `conv_reach.py` over the recorded S9 compiles).
  - Prediction: every model program stays identical (`program_sha256`).
- **It fires, but the benefit vanishes:** fam17 1×32×32×32×32×3 (X4 1.002), where the autotuner keeps Winograd FP32.
- **Unchanged:** fam01 and fam20 contain no convolution, so their programs stay identical.
- **Stricter check** (scratchpad `narrow_types.py`, over all 34 recorded S9 inputs):
  - The 12 models contain **no f16, bf16 or f8 value anywhere** in their input HLO. That covers 187 convolutions, including the bodies of called computations.
  - fam01 and fam20 contain f16 but **no convolution**.
  - So rule r02-g1 has nothing to fire on outside fam17. A correct implementation leaves all 34 programs identical, and the gate's identity check (M5, M6) catches an implementation that does not.

## 8. Rung and rule (proposal, before S5)

**Rule:** a convolution whose two operands are exact in TF32 may use TF32 tensor-core algorithms even under `operand_precision=HIGHEST`. Exact in TF32 means each operand is a value-preserving chain from an f16, bf16 or narrower float type.

- **Rung: an analysis (rung 3) consumed by the GPU convolution algorithm policy (rung 2).** No new option, opcode or fusion kind.
- **Rung above, a knob:** no flag overrides an explicit HIGHEST, and the frontend is fixed.
- **Rung below, a new kernel:** not needed, because cuDNN already holds the tensor-core kernels.
- **Predicted reach:** the fam17 workloads, 4 of 5 timed shapes changing; M3 needs 5 evaluation shapes changed. A gain is predicted where the convolution's arithmetic dominates. No model changes.
- **Changes autotuning:** yes. cuDNN's algorithm list for the matched convolutions grows, so gate runs need `--fresh-autotune` on the changed workloads.

The alternative rule exempts fp16 convolutions with an f32 result from the upcaster and calls cuDNN with mixed types. It depends on whether cuDNN's legacy API at the pinned version accepts f16 inputs with an f32 output, which is not shown. It is kept as strategy B, to check at S6 if chosen.

## 9. Risks

- The summation order changes. Within the oracle tolerance on all 5 workloads, including the scaled kind.
- cuDNN's own layout transposes appear around the TF32 kernels in NCHW. X5 removes them by choosing NHWC, but only for the convolutions that the rule makes TF32-eligible. X1 shows that NHWC slows FP32 SIMT convolutions.
- A new shape where TF32 loses to FP32: the autotuner measures both, so no loss is expected beyond autotune noise. X4b confirmed this is reproducible on the training shapes.
