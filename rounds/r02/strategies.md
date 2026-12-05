# Round r02 strategies: fam17 Conv2d forward (v_r = v2)

**For:** the owner of the XLA part, to choose which strategy becomes candidate c1 of round r02.

The evidence is in `diagnosis.md`. All numbers are speed-ups over v2 on fam17's 4 timed training shapes: GPU kernel time at the base clock, cold, ABBA, both halves within 0.5%. They come from edited modules or flags (`inspect/experiments/`), not from a compiler change, so **no number here is a gate result**. Every experiment passed the float64 oracle on all 5 workloads, including the scaled kind.

## The gap in one paragraph

XLA's GPU `OperandUpcaster` (`gpu_compiler.cc:850-879`) turns every fp16 convolution into f32 × f32. At `precision=HIGHEST`, cuDNN may then use only FP32 kernels without tensor cores, so XLA is 1.55× to 3.01× slower than the CUTLASS expert. The expert uses fp16 tensor cores with f32 accumulation.

TF32 tensor cores give exactly the same products here, because every fp16 or bf16 value is exact in TF32. So permitting them does not weaken HIGHEST.

## Strategies

| | Strategy | Change (rung) | Emulated by | 32² | 131² | 154² | 30×11² | Geomean | vs expert after |
|---|---|---|---|---|---|---|---|---|---|
| **A** | TF32 for TF32-exact convolutions | an analysis proving both operands are widening converts from fp16, bf16 or narrower, through value-preserving ops; the cuDNN conv precision policy then allows TF32 under HIGHEST (rung 3 + 2) | X4, X4b | 1.00 | 1.01 | 2.55 | 1.27 | **1.34** | 1.55, 1.56, 1.19, 2.00 |
| **A + L** | A, plus NHWC layout for the convolutions A makes TF32-eligible | A, plus one condition in the GPU conv layout heuristic (`backends/gpu/transforms/layout_assignment.cc:137-175`). Below Hopper it picks NHWC only for f16, bf16, int8 and FP8; Hopper and newer already pick NHWC for f32 (rung 2) | X5 | 1.02 | 1.25 | 2.86 | 1.39 | **1.50** | 1.51, 1.25, 1.05, 1.80 |
| **B** | true fp16 tensor cores | exempt fp16 → f32 convolutions from the upcaster and call cuDNN with f16 inputs and an f32 output (rung 4: pass, plus conv runner support) | not emulable: XLA re-upcasts (X2, X3 = 1.00) | ? | ? | ? | ? | **unknown** | up to the expert's |
| C | layout knob only, `xla_gpu_force_conv_nhwc` | none (tuning) | X1 | 0.80 | 0.85 | 0.97 | 0.93 | 0.88 | **negative** |

## My notes on each, from the hardware side

- **A: why it speeds up.**
  - FP32 SIMT on the A100 peaks at 19.5 TFLOP/s; TF32 tensor cores peak at 156 TFLOP/s (dense, boost clock).
  - Where the convolution's arithmetic dominates, the gain is large. At 154², with C·R·S = 1000, the input is reused 16 × 25 times, and the gain is 2.55×. At 30×11², the 3,630 output pixels are a thin GEMM M dimension, and the gain is 1.27×.
  - Where launches and transposes dominate, nothing changes: at 32², the convolution is about 15 µs of a 44 µs call.
  - **Not luck:** X4b reproduces X4 within 0.5% from a fresh compile, and the size of the gain follows the arithmetic share.
- **A + L: why NHWC adds to it.**
  - The tensor-core kernels read NHWC. In NCHW, cuDNN inserts its own `nchwToNhwc` and `nhwcToNchw` kernels, which X4's traces show at 6 to 12 µs each.
  - X5 removes them. On 30×11², kernels per call drop from 7 to 5.
  - NHWC alone hurts (C). The layout condition must therefore follow A's eligibility, not a blanket switch.
- **B: the most expert-like, but unproven.**
  - fp16 m16n8k16 has twice TF32's math rate, so B could reach the expert on the large shapes.
  - Whether cuDNN at the pinned version accepts f16 inputs with an f32 output is not shown. If it does not, B needs a new kernel path (rung 5), which is out of proportion for this round.
  - B would cost one candidate and an S6 build just to find out.
- **C:** recorded as a negative tuning result, so it is not tried again.

## Reach and risk (A and A + L)

- **Fires on:** convolutions whose two operands are exact in TF32. On the training batch, that is all 5 fam17 workloads.
- **Must not fire on:**
  - the 12 models: their convolutions take f32 parameters or `convert(f64→f32)`, for example L3_6, L3_10, L3_27 and L3_45;
  - fam01 and fam20, which have no convolution.
  - Prediction: all of these programs stay identical.
- **M3:** the round's evaluation set has 6 fam17 shapes. Most should change; a shape may keep its program when the autotuner keeps an FP32 algorithm.
- **M4:** A's own effect depends on how much of each shape is convolution arithmetic. Small shapes gain little, as at 32².
- **Changes autotuning:** yes, because it adds algorithms to cuDNN's list. Gate runs use `--fresh-autotune` on the changed workloads.
- **Numerics:** only the summation order changes. The scaled kind passes.

## My recommendation

**A + L as candidate c1.**

- It is the largest measured gain, 1.50×. No shape is slower.
- It is two small, general, target-gated rules. No new option, opcode or kernel.
- Its numerics argument is exact, not approximate.

**B** stays recorded as a later candidate, if A + L leaves the gap open on large shapes. **C** is a negative result.

## What I need from you

Choose one:

1. **A + L** (recommended)
2. **A** alone
3. **B**, at the risk of a build that shows cuDNN cannot do it
4. something else
