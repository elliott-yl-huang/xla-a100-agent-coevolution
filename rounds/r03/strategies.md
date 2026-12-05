# Round r03 strategies: fam11 attention prefill forward (v_r = v3)

**For:** the owner of the XLA part, to choose which strategy becomes candidate c1 of round r03.

The evidence is in `diagnosis.md`. All numbers are speed-ups over v3 on fam11's 4 timed training shapes (B x H x S x S x D with D = 128, named by S): GPU kernel time at the base clock, cold, ABBA, both halves within 0.4%. They come from edited modules or an option (`inspect/experiments/`, job 3621871), not from a compiler change, so **no number here is a gate result**. Every experiment passed the float64 oracle on all 5 workloads, including the scaled kind.

## The gap in one paragraph

XLA runs attention as three kernels: a GEMM that writes the scores s, a softmax kernel that reads s and writes the probabilities p, and a GEMM that reads p. Both S x S tensors go through device memory, four passes of B·H·S²·2 bytes (0.8 GB at S = 2048, 8.4 GB at 2871). FlashAttention-2, the sm_80 expert, does the same two products in one kernel and keeps s and p in registers, by making the softmax incremental over blocks of keys (online softmax). XLA has no fusion that holds dot, softmax and dot. It does have a backend that computes this in one kernel, cuDNN's flash attention behind the custom call `__cudnn$fmhaSoftmax`, but no pass leads there from the op-by-op form. This is the same gap as r01-g3 (fam20, left open in r01 because it had one family of evidence); it now has two.

## Strategies

| | Strategy | Change (rung) | Emulated by | 2463 | 233 | 2048 | 2871 | Geomean | ÷ FA2 after |
|---|---|---|---|---|---|---|---|---|---|
| **A** | **Send matched attention to XLA's cuDNN flash-attention call** | a pass that rewrites dot → softmax → dot (fp16/bf16, head dim ≤ 128, no mask) into the existing `__cudnn$fmhaSoftmax` custom call, folding the scale of q (rung 3) | X1 (measured, scale kept as a kernel) | **2.23** | **1.36** | **1.96** | **2.48** | **1.96** | 1.14, 0.77, 1.17, 1.15 |
| | A, scale folded (what the pass would emit) | same | X1 minus its measured scale kernel (derived) | 2.30 | 1.68 | 2.03 | 2.54 | 2.11 | 1.11, 0.62, 1.12, 1.13 |
| B | Generate the fused kernel in XLA itself | a fused-attention fusion kind and a Triton emitter of online softmax, FlashAttention-2's mechanism (rung 4/5) | not emulable without building it; FA2's own times are its ceiling | ≤ 2.55 | ≤ 1.05 | ≤ 2.29 | ≤ 2.87 | ≤ 2.05 | ≥ 1 |
| C | Measure the softmax tile (T1 again) | an existing option, `xla_gpu_fusion_autotune_top_k_configs=8` (tuning, not a patch) | X3 | 0.99 | 1.05 | 1.26 | 1.11 | 1.10 | 2.57, 1.00, 1.82, 2.58 |
| D | Defer the softmax's division past the second GEMM | an algebraic rewrite (rung 3) | X2 | 0.79 | 0.77 | 0.95 | 0.83 | 0.83 | **negative** |

"÷ FA2 after" = the strategy's time divided by FlashAttention-2's (1.00 = expert speed; below 1 = faster than the expert). FA2's times come from the pairing session (node v330-007) and the strategies' from the experiment session (node v330-021), so this column is indicative; the speed-up columns are each formed inside one ABBA run.

## My notes on each, from the hardware side

- **A: why it speeds up.**
  - The tensor-core work is the same as v3's: two products of 2·B·H·S²·D flops each. What disappears is the S x S traffic. At S = 2048, v3's GEMM s takes 155 µs longer than GEMM o for the same flops, the time to write 201 MB; the softmax kernel moves 403 MB in 549 µs. Together that is 62% of v3's call.
  - cuDNN's kernel (`sdpa_sm80_flash_fprop_wmma_f16`) does what FlashAttention-2 does: Q·Kᵀ and P·V on m16n8k16 tensor cores, online softmax in registers. At 2048 it takes 555 µs, FA2 494.5 µs.
  - At the odd lengths it gains more (2.23 to 2.48 x), because it also removes the second cause: v3's kernels touch S x S rows of S·2 bytes, not a multiple of 16, and fall back to 2-byte loads and stores (gap r03-g2). cuDNN's accesses run along D = 128.
  - At S = 233 the whole problem is 2.6 MB and fits in L2, so traffic was never the issue; A wins there by one kernel instead of three (1.36 x measured, 1.68 x with the scale folded).
  - **Not luck:** the gain is the same in both ABBA halves to 0.2%, its size follows the S x S bytes removed, and the cuDNN kernel is visible by name in every profile.
- **A: what else changes.**
  - Memory: total buffers 60 MiB against v3's 432 MiB at 2048, 96 against 818 MiB at 2463. No S x S buffer exists.
  - Numerics: error against the float64 oracle 0.17 to 0.33 of the bound, against v3's 0.49 to 0.66. The scores stay in f32 (v3 rounds them to fp16), and the division comes after P·V, as in FA2.
  - Compile time: 6.5 to 7.1 s against 8.8 to 9.7 s.
- **A: the risks.**
  - **XLA's maintainers removed rewriters of exactly this kind.** Their reason: pattern matchers that "recover complicated structure from soup of ops tend to be fairly brittle and lead to annoying performance cliffs". They want frameworks to call the custom call directly (openxla/xla issue 23389). Our frontend is fixed, so that is not open to us. A narrow matcher that misses a variant (a mask, a different scale placement) only forgoes the gain. The cliff they mean is a model whose attention matches one day and not the next. The gate's M5 and M6 measure regressions on what we have; the held-out set will show whether it transfers.
  - **The engine is cuDNN's choice.** XLA's cuDNN 9.28 picks engine `knob_1` (256 threads), 3% to 40% slower than the `knob_3` engine torch's cuDNN 9.10 picks. XLA's compiler ignores the config's tuning knobs, and there is no option to choose. The speed-up depends on cuDNN's heuristics.
  - **The mechanism is readable, the code is not.** FA2 shows what to do; cuDNN's binary does it. That is how XLA already treats GEMMs (cuBLAS) and convolutions (cuDNN, v3's own change).
- **B: the expert's mechanism, generated by XLA.**
  - B is the most faithful route, needs no vendor kernel, and could later serve fam20's backward too. Its ceiling is FA2's times; the round's training shapes give no evidence that XLA's Triton emitter would reach that ceiling.
  - It needs a new fusion kind, a matcher like A's, and an emitter for online softmax (a loop over key blocks with a running max and sum, and rescaling of the accumulator). XLA's tiling emitter has no construct for that.
  - That is several days of work and the round's largest risk of a failed build. It is unlikely to be gated before 2026-12-03.
- **C:** a tuning opportunity, recorded, not patched. It helps only the softmax kernel, which A removes, so A and C do not add up. You decided not to promote it in r01.
- **D: negative.** With the division deferred, XLA still writes exp(s − max) to memory, and reads s once more to redo the max and sum: 4 kernels and more traffic. Recorded so it is not tried again. It also shows that keeping p out of memory needs a fused kernel, not an algebraic rewrite.

## Reach and risk (A)

- **Fires on:** attention whose softmax feeds only the second product, in fp16 or bf16, head dim ≤ 128 and a multiple of 8, without mask, bias or dropout, on sm_80 and newer. On the training batch: all 5 fam11 workloads.
- **Must not fire:**
  - fam20 (attention backward): its softmax has two users, so the rule cannot match;
  - the 12 models: all their dots and softmaxes are f32 (L3_32's attention, L3_46's dot-softmax-dot);
  - fam01 and fam17, which have no softmax.
  - Prediction: all 45 of these programs (11 each of fam01, fam17 and fam20, and the 12 models) stay byte-identical to v3's.
- **M3:** the round's evaluation set has 6 fam11 shapes, all with D = 128, so all should change.
- **M4:** the gain grows with S x S bytes: about 1.4 to 1.7 x on small shapes, 2 to 2.5 x on large ones.
- **Changes autotuning:** no. The cuDNN plan comes from cuDNN's heuristics at compile time, and the other kernels are untouched.
- **Code:** one new pass in the cuDNN rewriter group (registered next to `CudnnNormRewriter`, `nvptx_compiler.cc:305-311`), its build rule, and positive and negative tests (mask present, softmax with a second user, f32, head dim 256). No new option, opcode, fusion kind or kernel. On by default for sm_80 and newer, since an option that defaults to off would change no program in the gate.

## My recommendation

**A, with the scale folded, as candidate c1.**

- It gives the largest measured gain, 1.96 x even without folding the scale. That is as close to the expert as B's ceiling (2.05). On the small shape it is faster than the expert.
- It is the smallest rung that expresses a general rule: one pass onto a backend XLA already ships, with no new kernel.
- It uses 7 to 8 times less memory, and it is more accurate than v3.
- It fits the round's limits, and probably the presentation date.

The cost to own: it re-adds the kind of pass XLA's maintainers removed. The talk should say so, together with what the gate and the held-out set show.

**B** stays recorded as the expert-faithful route for a later round, if the held-out set shows A's matcher is too narrow. **C** stays a tuning opportunity. **D** is a negative result.

## What I need from you

Choose one:

1. **A** (recommended)
2. **B**, knowing it may not be gated before 2026-12-03
3. **C** promoted to a candidate (a rule change you declined in r01)
4. something else
