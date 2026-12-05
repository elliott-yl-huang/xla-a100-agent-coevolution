# r03-c1: rewrite op-by-op attention into XLA's cuDNN flash-attention call

Strategy A of `rounds/r03/strategies.md`, chosen by the user on 2026-11-29 ("Go with A"). Gap r03-g1 (`rounds/r03/gaps.json`, `diagnosis.md` §3). Base: v3 = `aea7e3a5cf6b`. Every source location below was read at v3.

## 1. Rule

A new HLO pass, `CudnnFlashAttentionRewriter` (name `cudnn-flash-attention-rewriter`), rewrites

```
s  = dot(q, k)                       contracting the head dim D, batch dims shared
x  = [scalar scale] [convert to f32] [reshape]* s
m  = broadcast(reduce-max(x) over the last dim)
e  = exp(x - m)
p  = convert-to-io-type(e / broadcast(reduce-add(e) over the last dim))
o  = dot([reshape]* p, v)            contracting the key dim of p with the key dim of v
```

into

```
fmha = (io[b,h,Sq,Dv], u8[0]) custom-call(q4, k4, v4), custom_call_target="__cudnn$fmhaSoftmax",
       backend_config={cudnn_fmha_backend_config: fmha_scale = folded scale, mask NO_MASK, dropout 0,
                       is_flash_attention, bmm1/bmm2 dot dimension numbers of the two dots}
o' = [bitcast] get-tuple-element(fmha), index=0
```

It fires only when **all** of these hold:

1. **Target:** CUDA compute capability 8.x (`IsAtLeastAmpere() && !IsAtLeastHopper()`), from the `se::CudaComputeCapability` the compiler already passes to its cuDNN rewriters. Runtime cuDNN ≥ 9.0.0, from `DeviceDescription::dnn_version()`. Binary libraries enabled (`!xla_gpu_experimental_disable_binary_libraries`, the same condition as `CudnnNormRewriter`, `nvptx_compiler.cc:305-311`).
2. **Numerics allowed by the module:** `xla_allow_excess_precision` is true (its default, `debug_options_flags.cc:319`), and neither `xla_gpu_deterministic_ops` nor `xla_gpu_exclude_nondeterministic_ops` is set (§3).
3. **Types:** q, k, v and o all F16, or all BF16. The first dot's result is the same type or F32, and the softmax is computed in F32 or the I/O type. Both dots have no algorithm set, or the default algorithm for their type.
4. **Structure:** both dots have the same number of batch dims nb ∈ {0, 1, 2}. Each operand has exactly one non-contracting and one contracting dim, so every operand has rank nb + 2. The second dot's lhs batch dims are {0..nb−1} and its lhs contracting dim is nb + 1, the key dim of the first dot's result. Any reshapes between the first dot and the softmax, and between the softmax and the second dot, must compose to the identity: the second dot's lhs has the dims of the first dot's result, and the softmax's last dim has the size of the key dim. With row-major reshape semantics, these two facts imply that each reduced row is one query's row of scores (proof in §2).
5. **Softmax exactly:** reduce-max with init −∞, optionally followed by `maximum(·, −∞)`, which jax.nn.softmax emits. Then subtract, exp, reduce-add with init 0, and divide. Both reductions run over the last dim only, and their computations are exactly `maximum(p0, p1)` and `add(p0, p1)`. The broadcasts map the reduced shape back onto all dims except the last.
6. **No other users:** every instruction from the first dot to the second dot's lhs has only the users inside the pattern (x: the reduce-max and the subtract; e: the reduce-add and the divide; everything else one user). A softmax output used elsewhere is not rewritten, as in the attention backward (fam20, where p feeds dv and ds).
7. **No mask, bias, dropout or extra elementwise op** anywhere in the chain. Any opcode outside the pattern is a non-match.
8. **Head dims:** D and Dv are multiples of 8 and at most 128 (cuDNN's sm_8x flash forward range). Sq and Skv are any positive size. Static shapes only; zero-element arrays never match.
9. **No sharding other than replicated, and no control dependencies** on the replaced instructions.
10. **cuDNN accepts the exact call** (§4): the call is built and handed to a support check before any use is rewired. If the check refuses, the call is removed and the program is left exactly as it was.

**Scale folding:** a multiply or divide by a broadcast scalar constant, finite and non-zero, is folded into `fmha_scale` when it has a single user. It may sit on q or k (directly, or under a chain of reshapes, which is then re-applied to the unscaled operand) or on x, before or after the convert. Several folds multiply together. A scale with other users stays in the graph as an ordinary operand op.

**Batch dims below two:** cuDNN's graph takes 4-D (b, h, s, d) tensors (`cuda_dnn.cc:4093-4125`). When nb < 2, unit dims are prepended to q, k, v and o by bitcasts that keep the physical order: the new dims are the most major, and the old minor-to-major order is kept. The first dot's batch dims then map to (1, BH) or (1, 1). Attention has no interaction between batch rows, so merging batch and heads into one dim computes the same values.

## 2. Why the rewrite computes the same function

- **Same mathematics:** cuDNN's `sdpa` graph with `is_inference`, no mask and `attn_scale = fmha_scale` computes softmax(scale·q·kᵀ)·v over the last dim (`cuda_dnn.cc:4121-4125, 4252-4253`), the function the matched HLO spells out.
- **Row identity of the reshapes:** a reshape is a relabelling of the row-major linear index. If the score tensor [..., Skv] is reshaped to x with last dim Skv, then the linear index L = r·Skv + j gives the same column j and the same row number r in both shapes. So each reduction over x's last dim reduces exactly one query's scores, and a reshape chain from shape A back to A is the identity. Rule 4 checks both conditions.
- **Batch order:** the first dot's output puts batch dims first, in lhs order. The second dot's lhs batch dims {0..nb−1} pair them with v's batch dims, in rhs order. The custom call's `bmm1`/`bmm2` dimension numbers carry the same pairings (`cudnn_custom_call_compiler.cc:116-130`, `MatmulTensorDescriptorFor`), so cuDNN sees q, k, v and o with matching (b, h).

## 3. What changes numerically, and why that is allowed

The result is **not bit-identical** to v3. What changes:
- The scores stay in F32. The HLO rounds them to the I/O type when the first dot has an F16 result, as in fam11.
- Probabilities are not normalized before P·V. cuDNN rounds exp(s − m) to F16 for the tensor-core product and divides the F32 accumulator by the row sum at the end, where the HLO rounds e/sum to F16.
- The running max and sum are combined block by block (online softmax), which adds F32 rescaling roundings.
- A folded scale is applied in F32 to q·kᵀ. In the HLO it is applied to q and rounded to F16 first.

**Allowed because:**
- The roundings removed are roundings of intermediate values to a narrower type. That is what `xla_allow_excess_precision` permits: it "allows xla to increase the output precision of floating point operations and all floating-point conversions to be simplified, including those that affect the numerics" (`xla/xla.proto:1591-1597`). The pass does not fire when the module turns the option off.
- The reassociation (e·v)/sum for (e/sum)·v is exact in real arithmetic, and both forms round each term once to F16.
- Measured on all 5 training workloads, normal and scaled, by experiment X1 (`diagnosis.md` §4): error against the float64 oracle is 0.17 to 0.33 of the bound, against v3's 0.49 to 0.66.

**Determinism:** cuDNN's forward kernel is prepared with `require_determinism = false` (`cuda_dnn.cc:4291-4294`). Whether its forward pass is bit-reproducible run to run is not established (test plan T4). So the pass does not fire when the module asks for deterministic ops.

**Edge values:** an inf or NaN in a row gives NaN in v3's softmax. cuDNN's behaviour on such rows is not established. No training or evaluation workload contains them, the oracle inputs being finite, so this is listed under §9 and not claimed either way.

## 4. Failure behaviour: never a compile failure

`CuDnnCustomCallCompiler` builds the cuDNN graph at compile time and fails the compile when cuDNN refuses (`cudnn_custom_call_compiler.cc:106-207`, `cuda_dnn.cc:4289-4296`). A static predicate cannot know every limit of every cuDNN version. So the pass follows XLA's ragged-dot precedent (`ragged_dot_cudnn_support.cc:44-120`): **it asks the real compiler**.

- The pass takes a support callback. In `nvptx_compiler.cc` the callback extracts the new call into a scratch module (`ExtractInstructionIntoNewModule`), carrying over the debug options, and runs `CuDnnCustomCallCompiler` on it. That compiler resolves cuDNN the same way the real one will (`ResolveCudnnSupport`), honouring `xla_gpu_cudnn_deviceless_compilation_mode`.
- If the scratch compile fails, the callback returns `Decision::Forbid` with cuDNN's message, logged at VLOG(1), and the pass leaves the program unchanged. The candidate call is built in a scratch module of its own before anything is added to the module being compiled, so a refusal does not even consume instruction names. The first build created the call in place and removed it after a refusal; that left the program functionally identical but renamed, so the identity check would have counted it as changed (found in S6 by the deviceless run of job 3622221, fixed as build-fix attempt 1).
- The probe and the real compile run the same code on the same call, so a call that reaches the real compile has already compiled once.
- Deviceless compiles go through the same path. Without a stream executor, cuDNN is resolved only when `xla_gpu_cudnn_deviceless_compilation_mode` allows it, and only with cuDNN ≥ 9.8 (`cudnn_support_utils.cc:239-267`). Otherwise the probe refuses and the pass does not fire. Both refusals were seen on a CPU node: "StreamExecutor is null and deviceless cuDNN compilation is not enabled" in the default mode (job 3622221), and "Deviceless cuDNN compilation requires cuDNN >= 9.15.0 (loaded 0.0.0)" with the mode set to AUTO and no cuDNN loaded (job 3622231). In both, the candidate's output was byte-identical to v3's.
- **Cost:** one extra cuDNN graph build per matched attention at compile time. It is measured in the development check (T2), where `compile.json` records compile time. X1's compiles took 6.5 to 7.1 s, against v3's 8.8 to 9.7 s.
- **Off switch:** the existing generic `--xla_disable_hlo_passes=cudnn-flash-attention-rewriter`. No new option.

## 5. Placement

The pass goes in `NVPTXCompiler::OptimizeHloPostLayoutAssignment`'s `pre_pipeline` ("nvptx post-layout_assignment part 1"), next to `CudnnNormRewriter` (`nvptx_compiler.cc:296-322`). The reasons:
- **After layout assignment:** the operands' physical layouts are final, so the strides cuDNN is given are the ones the buffers will have. Layout assignment has no rule for fMHA calls (none in `layout_assignment.cc` at v3), so a call created before it would get default layouts. A call created after it keeps the layouts already chosen, and the pass creates only bitcasts that keep the physical order.
- **Before `GpuCompiler::OptimizeHloPostLayoutAssignment`:** that pipeline turns the softmax into a `__triton` fusion and the dots into GEMM fusions. After it, the pattern no longer exists as separate ops.
- **Same place as the other cuDNN rewriters:** this is where `CudnnNormRewriter` turns op-by-op layer norm into `__cudnn$norm`, behind the same binary-library condition.

The exact form of fam11's HLO at this point comes from a deviceless dump at v3 (`proposals/c1/deviceless/`, job 3622195). The matcher is written against that dump, and its unit tests use it verbatim (T1).

## 6. Scope deliberately excluded

- **Masks, bias, dropout, causal attention, the backward pass and FP8.** cuDNN has targets for them, but no training workload needs them, and each brings its own semantics.
- **Hopper and newer.** cuDNN supports them, but this experiment has no measurement there. The previous path stays.
- **Head dims above 128.** cuDNN's sm_8x forward limit.
- **Softmax written with multiply-by-reciprocal, or exp2,** or a max that is not over the same x. These are other HLO forms, not seen in the batch.
- **A softmax whose output has other users.** That is how fam20's backward keeps p, and it is the counterexample (gap r03-g1).

## 7. Existing constructs considered (G1)

| Construct | Why it does not close the gap |
|---|---|
| Any debug option | None sends dot-softmax-dot to a fused kernel. `xla_gpu_enable_cudnn_fmha` is reserved (removed) in the pinned proto (`xla/xla.proto:2114`, `tuning_opportunities.md`). |
| Triton softmax rewriter / GEMM fusion | Fuses the softmax or elementwise neighbours of a dot, never dot + row reduction + dot (`inspect/fam11/xla.md` §2). |
| `xla_gpu_fusion_autotune_top_k_configs=8` (T1) | 1.10 × at best, all in the softmax kernel; the S×S traffic stays. |
| An algebraic rewrite (defer the division, X2) | Negative, 0.83 ×: XLA still writes exp to memory. |
| The frontend emitting the custom call | What upstream XLA asks for (openxla/xla#23389), but the frontend is fixed by the protocol (P0). |
| A new fusion kind and Triton emitter (strategy B) | The expert's own mechanism, but rung 4/5, several days of work, not emulable. Kept for a later round. |

The proposal adds **no opcode, no fusion kind, no custom-call target, no option and no proto field**. It only produces an existing call that XLA already compiles and runs (X1).

## 8. Changes autotuning

**No.** The pass does not change what the autotuner considers or how it ranks anything. A matched program loses three autotuned fusions (two GEMM fusions and the softmax tile), and cuDNN picks its plan by heuristics at compile time. Unmatched programs keep identical HLO, so their autotune keys are unchanged; the identity check in T2 verifies this. The gate therefore runs without `--fresh-autotune`, as MEASUREMENT §9 allows for a change with `changes_autotuning = false`.

## 9. Risks and what is not established

- **Upstream's objection.** XLA's maintainers removed rewriters of this kind because pattern matchers "tend to be fairly brittle and lead to annoying performance cliffs". This design answers half of it:
  - a non-match leaves v3's program, so nothing becomes slower than v3 by missing;
  - the support probe turns cuDNN refusals into non-matches, not failed compiles.
  - What it cannot answer is that a frontend change can silently move a model from the fast path back to the slow one.
- **Engine choice.** cuDNN 9.28 picks `knob_1`, 3% to 40% slower than torch's cuDNN 9.10 `knob_3` here. XLA passes no knob (`cudnn_custom_call_compiler.cc` uses no `tuning_knobs`), so the gain depends on cuDNN's heuristics.
- **Output zeroing is not in the measured time.** `CuDnnThunk` zeroes every fMHA output before the call (`thunk_emitter.cc:1224`, `cudnn_thunk.cc:114-115`). A memset is not a kernel, so the protocol's kernel time (MEASUREMENT §1) does not count it, on the candidate or anywhere else. Bound from bytes at the HBM rate: about 5 µs at S = 2048 (6 MiB), 70 µs at 2871 (94 MB) and 1 to 2 µs at 233, i.e. about 1% of the call on the large shapes and up to about 5% at 233. The gate report states this, and T6 measures it.
- **Shapes not in the batch:** small S, Sq ≠ Skv, head dims below 128 and bf16. The probe makes them safe to compile, but their speed is measured only in the evaluation set and the held-out set.
- **Bit reproducibility** of the cuDNN kernel run to run (T4), and its behaviour on inf or NaN rows (§3).

## 10. Files

- `xla/backends/gpu/transforms/cudnn_flash_attention_rewriter.{h,cc}`: the pass, pure HLO, with the support check injected.
- `xla/backends/gpu/transforms/cudnn_flash_attention_rewriter_test.cc`: unit tests (T1).
- `xla/backends/gpu/transforms/cudnn_flash_attention_support.{h,cc}`: the probe through `CuDnnCustomCallCompiler`, CUDA only, like `ragged_dot_cudnn_support`.
- `xla/backends/gpu/transforms/BUILD`: three targets.
- `xla/service/gpu/nvptx_compiler.cc` and `xla/service/gpu/BUILD`: one `AddPass` in `pre_pipeline`, and two deps.
