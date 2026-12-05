# r02/c2: fused attention backward as three Triton kernels (design note for S5)

Gap: r02-g1 (`rounds/r02/diagnosis.md` §1, `rounds/r02/gaps.json`). Extends round r01's c1 (v2: fused prefill attention,
`xla/backends/gpu/codegen/triton/fused_attention.{h,cc}`, `xla/backends/gpu/transforms/fused_attention_rewriter.{h,cc}`).
The kernels are the ones of the triage experiments X3b/X3d (`rounds/r02/inspect/experiments/inputs/x3_fused_bwd/gen_x3d.py`),
which an emitter generates by the same string substitution.

## 1. Necessity (G1)

Motivating HLO: the attention backward the frontend writes, as the fusion passes see it (after `algorithm-checker`,
`artifacts/compile/2a3a7a172ad1e77379e792c81637b5c7/program/dump/*after_algorithm-checker*`, node step 125):
q · c (T) → dot(·, broadcast(k)) → T → convert f32 → select (iota mask) → reduce-max → subtract → exp → reduce-sum →
divide = P; dot(dO, broadcast(v)) → T → convert = dP; reduce-sum(dP · P) = D; P · (dP − D) [· (1 − t²)] → T = dS;
dot(dS, broadcast(k)) · c = dQ; dot(transpose(dS), q) · c and dot(transpose(convert(P)), dO) per query head, then (grouped
query) convert f32 → reduce over the group → T = dK, dV. Expert mechanism it should enable (`rounds/r02/inspect/v2b_bwd/
expert.md`): FlashAttention-2/3's backward recomputes P per tile from per-row statistics, keeps every [S, S] tile on chip,
skips masked causal tiles, and accumulates dK/dV across query blocks and dQ across key blocks.

Existing constructs, and why each is insufficient (for the forward these were established in r01's c1 design, §1):
- Debug options and tiling/autotuning options: act on the GEMMs (40–66% of XLA's time); the [S, S] passes alone exceed the
  experts' whole time on 6 of 19 timed shapes and reach at least 75% of it on 5 more (diagnosis §1, explanation 2;
  `rounds/r02/tuning_opportunities.md`).
- r01's `__triton_fused_attention`: one kernel for dot → softmax → dot whose probabilities have no other user; the
  backward's P has three users and its only dot contracts over the query dimension (diagnosis §1, matcher
  fused_attention.cc:696-699).
- `__triton` block-level, `__triton_nested_gemm_fusion`, `__cudnn$fusion`: as in c1's design §1 (no representation of a
  loop over key or query tiles that recomputes a softmax and accumulates two GEMMs).
- cuDNN's flash-attention backward custom call: formed only by a frontend, no head size above 128 and no softcap on sm_80,
  and opaque to XLA's analyses.
- One fusion for the whole backward: XLA compiles one fusion to exactly one kernel, and the backward needs a pass over
  key tiles per query block (statistics, dQ) and one over query tiles per key block (dK, dV) without atomics.

Hence three new fusion kinds (statistics, dQ, dK/dV), whose fused computations are the original HLO, formed by the existing
pass (FusedAttentionRewriter gains a second pattern). No new opcode, no custom call.

## 2. Semantic contract

Decomposition (every value below is an instruction of the original module):
- **F1 statistics** (`__triton_fused_attention_bwd_stats`), operands q, k, v, dO (the sources of the pattern, before the
  scale multiply and the grouped-query broadcasts); outputs, a tuple of three f32 [batch_heads, q_len] arrays: the row
  max m (the reduce-max), the row sum l (the reduce-sum of exp(s − m)), and D (the reduce-sum of
  dP · P). Its computation is the original subgraph from the operands to those three reduces.
- **F2 dQ** (`__triton_fused_attention_bwd_dq`), operands q, k, v, dO, m, l, D; output dQ (the scaled dot dS · k). Its
  computation is the original subgraph with the three reduces replaced by parameters.
- **F3 dK/dV** (`__triton_fused_attention_bwd_dkdv`), the same operands; outputs per query head dK_h (the scaled dot
  dSᵀ · q) and dV_h (the dot Pᵀ · dO), both [batch_heads, kv_len, head_dim] in T. The grouped-query reduction that follows
  (convert, reduce over the group, convert) stays an ordinary HLO reduction outside the fusions.
Kept op by op: q's chain (the scale multiply in T), the score chain with the program's element types (16-bit ops computed in
f32 and rounded, as XLA's elementwise code and c1's ApplyOps), the rounding of both [S, S] dots' results to T, the f32 mask
and softmax, P rounded to T before the dV dot, dP rounded to T and then f32, dS in f32 then rounded to T, the softcap
factor 1 − t² with t the tanh output in T, the dQ/dK products rounded to T and then scaled by the program's constant in T,
the group reduction (unchanged HLO). Changed (checked by the oracle): l and D come from one online pass (running max with
rescaling, as FlashAttention), so they are sums in another order with rescaled terms; P is evaluated as exp(s − m − log l)
instead of exp(s − m) / l (one exponential, no division; differs by f32 rounding only); the reduction orders of all dots
differ, as in any fusion. Precision of the group sum: kept exactly (per-head rounding, then the unchanged HLO reduction).
- Determinism: deterministic for fixed shapes (no atomics; every output element is written by one program). X3c measured
  the atomic-dQ alternative slower (0.50–0.76×) and it is not used.
- Effects and aliasing: none; three new buffers (m, l, D: 3 · batch_heads · q_len · 4 bytes) and the fusions' outputs.
- Layouts: q, k, v, dO, the outputs and every instruction on the matched paths have the default (row-major) layout, as for
  c1; physical layouts are fixed at this point (after layout assignment) and not changed.
- Shapes: static only; the gates below exclude zero-element and short-query cases.
- Failure behaviour: the pass forms the three fusions only when the matcher, the device gate, the rule and the tilings all
  accept; otherwise the module is unchanged. At emission each emitter re-derives its spec from the fused computation and
  fails the compile with an explicit error if it does not match (cannot happen for fusions the pass formed; tested).

## 3. Target contract and rule (P8, G4, G6)

- Gate: `IsAtLeastAmpere()` from `se::DeviceDescription` (compute capability 8.0 on the A100: `mma.sync` through Triton's
  MMAv2 lowering of `tt.dot`, `cp.async` by Triton's pipeliner), `IsTritonEnabled`, and r01's option
  `xla_gpu_experimental_disable_triton_fused_attention` unset (one switch for the forward and the backward; no new
  DebugOptions field).
- Rule (where the fusion is formed), properties of the HLO and the device only: q_len and kv_len >= 64; one
  batch-head's rows (len x head size) and the statistics (batch_heads x len) addressable with 32-bit offsets; a -inf mask
  only with shift >= 0 (otherwise a row keeps no key, which the program makes NaN and the kernels' tile skipping would
  not; the matcher rejects it); every kernel has at least as many programs as the device has SMs; each kernel's tiles fit
  `shared_memory_per_block_optin` (stages are reduced first); and the work rule, set from the sweeps (diagnosis §1.2):
  **padded head size Dp ≤ 64, or Dp = 128 with at most 2/3 of the score tiles computed** (the dQ kernel's tiles that a
  -inf mask leaves, at its tiling: 0.53 for causal attention at S 2048, 0.625 at S 512; 1 without a mask). Measured:
  Dp ≤ 64 1.14–3.89× on every training shape (causal or not, softcap, grouped queries); Dp 128 with every tile computed
  0.66–0.81×; Dp 128 causal 1.31–1.38×. With time linear in the fraction computed, break-even is near 0.77–0.78 and 1.1×
  near 0.69–0.70; 2/3 keeps that margin. Dp above 128 (head sizes 192, 256) is not fused, as for the forward.
- Tilings (by padded head size, set on training workloads only): Dp ≤ 64, T1: statistics 128 queries × 64 keys (4 warps,
  3 stages), dQ 128 query rows in 32-key steps and dK/dV 128 key rows in 32-query steps (4 warps, 5 stages; the shape of
  Triton's tutorial-06 attention backward; sweep 129a: 1.66× / 2.71× at hd 64 against 1.39×–1.62× for T2/T3). Dp 128, T4:
  statistics 128 × 64 (8 warps, 2 stages), dQ 128 × 32 (8 warps, 3 stages), dK/dV 64 key rows × 32 queries (4 warps,
  4 stages) (sweeps 129c/129d: T4 0.78–0.81× / 1.384× causal against T5 0.66–0.79× / 1.314×). Key/query steps per
  kernel (64, 32, 32) are the same for both, so the emitter recomputes them from the part. Tiles are clamped to the
  padded sequence length. Shared memory of each kernel's tiles is estimated and checked against
  `shared_memory_per_block_optin` before the fusions are formed.
- Hardware safety plan (G6): PTX of the three kernels for the largest Dp, causal and grouped-query: barriers between the
  shared-memory stores of the transposed operands (tt.trans) and their ldmatrix reads, per-thread work;
  `compute-sanitizer --tool racecheck` and `--tool memcheck` on two training workloads (causal GQA, non-causal Dp 64) with
  the candidate's program; the oracle on the normal and scaled kinds of every changed training and evaluation workload.

## 4. Consumers (P5, P7)

Every site that handles r01's kind handles the three new kinds, through one predicate `IsTritonFusedAttentionFusionKind`
(`ir_emission_utils.h`) used at: `hlo_fusion_analysis.cc` (kind → kTriton), `triton/fusion.cc` (kernel from the kind's
template; kind accepted), `horizontal_fusion.cc` (excluded), `gpu_cost_model_stats_collection.cc` (no indexing cost
model), `gpu_float_support.{h,cc}` (computations not normalized). Multi-output: F1 has three roots and F3 two; each root
gets an output tile in the block-level config so that `GetLaunchConfig` (one 1-D grid) sees one tile per root; the grid
is the same for all roots of a fusion. All other consumers in r01's audit (`rounds/r01/proposals/c1_consumer_audit.md`)
treat a kCustom fusion with an unknown kind as opaque, which holds for the new kinds. Serialized artifacts: no
GpuExecutableProto/ThunkProto change, no new custom-call target, no new DebugOptions field; each kernel is an ordinary
CustomKernelThunk.

## 5. Autotuning

`changes_autotuning`: false by the rubric's definition, as r01's c1 after its revision: no backend, configuration table,
search space or cost model changes; the pass removes the backward's GEMM and softmax fusions from the module and the new
fusions have rule-chosen tilings that no autotuner tunes; every remaining instruction is fingerprinted as before, so
decision reuse is the clean A/B. Compile time: three Triton kernels instead of five autotuned GEMMs and two softmax fusions.

## 6. Test plan (P6)

Unit tests (CPU node, `tools/build_and_test.py --phase dev`): the matcher on the frontend's backward (MHA, causal, grouped
query, softcap): spec fields and the instructions of each fusion; rejections (P with a user outside the pattern, a
non-scalar mask, Dp > 128, Dp 128 without a mask (excluded) and with a causal mask (included), q_len < 64, a
-inf mask with a negative shift, a softmax over part of a row; for r01's forward matcher the two shape checks of section 9); the generated Triton IR of each kernel parses for f16
and bf16, Dp 32/64/128, causal/none, softcap; the rewriter forms three fusions with the expected operands, roots and
block-level configs, leaves the group reduction outside, leaves r01's forward attention to c1's pattern (identical fusion),
and leaves the module unchanged on a non-CUDA or pre-Ampere device. Existing tests of the touched files.
GPU development check (S6, before the freeze): `tools/run_workload.py --steps check` with v2 and the candidate on every
attention-backward training workload, normal and scaled (changed ones pass; unchanged ones identical), and on r01's
prefill workloads (programs identical to v2's).

## 7. Reach and blast radius

Predicted changed: 9 training workloads (7 normal + 2 scaled): f16 2x32x32x2048 × {32, 32 causal, 64 causal (normal,
scaled), 96 causal}, f16 2x32x8x2048x64 causal; bf16 2x32x32x2048x64 (normal, scaled), bf16 2x32x8x2048x64 softcap; and
the evaluation shapes of the two families in the rule's class. Unchanged: the 6 training workloads with Dp 128 and no
mask, head size 192/256, r01's forward families, decode/paged, every convolution family, the models. M3: 2 families.
Added code: about 1300 lines (matcher, three templates, rewriter pattern, tests) in the two existing libraries, about
20 lines in the five consumer sites, and the forward matcher's three checks (section 9).

## 8. Integrity (G7, G8)

- G7: the rule names no shape: padded head-size class, the fraction of score tiles left by a -inf mask, q_len,
  kv_len and program counts, compute capability. Tilings and the
  rule's boundary were set on training workloads only. c1's evaluation set (opened 2026-11-28T18:14Z) holds attention shapes
  and is not read before this candidate is frozen (ledger note 18:21Z); this candidate gets its own evaluation set. The v2
  run has no hidden held-out set in this repository.
- G8: the patch changes compiler sources, BUILD files and tests of the touched files only; no oracle, harness, input,
  configuration or existing test is changed.

## 9. Latent findings in v2 (r01's forward matcher and rule), fixed in this candidate

Found while writing the backward matcher on the same helpers (MERGE_GATE §8: reported as separate findings). Each makes
r01's matcher or rule stricter; no module of the suites has these forms, so every r01 program is predicted identical
(checked in S6 and by the gate's identity check):
1. The softmax's two reduces are checked to reduce the last dimension of their operand, but not that this dimension is
   kv_len: a bitcast that splits each row (e.g. [.., 2048, 512] for 1024-key rows) would be accepted and the kernel
   would normalize over whole rows. Fix: the reduced dimension must be kv_len.
2. A mask's row/column predicate is matched on the select's last two dimensions, but only the last is checked
   (kv_len): a select on a view that merges the batch-head and query dimensions would make the predicate's "row" a
   merged index. Fix: with a mask, the select's second-to-last dimension must be q_len.
3. The kernel addresses one batch-head's rows with 32-bit offsets (rows × head size), unchecked. Fix: the rule requires
   q_len × head size and kv_len × head size below 2^31.
