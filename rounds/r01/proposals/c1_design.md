# r01/c1: fused attention as one Triton kernel (design note for S5)

Gap: r01-g1 (`rounds/r01/diagnosis.md` g1, `rounds/r01/gaps.json`). Draft sources: `rounds/r01/proposals/c1_draft/`
(the files the branch `r01/c1-triton-fused-attention` of the XLA clone will hold, cut from v1 = 97b8433b).

## 1. Necessity (G1)

Motivating HLO (the frontend's attention after layout assignment, `rounds/r01/inspect/xla_passes/dump_pf_causal_gqa`,
file 0034): `dot` -> `convert` -> `select` (iota mask) -> reduce-max -> subtract -> exp -> reduce-sum -> divide ->
`convert` -> `dot`. Expert mechanism it should enable (`rounds/r01/inspect/v2a_prefill_f16/expert.md`): FlashAttention-2's
single kernel with an online softmax; the S x S score and probability matrices never reach DRAM; causal programs stop at
the diagonal; grouped-query K/V read in place.

Existing constructs, and why each is insufficient:
- Debug options: none fuses attention (`xla_gpu_enable_cudnn_fmha` is a reserved, removed field of `xla/xla.proto`);
  tiling or autotuning options change tiles, not the three-kernel structure (diagnosis g1, explanation 2).
- `__triton` (block-level) fusions: tiled by SymbolicTileAnalysis, which tiles every output independently; it has no
  representation of a reduction over the second dot's contracting dimension whose partial results rescale an
  accumulator (the online-softmax recurrence). `__triton_nested_gemm_fusion`: one dot with fused producers/consumers.
- `__cudnn$fusion`: the cuDNN fusion compiler takes pointwise ops and an amax reduce only
  (`xla/backends/gpu/transforms/cudnn_fusion_compiler.cc` lines 97-182, 1391-1404): no softmax, no SDPA node.
- cuDNN flash attention custom calls (`__cudnn$fmha*`): compiled by XLA when a frontend emits them, but no pass forms them
  from HLO, and on sm_80 cuDNN has no head size above 128 (the pairing's `V_sdpa_cudnn` side fails at 192) and no softcap.
  It would also hide the computation in an opaque custom call.
- A `__gpu$xla.gpu.triton` custom call with the kernel inside (what X1b used): opaque to every analysis (the HLO would no
  longer say what is computed); rejected for P3/P5.

Hence one new fusion kind, whose fused computation is the unchanged attention HLO, plus a pass that forms it. No new opcode.

## 2. Semantic contract

- Types: q, k, v, the output and (optionally) the first dot's result are f16 or bf16; the mask and softmax are f32; the
  probabilities are rounded to the input type before the second dot; both dots accumulate in f32 (dots with an algorithm
  other than unset / F16_F16_F32 / BF16_BF16_F32 are not matched).
- Layouts: q, k, v, every instruction on their paths and the output must have the default (row-major) layout; the kernel
  addresses q/o as [batch_heads, q_len, head_dim] and k/v as [batch_heads / group, kv_len, head_dim]. Physical layouts
  are fixed at this point (after layout assignment): the pass does not change any.
- Grouped-query: only a broadcast that repeats each KV head for consecutive query heads (inserted right before
  [kv_len, head_dim]); KV row block of query batch-head bh is bh / group.
- Mask: a select between the scores and a scalar constant, by a predicate of the row and column iotas of the form
  col <= row + shift (or its negation with the select's operands swapped); masked entries take the constant. When the
  constant is -inf, programs stop at the last tile with a kept entry (exact: masked entries contribute exp(-inf) = 0);
  with another constant every tile is visited.
- Kept from the unfused program: q's elementwise ops (scalar constants) and the score chain (convert, multiply, divide,
  add, subtract by scalar constants; tanh) op by op with the program's element types (16-bit ops computed in f32 and
  rounded, as XLA's elementwise code); the rounding of the first dot's result to its type; NaN propagation of the max
  (HLO maximum); a row with no kept entry gives 0/0 = NaN as the unfused softmax does.
- Changed: the softmax is normalized at the end (online softmax): the unnormalized probabilities exp(s - m_running) are
  rounded to the input type before the second dot and the accumulator is divided by the row sum at the end; reduction
  orders differ. This is the FlashAttention/cuDNN numerics; checked against the float64 oracle (contract tolerance:
  2 x the same-dtype error of torch's composition), normal and scaled (x100) inputs.
- Determinism: deterministic for fixed shapes (no atomics, no split of the key sequence).
- Effects and aliasing: none; the fusion reads q, k, v and writes one new buffer.
- Shapes: static only; zero-element arrays are not matched (q_len >= 64 and #programs >= #SMs are required).
- Failure behaviour: the pass forms the fusion only when the matcher, the device gate and the tiling all accept;
  otherwise the module is unchanged (previous path). At emission the emitter re-matches the fused computation and fails
  the compile with an explicit error if it does not match (cannot happen for fusions the pass formed; tested).

## 3. Target contract (P8, G4, G6)

- Gate: `se::DeviceDescription::gpu_compute_capability().cuda_compute_capability()->IsAtLeastAmpere()` (the A100 is 8.0:
  `mma.sync` through Triton's MMAv2 lowering of `tt.dot`, `cp.async` pipelining by Triton's pipeliner); ROCm or older CUDA
  devices: previous path (unit test). The pass runs only when `IsTritonEnabled(gpu_version)` and the new option
  `xla_gpu_experimental_enable_triton_fused_attention` (default true) hold.
- Resources: shared memory of the tiles is estimated (`FusedAttentionSharedMemoryBytes`) and checked against
  `shared_memory_per_block_optin` before the fusion is formed (stages are reduced first); the compile also checks the
  real usage (`xtile_compiler.cc`, ResourceExhausted). Parallelism: #programs = batch_heads * ceil(q_len / block_q) must be
  >= `core_count` (decode-like attention keeps the previous path: a key-sequence split is not implemented).
- Hardware safety plan (G6): PTX of the generated kernel for 3 workloads (largest head size, odd q_len, causal): check the
  barriers Triton inserts between the shared-memory stores of a pipeline stage and their `ldmatrix` reads, and the
  per-thread work; `compute-sanitizer --tool racecheck` and `--tool memcheck` on 2 training workloads with the candidate's
  program (job on the GPU node); oracle on normal and scaled kinds of every prefill training workload and every changed
  evaluation workload.

## 4. Consumers (P5, P7)

`rounds/r01/proposals/c1_consumer_audit.md`: every place that branches on a fusion kind or on
`EmitterFusionKind::kTriton`, and what it does with the new kind. Changed by the patch: `ir_emission_utils.h` (the kind),
`hlo_fusion_analysis.cc` (kind -> kTriton), `triton/fusion.cc` (module from the template; kind accepted), `gpu_compiler.cc`
(the pass), `xla.proto` + `debug_options_flags.cc` (the option). Serialized artifacts: the new `DebugOptions` field is read at
compile time only; no `GpuExecutableProto`/`ThunkProto` change; the fusion's kernel becomes an ordinary
`CustomKernelThunk` like every Triton fusion's.

## 5. Autotuning

`changes_autotuning`: true in the gate's sense: the pass removes the two GEMM fusions and the softmax fusion that the
autotuner would have tuned (they no longer exist), and the new kind is not autotuned (heuristic tiles). So the gate runs
with `--fresh-autotune` (MEASUREMENT.md section 9). Compile time: one Triton kernel instead of three autotuned fusions.

## 6. Test plan (P6)

Unit tests (CPU node, Bazel, `tools/build_and_test.py --phase dev`):
- `//xla/backends/gpu/codegen/triton:fused_attention_test`: the matcher on the frontend's form (spec fields, sources);
  rejections (probabilities with an outside user, a tensor mask); the tiling gate (A100 accepted, MI300 and q_len = 1
  rejected; shared memory within the limit); the generated IR parses as Triton IR for 4 variants (f16/bf16; head size
  64/96/128/256; causal, finite mask with a negative shift, none; softcap chain; f32 scores).
- `//xla/backends/gpu/transforms:fused_attention_rewriter_test`: the fusion is formed (kind, operands q/k/v, output tile,
  warps, stages; the emitter re-matches the fused computation); unchanged on a non-CUDA device, for decode (q_len = 1), and
  when the probabilities are also an output.
- Existing tests of the touched files: `//xla/service/gpu:hlo_fusion_analysis_test`,
  `//xla/backends/gpu/codegen/triton:fusion_test` (if hardware-independent), `//xla/service/gpu:gpu_compiler_test` is a
  GPU test (not run on the CPU node).
GPU development check (S6, before the freeze): `tools/run_workload.py --steps check` with v1 and the candidate on all 67
training workloads of the round (every family: the prefill ones must change and pass; the others must pass and, where the
rule does not apply, keep their program), normal and scaled kinds.

## 7. Reach and blast radius

Predicted changed: the 15 prefill training workloads (both prefill families), the prefill evaluation shapes, and the
paged/variable-length workloads whose programs hold the same form with q_len >= 64 (to be confirmed by the S6 check).
Unchanged: decode (q_len < 64), the fusion families (no softmax between two dots), models without attention. M3: >= 2
families. Added code: about 900 lines in 2 new libraries + 2 tests, about 60 lines in 6 existing files. Portability: CUDA
>= 8.0 only (Hopper and Blackwell take the same path: the kernel uses no architecture-specific instruction; not measured).

## 8. Integrity (G7, G8)

- G7: the rule has no shape lookup. Its predicates are properties of the HLO and the device: 16-bit q/k/v, head size <= 128
  (the register limit of the kernel's 4-warp tiles, X1c), q_len >= 64 and programs >= SMs (decode-like attention keeps
  the previous path), CUDA compute capability >= 8.0. The tiling table was set on training workloads only
  (`rounds/r01/diagnosis.md`, g1 addendum); the round evaluation set is sealed until the freeze. The v2 run has no hidden
  held-out set in this repository (decision record in `versions/ledger.jsonl`, 2026-11-26).
- G8: the patch changes compiler sources and BUILD files only (`proposals/c1_draft/apply_c1.py` and the new files); no
  oracle, harness, input, configuration or existing test is changed.
