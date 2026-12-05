# Round r05 (run v2): diagnosis (S2-S4)

Batch B5 (21 families beyond dense GEMM: mixed-input, 2:4 sparse and blocked-ELL, complex, BLAS-3, CUTLASS example 13's
fused pairs, example 59's gather convolution), XLA v4 (`evolve/main` e605e44), training workloads of
`rounds/r05/manifest.json` (sha256 ff20731f...) only; the round evaluation set (seed 20266226, 6 shapes per family) is
sealed. Pairing: `rounds/r05/pairing/pairing_table.json` (sha256 6ee33074...; 62 records; 1 family paired, 20 incomplete
because batch B5 gives most families one training shape per corpus unit). All times are cold ncu medians at the A100's
base clock (`ncu --clock-control base`), from the pairing session unless stated; per-kernel splits are read from the
pairing's ncu CSVs (`rounds/r05/pairing/runs/<wid>/cold_{a,b}_<side>.csv`). Inspection notes:
`rounds/r05/inspect/<family>/expert.md`.

## Summary

| Gap | Class | Families (training workloads) | Evidence | Rung | Status |
|---|---|---|---|---|---|
| r05-g1 | numerical (frontend) | v2f_b2b_grouped_f16 (scaled kind) | XLA v1 and v4 fail G4 (1.145x the bound); cuBLASLt path passes | none: frontend | recorded, reported to the user (§1) |
| r05-g2 | lowering/target | v2f_b2b2d_s8 (2) | XLA 3.02x / 1.98x slower than ex13's fused IMMA pair; cuDNN int8x4 kernels with f32 output | 3 (pass predicate) | §2 (experiment X2) |
| r05-g3 | graph/fusion | v2f_b2b_gemm_s8 (2) | XLA 1.56x / 1.21x (warm 1.69x / 1.27x); the second requantization outside the Triton GEMM | to be placed (X2D) | §3 |
| r05-g4 | numerical | v2f_cgemm_c64 (1) | 3xTF32 complex GEMM 1.49x faster; XLA has no complex dot algorithm | 2 + capability; user's decision (r04-g3) | §4 |
| — | not addressable | v2f_sparse_s8s32, v2f_sparse_f16 (sparse kernels) | sparsity is data, not program | — | §5 |
| (r04-g2) | backend-selection | v2f_syrk_f32, v2f_trmm_f32, v2f_mixed_bf16 (1 shape), v2f_sparse_f16 (dense) | cuBLAS 1.15x-1.44x faster than XLA's Triton choice; unreadable | not chosen (cause open) | §6 |

## 1. r05-g1: XLA's G4 failure on the grouped fp16 pair is the frontend's rounding order

**Symptom.** `v2f_b2b_grouped_f16/15x2048x1024x64x128/scaled`: XLA v4's output fails the oracle (max abs error 0.468457,
bound 0.409108 = 2x torch's error, 1.145x); torch passes at 0.500x; the normal kind passes at 0.727x with the same program.
Reproduction: `python3 tools/run_workload.py v2f_b2b_grouped_f16/15x2048x1024x64x128/scaled --side v1=<v1> --side vr=<v4>
--steps check --out rounds/r05/inspect/runs` (node step 260a).

**Evidence.**
- v1 fails identically (I1: one program for v1 and v4, error 0.468457); the pairing's v4 program, autotuned separately
  (6b24ca45 vs 8bd3ceaa), has the same error: the error does not depend on the GEMM configuration.
- The exported module rounds each layer twice: `%dot.30 = f16[144,64] dot(...)`, then `%add.30 = f16[144,64] add(%dot.30,
  broadcast(bias))` (`artifacts/compile/08ac504a.../program/dump/*before_optimizations.txt`). torch's fp16 `F.linear` adds
  the bias in cuBLASLt's epilogue before one rounding; the bound (2x torch's error) is calibrated on that.
- XLA's Triton path computes the HLO as written (split-K partials in f32, reduce in f32, convert to f16, then the bias in
  f16). Experiment X1 (`xla_gpu_enable_triton_gemm=false`, xla.proto 188) sends the 30 dots to
  `__cublas$lt$matmul` with epilogue `BIAS_RELU`: the bias joins in f32 before one rounding, and the workload passes at
  0.500x (normal 0.499x), torch's error.

**Explanations considered.** (a) A reduced-precision split-K reduction (XLA's former
`xla_gpu_triton_gemm_disable_reduced_precision_reduction`): rejected, the partials are f32 (`f32[8,144,64]`) and the
option is reserved at e605e44. (b) A regression of v2-v4: rejected, v1 fails identically. (c) The frontend's double
rounding, computed faithfully by Triton and folded away by cuBLASLt's bias epilogue: chosen (X1).

**Route.** Frontend (`references/XLA_INTEGRATION.md` §2): no compiler patch. Reported to the user. Consequences: the
workload passes or fails with XLA's backend choice (an autotuning decision); the gate must count it as a pre-existing
failure of v4 (it is not in `versions/v4/known_failures.json`, written before r05), and the evaluation set's scaled grouped
or plain fp16 pair shapes may behave the same.

## 2. r05-g2: the int8 requantization is not folded into int8 convolutions

**Symptom.** `v2f_b2b2d_s8` (a 3x3 then a 1x1 int8 convolution, each requantized: `sat8(rne(relu(2^-s acc + b)))`):
XLA v4 409 us / 524 us, CUTLASS example 13's fused pair 136 us (RF) / 265 us (shared memory): r_fast 3.02 / 1.98 (warm 3.13
/ 2.00), both readable.

**XLA mechanism.** Both convolutions are cuDNN int8 convolutions with s8 inputs and an **f32 output**
(`__cudnn$convBiasActivationForward`, scale 2^-s, bias and ReLU fused), run by the non-vectorized
`_5x_cudnn_ampere_fp32_icudnn_int8x4_*_nhwc_tn` kernels (232 us + 86 us of 404 us at K1 = 128: conv 0 at about 32 TOPS),
each followed by a loop fusion that rounds, clamps and converts (27 us + 50 us, through 25.7 MB and 51.4 MB f32
intermediates). Expert: one IMMA kernel (`mma.sync` m16n8k32 s8), both convolutions, requantization in registers
(`rounds/r05/inspect/v2f_b2b2d_s8/expert.md`).

**First divergent phase.** P2/P4, library-call formation: `CudnnFusedConvRewriter::FuseConvertToS8`
(`xla/backends/gpu/transforms/cudnn_fused_conv_rewriter.cc:1457`, e605e44) folds `convert<s8>(clamp(-128, gte(conv), 127))`
or `convert<s8>(gte(conv))` into an s8-output convolution, which `CudnnVectorizeConvolutions` can turn into the int8x32
(IMMA) form. The frontend's requantization has `round-nearest-even` between the convolution and the clamp (the contract
rounds half to even), so the match falls to the "s8->f32 conv" case. The fold that does exist already hands the rounding to
cuDNN's int8 output conversion; CUTLASS's is `cvt.rni.sat.s8.f32` (round to nearest even, saturating:
`include/cutlass/numeric_conversion.h:168`), the contract's exactly.

**Discriminating experiment X2** (node step 260b, `rounds/r05/inspect/experiments/x2/`): the module with the two
`round_nearest_even` removed (a hand edit, `rounds/r05/inspect/experiments/inputs/x2_requant_conv/gen_x2.py`; every other op
unchanged), compiled by v4 from an empty autotune cache, checked and timed against v1 in the same ABBA runs:

| Workload | v1 (= v4's program) | X2 | v1 / X2 | expert (RF / shmem) |
|---|---|---|---|---|
| 32x56x56x64x64x128 | 408.4 us, 7 kernels | 115.7 us, 3 kernels | 3.530 (halves 3.527, 3.533) | 135.6 / 251.4 us |
| 32x56x56x64x64x256 | 522.6 us, 7 kernels | 147.4 us, 3 kernels | 3.545 (halves 3.547, 3.543) | — / 265.2 us |

- `FuseConvertToS8` folds the clamp and the convert: both convolutions have **s8 outputs** (`cudnn-conv-bias-activation`
  `s8[32,56,56,64]`, `s8[32,56,56,128]`, still NHWC), and cuDNN runs its IMMA implicit-GEMM kernels on NHWC directly:
  `sm80_xmma_fprop_implicit_gemm_i8i8_i8i32_f32_nhwckrsc_nhwc_tilesize256x64x64_stage4_..._tensor16x8x32` 62.3 us for the 3x3
  convolution (232.1 us before) and `..._tilesize128x128x64_...` 49.2 us for the 1x1 (85.9 us before); the two requantizing
  loop fusions are gone. XLA's two convolutions are then faster than example 13's fused pair.
- The oracle check is exact and passes: 0 mismatches of 12,845,056 outputs (K1 = 128) and of 25,690,112 (K1 = 256). In
  StableHLO semantics the edited module truncates toward zero at the f32 -> s8 convert, so it can match the contract's
  round-half-to-even only through the fold: cuDNN's int8 output conversion rounds half to even and saturates (with
  alpha = 2^-s and integer accumulators, ties occur about once every 2^s outputs, thousands of times here).

**Three explanations.** (a) The `round-nearest-even` blocks the fold and with it cuDNN's s8-output IMMA path: chosen (X2:
removing it alone gives the s8-output IMMA kernels and 3.5x). (b) cuDNN has no fast int8 kernel for these shapes: rejected
(X2's kernels). (c) The NHWC layout keeps IMMA away and only the expert's 32-interleaved layout reaches it: rejected (X2's
IMMA kernels run on NHWC).

**Rule (rung 3, an existing pass's predicate).** In `FuseConvertToS8`, accept `convert<s8>(clamp(-128,
round-nearest-even(gte(conv)), 127))` and `convert<s8>(round-nearest-even(gte(conv)))` like the patterns without the round:
the fused conversion is exactly `sat8(rne(.))`, so for these the fold is semantics-preserving (where the existing patterns,
which have no round, hand cuDNN's rounding to an HLO that asks for truncation). Gated as the existing patterns are (CUDA,
the conv's operands losslessly convertible to s8, one use).

**Counterexamples (checkable).** Must not fire: a requantization that rounds half away from zero (`round-nearest-afz`) or
not at all before a float-to-int convert with other bounds; a round whose input has other users. Must stay identical: every
f16/f32 convolution and every non-requantized s8 -> f32 convolution, i.e. the 24 convolution families of the cumulative
suite (none is int8) and all model-suite programs.

**Predicted reach.** Changes: v2f_b2b2d_s8's two training workloads and its 6 round-evaluation shapes (same contract).
Unchanged: every other training workload and the whole cumulative suite (730 workloads, no int8 convolution). M3 by the
evaluation-shape route (>= 5 shapes).

## 3. r05-g3: the second requantization stays outside the int8 Triton GEMM

**Symptom.** `v2f_b2b_gemm_s8`: XLA v4 157 us / 232 us, example 13's fused pair 100.5 us (RF) / 192 us (shared memory):
r_fast 1.56 / 1.21 (warm 1.69 / 1.27).

**XLA mechanism.** Since v4 the s8 converts fold into s8 x s8 -> s32 Triton GEMMs (IMMA). GEMM 0's fusion holds its whole
requantization (scale, + b0, ReLU, round-nearest-even, clamp, convert s8) and writes s8 `h`; GEMM 1's fusion stops after the
scale and writes an **f32** `[M, N1]` (42 MB / 84 MB), and a loop fusion adds `convert(b1: s8)`, applies ReLU, round,
clamp and convert (41.8 us / 79.2 us). Without that round trip XLA's pair would take about 67 + ~40 us, near the expert's
100.5 us. The two epilogues differ in their side input: an f32 parameter for GEMM 0, `broadcast(convert(s8 parameter))`
for GEMM 1.

**First divergent phase.** P3, fusion, in `GemmFusion` (before priority fusion). Experiment X2D (node step 260b,
`rounds/r05/inspect/experiments/x2d/`; v4 with every pass dumped and priority fusion's decisions logged,
`artifacts/compile/5bd486f3.../compile.log`): priority fusion receives GEMM 1's Triton fusion without its requantization and
builds the chain (add of `broadcast(convert(b1))`, max, round, clamp, convert) into a separate loop fusion. The split is
`ShouldFuseUser` (`xla/backends/gpu/transforms/gemm_fusion.cc:1104-1146`, e605e44): as the other input of a non-unary
epilogue op it accepts only an effective parameter (a parameter through bitcast or get-tuple-element:
`xla/hlo/utils/hlo_query.cc:208`), its broadcast, or a broadcast scalar ("Has multiple inputs - not properly analyzed yet"
otherwise). GEMM 0's bias is `broadcast(f32 parameter)` and its whole requantization is fused; GEMM 1's is
`broadcast(convert(s8 parameter))`, so its epilogue stops before the add.

**Three explanations.** (a) The side-input rule of `ShouldFuseUser` (above): chosen, the HLO and the rule account for the
whole difference between the two GEMMs. (b) A Triton support limit on the s8 -> f32 convert: rejected, GEMM 0's fusion
converts s32 -> f32 and f32 -> s8 and the s8 operands. (c) Priority fusion's cost model: rejected, priority fusion never sees
the requantization as a candidate epilogue of the GEMM fusion (X2D's log).

**Rule (rung 3, an existing pass's predicate).** In `ShouldFuseUser`, also accept as another input of an epilogue op a
`convert` of an effective parameter and a `broadcast` of such a convert, when the convert is supported by the Triton
emitter: the fusion then reads the narrow parameter and converts in registers (fewer bytes read than the f32 it replaces).

**Counterexamples.** Must not fire: a side input that is any other computation (a reduction, a dot, a non-convert unary of
a parameter keeps the current rule); must stay identical: every GEMM epilogue whose side inputs are already parameters or
their broadcasts (GEMM 0 here, the cumulative suite's GEMM families). A read-only scan of v4's 502 cumulative-suite
programs (loop fusions that take a GEMM fusion's output and convert a parameter) finds one candidate site,
`v2a_dec_f16/1x16x16x4x32768x32x1x0x2/normal`, to be checked in S6.

**Predicted reach.** Changes: v2f_b2b_gemm_s8's two training workloads and its 6 evaluation shapes; at most one cumulative
workload. Expected effect: GEMM 1 writes s8 instead of f32 and the 41.8 / 79.2 us loop fusion disappears; XLA's pair near
the RF expert at N1 = 128 and faster than the shared-memory expert at N1 = 256. Not measured before S6 (no existing option
or input edit reaches this rule: the bias's type is the contract's).

## 4. r05-g4: complex f32 GEMM on tensor cores (3xTF32)

`v2f_cgemm_c64/3456x4096x4096x0x1x1x0x0`: XLA v4 34.2 ms (cuBLASLt `ampere_gcgemm_64x32_nt`, the Gauss complex GEMM in f32
on CUDA cores; already 1.29x faster than torch's `ampere_cgemm_64x64_nt`), CUTLASS example 29's 3xTF32 complex GEMM 22.9 ms
(three TF32 tensor-core products per complex product, f32 accumulation; passes the f32 rule at 0.004 of the bound):
r_fast 1.49, readable, one workload (the other shape's layout no expert takes). This is r04-g3 (an f32 dot at precision
HIGHEST computed as `ALG_DOT_TF32_TF32_F32_X3`: it changes what HIGHEST computes, which needs the user's decision; strategy
B of r04, not taken) on complex dots, with an added capability gap: XLA cannot run that algorithm on a complex dot even when
a program asks for it (`IsSupportedDotAlgorithmOnGpu`, `xla/service/algorithm_util.cc:268`, lists no complex types). One
workload, and it rests on a decision the user declined in r04: no candidate.

## 5. 2:4 sparsity: not addressable by a compiler rule

`v2f_sparse_s8s32/512x8192x4096`: example 15's sparse GEMM with an epilogue visitor 131.1 us against XLA's dense IMMA
Triton GEMM 186.7 us (1.42, readable); `v2f_sparse_f16/2048x2048x8192`: torch's cuSPARSELt kernel 397.7 us against XLA's
dense GEMM 544.5 us (1.37, unreadable: CUTLASS's K0410 is slower than both). The sparse kernels read a compressed A and its
metadata, prepared outside the timed call; nothing in the program says that A has the 2:4 pattern (it is a property of the
data), and XLA at e605e44 has no sparse dot (no `SparsityDescriptor`). A sparse GEMM would need the program to state the
compressed operand, which the frontend cannot express. Recorded; no gap entry.

## 6. Backend selection (more evidence for r04-g2)

Four shapes where cuBLAS (torch's call) is faster than the Triton GEMM that XLA's autotuner chose, no expert passing or
faster (unreadable):

| Workload | XLA (Triton) | torch | ratio |
|---|---|---|---|
| v2f_syrk_f32/2048x4096 (f32 HIGHEST) | 4313 us + 24 us select | `ampere_sgemm_64x32_sliced1x4_nt` 3383 us + 39 us | 1.27 |
| v2f_trmm_f32/2048x2048 (f32 HIGHEST) | 2544 us + 25 us | `ampere_sgemm_128x64_nn` 1770 us + 72 us | 1.39 |
| v2f_mixed_bf16/4096x4096x4096 (int8 x bf16) | one fused mixed-input GEMM 1630 us | convert 124 us + `ampere_bf16_s16816gemm_bf16_128x256` 937 us | 1.54 |
| v2f_sparse_f16/2048x2048x8192 (dense fp16) | 544.5 us | dense `ampere_fp16_s16816gemm_fp16_128x128` 475.2 us | 1.15 |

The f32 rows repeat r04's finding (X2: `xla_gpu_enable_triton_gemm=false` closes them, and loses where Triton is the better
choice); the int8 x bf16 and fp16 rows extend it to 16-bit and mixed-input GEMMs. The cause (what the autotuner measured)
is still open; r04-g2 stands with this evidence, no rule yet.

## 7. Regression checks

Parity or XLA fastest (cold): v2f_mixed_bf16 (12 of 13 shapes), v2f_mixed_bf16f32, v2f_mixed_f16 (no expert passes G2:
fp16 accumulation), v2f_sparse_f16f32, v2f_sparse_f32, v2f_ell_f16 (XLA's dense GEMM 0.52x of torch, 0.24x of the ELL
expert), v2f_cgemm_c128, v2f_cgemm_planar_f16 (1.02: the planar expert at parity even with its fp16 conversion counted),
v2f_syrk_f64, v2f_symm_f32 (1.25 against example 33 at 4096: just under the gap threshold), v2f_trmm_f64, v2f_b2b_gemm_f16
and v2f_b2b_grouped_f16 (XLA fastest; the fp16-accumulating experts fail G2), v2f_gather_conv3d_f32 (XLA 13x faster than
torch's gather/scatter path; example 59 fails G2: TF32).

## 8. Measurement notes

- Cache state: three families have a label that depends on it (`label_depends_on_cache_state`): the borderline shapes
  v2f_b2b_gemm_s8 N1 = 256 (1.21 cold, 1.27 warm), v2f_sparse_s8s32 512^3 (1.23, 1.26) and v2f_mixed_bf16 512x2048x2048 (0.80,
  0.86). The gap shapes above hold in both states.
- The int8 pair experts read operands in 32-interleaved layouts that the harness prepares in setup (untimed); XLA reads
  row-major or NHWC data. A vectorized int8x32 path in XLA must transform layouts inside the program; experiment X2 measures
  that cost with it.
