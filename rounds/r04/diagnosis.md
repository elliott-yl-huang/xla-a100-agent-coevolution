# Round r04 (run v2), S2–S4 triage: diagnosis

Batch 4 (dense GEMMs), XLA v_r = v3 (tag `v3`, 4b036b3). Training workloads only (`rounds/r04/manifest.json`, sha256
16c89852…, 60 workloads in 15 families); pairing records `rounds/r04/pairing/` (table written 2026-11-30T06:05Z). All
times are cold medians at the A100's base clock (`ncu --clock-control base`) from the pairing records or the named
experiment, whose ABBA halves agree within 0.5% unless stated. The round evaluation set is sealed; nothing here reads it.

| Gap | Families (training workloads) | Class | Rung | Candidate |
|---|---|---|---|---|
| **r04-g1** int8 GEMMs run as broadcast, multiply and reduce on CUDA cores | gemm_s8s32, gemm_s8f16, gemm_s8 (5) | lowering/target, readable | 3 (an existing pass in the GPU pipeline, with a GPU policy) | c1 |
| **r04-g2** f32 (precision HIGHEST) GEMMs: the autotuner picks Triton's CUDA-core kernel over cuBLAS's, 1.20–1.44× slower, and not the same way in every compile | gemm_f32 (5 of 11) | backend-selection/configuration | 1 or 2 (see §2) | §2 |
| **r04-g3** f32 GEMMs at precision HIGHEST run on CUDA cores; CUTLASS's 3xTF32 kernel runs them on tensor cores, passes the f32 rule, 1.42–3.29× faster | gemm_f32 (6), grouped_f32 | numerical, readable | 2 (policy) | needs the user's decision (r03-g2 for GEMMs) |
| **r04-g4** grouped GEMMs of small groups run one GEMM kernel per group; CUTLASS's grouped kernel runs all groups in one launch, 1.38–2.12× faster | grouped_f32 (2), grouped_f64 (1) | graph/fusion, readable | 4 or 5 | none this round |

Observations, not gaps (one workload each, below the clustering bar): bias + GELU epilogue (`v2e_gemm_bias_gelu_f16`,
1.157× against K0112, which fuses it), K-reduction of an operand (`v2e_gemm_kreduce_bf16`, 1.178× against example 23).
Regression checks (XLA at parity or fastest): gemm_f16, gemm_f16f32, gemm_bf16, gemm_bf16f32, gemm_f64, grouped_f16,
gemm_bias_res2_f16.

## 1. r04-g1 — int8 GEMMs run as broadcast, multiply and reduce

**Symptom.** `v2e_gemm_s8s32/4096x4096x4096x1x0x0/normal`: XLA 50,137 µs, CUTLASS unit K0828 602.5 µs (83.2×, label
`gap, readable`); `v2e_gemm_s8f16/2048x4096x4096x1x0x1/normal` 101.6× (K0468); `v2e_gemm_s8` (requantized s8 output)
15.0×, 37.8× and 84.9× on its three shapes (K0812, K0816, K0837); a CUTLASS unit is the fastest side on all five
(torch's `_int_mm` path passes the oracle and is slower). XLA's
optimized HLO (`artifacts/compile/<key[:32]>/program/optimized_hlo.txt` of the pairing compiles) holds no dot: one fusion
`reduce(multiply(broadcast(convert(s8)), broadcast(convert(s8))), dimensions={2})` (a Triton block-level reduction with
4x4 output tiles, or the native reduction emitter), plus the requantization as a loop fusion for the s8 family. Its PTX
has no `mma` instruction. Reproduce: `python3 tools/pair.py run v2e_gemm_s8s32/4096x4096x4096x1x0x0/normal --xla
<snapshots>/v3 --out rounds/r04/pairing`.

**Workloads and expert evidence.** The 5 normal training workloads of the three families (the int families have no
scaled kind). Units K0828 (`test/unit/gemm/device/gemm_s8t_s8n_s32n_tensor_op_s32_sm80.cu:168-182`, 128x64x128 CTA,
64x32x128 warp), K0468 (`gemm_s8t_s8n_f16t_tensor_op_s32_sm80.cu:52-68`, 128x128x64, f16 output through a float
epilogue), K0812 and K0816 (`gemm_s8t_s8n_s8t_tensor_op_s32_sm80.cu:766-793` and `1174-1201`, 32x256x64 for 32-row
problems and 64x32x128, `LinearCombinationClamp` to s8), K0837 (`gemm_s8n_s8t_s8n_tensor_op_s32_sm80.cu:92-121`,
interleaved-32 layouts, `OpMultiplyAddSaturate`) at CUTLASS e13f5cd: all `cutlass::gemm::device::Gemm` on int8 tensor
cores (`GemmShape<16, 8, 32>`, i.e. `mma.sync.m16n8k32.s32.s8.s8.s32`), s32 accumulators, both operands K-contiguous,
3–4 `cp.async` stages.

**What XLA receives.** The frontend has no int8 matmul (torchax has no lowering of `torch._int_mm`), so the module
widens both operands and multiplies in s32 (`tools/harness/workloads_v2.py` `gemm_compose`; the exported StableHLO:
`convert(i8 -> i32)` on both operands of an `i32 x i32 -> i32` `dot_general`). The same HLO arises from any JAX or PyTorch
program that widens int8 values before a matmul.

**First divergent phase: P2,** `DotStrengthReduction` in the simplification pipeline
(`xla/backends/gpu/transforms/dot_strength_reduction.cc`, `InstructionMatchesPattern`: an s32 x s32 -> s32 dot with
RHS contracting dimension 1 is "favourable" — "the loop emitter is slow and other backends don't support it" — and,
as `legacy_triton::CanTritonHandleGEMM` rejects s32 operands, it is expanded into broadcast, multiply and reduce). The
pass dump X1P (`rounds/r04/inspect/experiments/x1p_passes/`, every pass of one compile) shows the s32 dot intact from
pipeline start until `simplification.after_dot-strength-reduction`, its first change. No earlier pass removes the
widening converts: XLA has the pass that would, `ConvertOperandFolding`
(`xla/hlo/transforms/simplifiers/convert_operand_folder.{h,cc}`: value-preserving converts folded into dot and
convolution operands, with a backend hook `CanFold`), but neither the GPU nor the CPU pipeline runs it. An s8 x s8 ->
s32 dot is supported on the GPU: cuBLAS (`xla/service/gpu/matmul_utils.cc:381`, "For int32 gemm output only int8 input
is supported"; `DotRequiresMinorContractingDims` makes layout assignment give it K-minor operands) and the Triton GEMM
emitter.

**Explanations.** (1) *Chosen:* the converts are not folded, so the dot reaches the GEMM passes as s32 x s32, which no
GEMM backend takes, and DotStrengthReduction turns it into a CUDA-core reduction. (2) The int8 GEMM path itself is
slow or unsupported for these layouts: refuted by X1 (the folded dot runs on int8 tensor cores at the experts' speed).
(3) A frontend difference XLA cannot see past: refuted, the converts are exact widenings that a compiler pass can fold
(the generic pass exists), and X1's module is exactly that fold.

**Counterexamples.** (a) Every workload without an s32 dot of widened s8 values must compile to an identical program:
all float GEMMs of the round, the 490 workloads of `suite/cumulative.json` (rounds 1–3: attention, convolutions,
attention backward) and the model suite (identity check at the gate). (b) s8 -> s32 widenings into a dot whose
contraction is at least 2^17 long must keep their converts (§1.2). (c) Other widenings (s16, u8, f16 -> f32, s8 -> f32)
must keep theirs.

**Discriminating experiment X1** (node step 190, 06:21–06:4xZ; `rounds/r04/inspect/experiments/x1{,_t}/`, edited
modules and their generator in `inputs/x1_int8_fold/`): the exp side compiles each int8 training workload with its dot
reading the s8 operands and returning s32 (the converts removed, nothing else changed), against v1 (same program as v3
for these workloads):

| Workload | v1 µs | folded µs | speedup (halves) | CUTLASS unit µs | oracle |
|---|---|---|---|---|---|
| s8s32 4096x4096x4096 (1,0,0) | 50,260.6 | 653.2 | 76.9× (77.01, 76.88) | K0828 602.5 | exact |
| s8f16 2048x4096x4096 (1,0,1) | 25,252.1 | 314.9 | 80.2× (80.13, 80.24) | K0468 248.0 | exact |
| s8 32x8192x4096 (1,0,1), s = 14 | 772.1 | 43.0 | 18.0× (17.96, 17.96) | K0816 51.1, K0812 69.0 | exact |
| s8 512x512x8192 (1,0,1), s = 14 | 2,167.7 | 50.8 | 42.7× (42.46, 42.86) | K0816 56.8 | exact |
| s8 4096x4096x4096 (1,0,1), s = 14 | 50,320.3 | 594.3 | 84.7× (84.68, 84.67) | K0837 591.2 | exact |

Geomean 52.5×; the folded programs are 0.84–1.27× the best CUTLASS unit. Every program changed and passed the exact
integer rule. The folded dot becomes a Triton GEMM fusion (`__triton_nested_gemm_fusion`, s8 operands; the f16 output
convert fused into it; split-K 2 plus a reduce-and-requantize loop fusion for the 32-row s8 shape). Its PTX
(`artifacts/compile/<exp key>/program/dump/*.ptx`) holds `mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32`
(32 per kernel), `ldmatrix.x4`, `cp.async.cg` with commit and wait groups; v1's PTX has no `mma`. The kernels are
XLA's existing Triton int8 GEMM; no kernel code is new, so their thread mapping is Triton's (unchanged by a fold).

### 1.1 Rule and reach

**Rung 3** (a pass in the GPU pipeline): run `ConvertOperandFolding` on CUDA from compute capability 8.0, before
`ResultCaster`/`OperandUpcaster` in `RunOptimizationPasses`, with a GPU `CanFold` that accepts exactly: a dot (not a
convolution) of two operands that are both s8 after folding, an s32 result, no dot algorithm, static shapes and a
contracting size of at most 2^17 − 1. Where no GEMM backend takes a folded dot (`IsCublasSupportedMatMul` false, e.g. a
matrix-vector product), `OperandUpcaster` (filter `!IsCublasSupportedMatMul`) widens its operands again, which is the
original dot and path; `ResultCaster` cannot narrow it (it fires only when the inferred type is wider than the result).
Predicted changed: the 5 int8 training workloads and the int8 families' evaluation shapes (M3: 3 families). Predicted
unchanged: everything else (counterexample (a)).

### 1.2 Why the contracting-size bound

The s32 dot wraps on overflow (HLO integer arithmetic); the int8 MMA instruction XLA's Triton emits saturates
(`.satfinite`, PTX above), and cuBLAS's accumulation is unspecified. Every product of two s8 values lies in
[−16256, 16384] ⊂ [−2^14, 2^14], so a sum of at most 2^17 − 1 products and every partial sum of it lies inside the s32
range: no accumulator overflows, wrapping and saturating agree, and integer addition is associative, so every
summation order (tiles, split-K, stream-K) gives the same integer as the s32 dot, bit for bit, on every input. Longer
contractions keep the converts. All training shapes have K ≤ 8192.

## 2. r04-g2 — f32 GEMMs: the autotuner's Triton choice

**Symptom.** At precision HIGHEST, XLA v3 chose a Triton GEMM fusion (FMA arithmetic on CUDA cores) for 5 of the 11
f32 training shapes and cuBLAS (`__cublas$lt$matmul`, SGEMM) for 6. Where it chose cuBLAS it is at parity with torch's
cuBLAS (0.99–1.00); where it chose Triton it is 1.19–1.44× slower than torch's cuBLAS in the same session:
2048x2048x2048 (0,0,1) 2550.4 vs 1782.9 µs, 2048x2048x2048 (1,0,1) 2563.8 vs 1776.8, 2048x4096x1024 1.19,
3456x4096x4096 1.27, 4096x4096x2048 (0,0,1) 1.22. On 3456x4096x4096 the SIMT CUTLASS unit K0449
(`simt_sgemm_tn_sm80.cu:263-287`, 128x256x8 CTA, 64x64x1 warp, FFMA) is also 1.27× faster than XLA.

**Experiment X2** (node step 191; `x2{,_t}/`): `xla_gpu_enable_triton_gemm=false` (xla.proto field 188), every dot to
cuBLAS. Oracle passes everywhere (normal and scaled). Times against v1: 2048x2048x2048 (1,0,1) 1.444× (2563.5 →
1774.7 µs), 2048x4096x1024 1.199×, 3456x4096x4096 1.276×; 2048x2048x2048 (0,0,1) 1.000×, because **v1's own compile of
that module chose cuBLAS** (1709.9 µs) where v3's compile chose Triton (2550.4 µs): two compiles of the same module
(rounds 1 and 2 changed attention code only) autotuned to different backends, 1.49× apart. 4096x4096x2048 (0,0,1)
1.218×; 1024x1024x1024 (0,0,0) 1.000 (cuBLAS in both). Counterexamples, where Triton is the better choice: the grouped
f32 8x512x1024x1024 workload 0.955× (13 → 9 kernels, slower), the 27x31x17 f64 GEMM 0.679× (7.7 against 5.2 µs); the
grouped 16x1024x512x512 f32 and 8x512x512x512 f64 workloads 1.082× and 1.043×. So "no Triton" is no rule; the
question is the choice for the large f32 GEMMs.

### 2.1 The autotuner's choice across compiles (X2A)

Compiles only (exp = v3 from an empty autotune cache) with the autotuner's log (`xla_dump_autotune_logs_to`, field
576; `rounds/r04/inspect/experiments/x2a_autotune/logs_autotune/`). For each candidate the log holds the profiled time
(3 timed runs with an L2 flush, `xla_gpu_autotune_num_timed_runs` = 3 and `xla_gpu_autotune_flush_l2_cache` = true by
default):

| Module | best Triton config | best cuBLASLt (fission) | this compile chose |
|---|---|---|---|
| 2048x2048x2048 (1,0,1) | 2549.1 µs (64x64x32, 1 stage, 2 warps) | 1784.1 µs | cuBLAS |
| 2048x2048x2048 (0,0,1) | 2595.8 µs | 1719.6 µs | cuBLAS |

The profiled times match the pairing's cold times (Triton 2563.8 and 2550.4 µs, cuBLAS 1776.8 and 1782.9 µs). The
selection (`PickBestConfig`, `xla/backends/autotuner/config_selector.cc`) takes the shortest profiled time; its
scratch-memory window is 2 µs (`autotuner.h`), and no backend is preferred or excluded by default
(`config_assigner_pass.cc` `GetAutotunerOptions`). Yet the programs of the same module differ between compiles:

| Module | v1's compile | the pairing's v3 compile | X2A's v3 compile |
|---|---|---|---|
| 2048x2048x2048 (1,0,1) | Triton | Triton | cuBLAS |
| 2048x2048x2048 (0,0,1) | cuBLAS | Triton | cuBLAS |

### 2.2 Repeated compiles (X2B)

Node step 196 (`x2b_L1..L5`, `x2b_N1..N3`, logs in `x2b_logs/`): per module, five fresh compiles with the autotuner's
log and three without it (each with one default-valued option, so that the compile is new and the options are not):

| Module | logged compiles: choice (best Triton / best cuBLASLt profile, µs) | unlogged compiles |
|---|---|---|
| 2048x2048x2048 (1,0,1) | Triton ×5 (1388.9, 1414.5, 1424.0, 1413.1, 1413.5 / 1784.5–1785.2) | Triton, cuBLAS, Triton |
| 2048x2048x2048 (0,0,1) | Triton (1409.0 / 1719.6), cuBLAS (1919.7 / 1719.0), cuBLAS (1864.7 / 1719.3), Triton (1624.1 / 1719.6), Triton (1411.4 / 1719.6) | Triton ×3 |

With X2A and the earlier compiles, Triton was chosen in 16 of 22 compiles of the two modules (13 of X2B's 16). The autotuner's choice
follows its profiles: whenever it chose Triton, it had profiled its best Triton configuration at 1389–1624 µs, below
cuBLAS. **But the emitted Triton program runs at 2550–2564 µs** in every timed record (pairing, X2's v1, X3's v1), while
cuBLAS's profile (1719–1785 µs) agrees with its timed runs (1709.9–1782.9 µs) within 0.5%. The emitted kernel has the
selected configuration: `__triton_nested_gemm_fusion` with 64x64 output tiles, 1 stage, 2 warps; one kernel, 2048
`fma.rn.f32` per K-step and thread, no `mma`, 16 vector global loads and 176 `ld.shared.v4` per step
(`artifacts/compile/<x2b_L1 exp key>/program/`). So the autotuner profiles a Triton kernel for this configuration that is
1.6–1.8× faster than the one XLA then emits and runs, and the profile varies from compile to compile (1409–1920 µs for
(0,0,1)). Clock differences cannot explain it alone: they would move cuBLAS's profile too, and it does not move.

**First divergent phase: P4** (backend and configuration): the GEMM autotuner's profile of its Triton candidates for an
f32 HIGHEST dot does not match the emitted kernel (MEASUREMENT.md section 9: not reproducible across compiles).

**Explanations.** (1) The candidate the autotuner compiles (`TritonBackend::RunHloPasses`,
`xla/backends/gpu/autotuner/triton.cc`: float normalization, priority fusion, `ConvertTritonGemmConfig` on the isolated
fusion) differs from the kernel the main pipeline emits for the same configuration (operand layouts or a pass after
config assignment); (2) the profiler measures the candidate under conditions the emitted program does not see (clocks,
buffer contents, the redzone-checked buffers of autotune level 4); (3) the candidate kernel computes less than the
emitted one. (3) would fail the autotuner's correctness check at level 4; (2) is contradicted by cuBLAS's matching
profile. **Not established**: the isolated candidate module and its PTX were not compared with the emitted ones
(`xla_dump_isolated_hlos_pre_and_post_config_assignment` would give the former). No candidate this round: the cause is
open, and the one existing option that avoids it (`xla_gpu_enable_triton_gemm=false`) loses where Triton is the better
choice (§2, counterexamples). Recorded with its tuning opportunity.

## 3. r04-g3 — f32 GEMMs at precision HIGHEST on CUDA cores, 3xTF32 experts on tensor cores

**Symptom.** CUTLASS example 27 (`examples/27_ampere_3xtf32_fast_accurate_tensorop_gemm`, OpMultiplyAddFastF32: each
f32 operand split into a TF32 high part and a TF32 low part, three TF32 tensor-core products, f32 accumulation)
passes the f32 rule (relative Frobenius error 2.8e-7) and is the fastest side on 6 of the 11 f32 shapes: 1.42× (1024x
1024x2048) to 3.29× (2048x2048x2048 (1,0,1)) faster than XLA, and 1.42–2.28× faster than cuBLAS's SGEMM. The 1xTF32
units (K0436, K0536, K0541, K0542, K0544, example 14) fail the f32 rule (1.2–7.7× the bound), as they should.

**Mechanism.** The frontend's matmul precision "highest" gives every f32 dot `precision=[HIGHEST, HIGHEST]`, which XLA
computes in full f32 (FMA on CUDA cores; `GetF32MantissaBits` in `dot_strength_reduction.cc` and the backends treat
HIGHEST as f32). XLA has the expert's arithmetic as a dot algorithm, `ALG_DOT_TF32_TF32_F32_X3`, used only when a
program asks for it. This is round 3's r03-g2 (convolutions) for GEMMs, where XLA's algorithm already exists.

**Experiment X3** (node step 192; `x3{,_t}/`, edited modules in `inputs/x3_tf32x3/`): every f32 dot of the f32 and
grouped f32 training workloads asks for `TF32_TF32_F32_X3` instead of HIGHEST. All 16 programs (normal and scaled) pass
the f32 rule, with errors of 0.16–0.26% of the bound (v1's HIGHEST programs: 0.16–1.15%). Times against v1 (v1's
own program for each module, cuBLAS or Triton) on all 13 normal workloads: 2048x2048x2048 (1,0,1) 2.170×,
2048x4096x1024 1.983×, 3456x4096x4096 1.950×, 4096x4096x2048 1.939×, 256x512x1024 1.608×, grouped 8x512x1024x1024
1.542×, 5120x4096x4096 1.536×, grouped 16x1024x512x512 1.533×, 2048x2048x2048 (0,0,1) 1.442×, 1024x1024x4096 1.441×,
1024x1024x2048 1.411× (2 kernels), 1024x1024x1024 (0,1,1) 1.405×, (0,0,0) 1.364×; geomean 1.62×, every one faster.
XLA's TF32x3 is about 1.5× slower than example 27 on the large shapes (1181.8 vs 778.8 µs; 7329.7 vs 4867.0 µs); on
the grouped f32 workloads it is 8% slower and 10% faster than the CUTLASS grouped units (608.7 vs 562.1 µs, 500.3 vs
557.0 µs), which are full-f32 SIMT kernels: different arithmetic, so a comparison of time only.

**Decision needed.** A policy "on compute capability ≥ 8.0, an f32 dot at precision HIGHEST uses TF32_TF32_F32_X3" is
rung 2 and small, but it changes what precision HIGHEST computes (XLA's contract for HIGHEST is full f32; 3xTF32 drops
the low-by-low product and rounds both splits to 10 mantissa bits). That is a semantics change, the user's decision, as
round 3's strategy B was. No candidate without it.

## 4. r04-g4 — grouped GEMMs of small groups: one kernel per group

**Symptom.** `v2e_grouped_f32/16x1024x512x512x1x1x0/normal`: XLA 930.0 µs in 19 kernels (16 per-group GEMMs, cuBLAS
and Triton, plus slicing and assembly), torch's per-group cuBLAS loop 956.9 µs, CUTLASS's grouped SIMT units K0442 and
K0448 562.1 and 565.8 µs (one launch each; 1.65×). `8x512x1024x1024`: 769.6 vs 557.0 µs (1.38×).
`v2e_grouped_f64/8x512x512x512`: XLA 321.5 µs (9 Triton kernels), cuBLAS loop 297.2, K0773 (DMMA grouped) 152.0
(2.12×). The groups' M sizes are 64 to 1024 (`m_i = 8·ceil(Mmax·(i+1)/(8G))`), N and K 512 or 1024: each per-group GEMM
alone fills a fraction of the 108 SMs, and XLA launches them one after another. With large groups (grouped_f16,
8x1024x4096x4096) XLA's per-group kernels are at parity with the grouped unit (0.947).

**Mechanism.** `GemmGrouped` (testbed_grouped.h; examples/24) runs one persistent grid whose problem visitor walks
every group's tiles (kDeviceOnly scheduling). XLA has no grouped GEMM: the frontend's per-group dots stay separate
dots, each its own kernel. Running them concurrently (command-buffer scheduling) cannot be measured by this harness,
which sums per-kernel times under `ncu` (it serializes kernels), and would not change the launch count.

**Rung 4 or 5** (horizontal fusion of independent dots that share N and K into one grouped Triton GEMM; or a grouped
GEMM emitter). Not attempted this round: a new fusion kind and emitter, with three training workloads in two families,
against the round's candidate budget; recorded for a later round.

## 5. Observations (single workloads)

- `v2e_gemm_bias_gelu_f16/4096x4096x1024x1x1x1`: XLA runs cuBLAS-LT's GEMM then a loop fusion for bias + GELU (2
  kernels), 1.157× K0112, which applies them in its epilogue (`GemmUniversalAdapter` over `DefaultGemmWithBroadcast`).
- `v2e_gemm_kreduce_bf16/1024x1024x1024x0x1x0`: 2 kernels against example 23's one (`GemmWithKReduction`), 1.178×.
- Neither reaches the clustering bar (≥ 2 workloads with one mechanism); no gap entry.

## 6. Regression-check families

gemm_f16 (0.998 against the fastest side; XLA beats every passing CUTLASS unit, 0.53–0.90), gemm_f16f32 (0.981),
gemm_bf16 (0.974), gemm_bf16f32 (0.795), gemm_f64 (0.880; cuBLAS DMMA where it matters), grouped_f16 (0.932), and
gemm_bias_res2_f16 (0.777; its only expert, example 47's EVT kernel, accumulates in fp16 and fails the tolerance). The
fp16-accumulation units of gemm_f16 (K0116, K0119, K0129, K0132, K0139, example 47 stream-K, the CuTe tutorial) fail
the library tolerance by design.
