# Round r03 (run v2), S2–S4 triage: diagnosis

Batch 3 (training forward convolutions), XLA v_r = v3 (tag `v3`, 4b036b3: v2 + round r02's fused attention
backward). Training workloads only (`rounds/r03/manifest.json`, sha256 b6ba870e…, 62 workloads in 14 families);
pairing records `rounds/r03/pairing/` (table sha256 c7c1d772…, written 2026-11-29T15:55Z). All times are cold medians
at the A100's base clock (`ncu --clock-control base`) from the pairing records and their per-kernel ncu CSVs
(`rounds/r03/pairing/runs/<wid>/cold_{a,b}_<side>.csv`, 20 calls per half), unless an experiment is named. The ratios
quoted in sections 1 to 3 have both ABBA halves within 0.3% of each other; over all 44 timed records the halves differ by
at most 1.9% (v2d_fprop2d_f16/32x56x56x256x64x1x1, parity in both). The round evaluation set was opened at 15:55:06Z for candidate
c1 only (its freeze came first); nothing here reads it.

Gaps: **r03-g1** 16-bit 3-D convolutions run between layout transposes (r02-g2's mechanism, now in the forward
direction; candidate c1, the r02 patch re-cut on v3); **r03-g2** f32 convolutions at precision HIGHEST run on CUDA
cores, while CUTLASS example 28 runs them on tensor cores as 3xTF32 (readable, three training shapes; closing it
changes the arithmetic of precision HIGHEST, so it needs the user's decision before any patch). Experiments X3T and X3T2
(§2.1): the same decomposition through XLA's own cuDNN path passes the oracle everywhere, but loses on every 2-D shape
(0.53–0.86×; the 2-D gap needs a fused kernel, rung 5) and wins on every f32 3-D shape (1.22–3.27×).
Observation, not a gap: **r03-o1** one grouped shape (per group 128 → 256 channels) for which cuDNN has no direct
kernel. Regression checks only: the other families (XLA calls cuDNN for every convolution of the round and is at parity
or ahead of every side that passed).

## 1. r03-g1 — 16-bit 3-D forward convolutions run between layout transposes

**Symptom.** `v2d_fprop3d_f16f32/4x16x28x28x64x64x3x3x3x1x1x0/normal`: XLA 189.8 µs, torch's cuDNN path 135.5 µs
(r_fast 1.401, halves 1.403 and 1.399, label `gap, unreadable`: the unit K0269 takes 238.0 µs, weak). XLA runs 7
kernels per call. cuDNN's tensor-core kernel `sm80_xmma_fprop_implicit_gemm_f16f16_f16f32_f32_nhwckrsc_nhwc_
tilesize256x64x32_stage3…` takes 105.3 µs of them, the same kernel torch calls (105.2 µs); the other 84.3 µs (44%) are
layout kernels: XLA's `wrapped_transpose{,_1}` (filter and activations into NCDHW, 5.8 + 14.4 µs), cuDNN's own
`nchwToNhwcKernel` ×2 (18.9 + 7.5 µs) and `nhwcToNchwKernel` (18.6 µs), and XLA's `input_transpose_fusion` back to
NDHWC with the f32 convert (19.1 µs). Torch: the kernel plus its f32 copy (30.3 µs).
`v2d_ssr_fprop3d_f16/4x16x28x28x32x32x3x3x3x1x1/normal` (label `parity`, 0.819, only because torch spends 44.2 µs on
three separate elementwise kernels for the scale-shift-ReLU): the same 7-kernel structure, 53.9 µs in cuDNN's kernel and
60.6 µs (53%) in layout kernels (114.5 µs). Reproduce:
`python3 tools/pair.py run v2d_fprop3d_f16f32/4x16x28x28x64x64x3x3x3x1x1x0/normal --xla <snapshots>/v3 --out rounds/r03/pairing`.

**Workloads and expert evidence.** v2d_fprop3d_f16f32 (1 normal + 1 scaled, unit K0269), v2d_ssr_fprop3d_f16 (1 + 1,
K0432, CUTLASS example 25's 3-D mainloop fusion). Both experts are channels-last end to end (NDHWC activations and
filters, f32 accumulators, one kernel, the f32 output stored by the epilogue); notes and file:line in
`rounds/r03/inspect/v2d_fprop3d/expert.md`.

**XLA's program** (optimized HLO of the pairing compiles, `artifacts/compile/<key[:32]>/program/optimized_hlo.txt`):
the cuDNN call has `dim_labels=bf012_oi012->bf012` (NCDHW), between transposes of the filter and the activations (the
latter fused with the scale-shift-ReLU in the ssr family) and a transpose back to NDHWC fused with the f32 convert. The
cuDNN workspace is input + output + filter bytes + 16 (13066256 = 6422528 + 6422528 + 221184 + 16; 6477840 for the ssr
shape): the buffers of cuDNN's own conversions to and from its channels-last kernel.

**First divergent phase: P2 (layout assignment),** `HeuristicLayoutAssignment`
(`xla/backends/gpu/transforms/layout_assignment.cc:169-176` at v3, unchanged since v1): on CUDA before Hopper a
convolution gets NHWC only when it is 16-bit and rank 4 (`conv_shape.dimensions().size() != 4` → NCHW).

**Explanations.** (1) *Chosen:* the rank-4 condition, as r02-g2 found for the 3-D gradients. (2) cuDNN picks a weaker
kernel for 3-D: refuted, XLA's call runs the same kernel as torch's in the same time (105.3 vs 105.2 µs). (3) Timing or
autotune noise: refuted, the layout kernels are 44–53% of the time, the halves agree, and L3D removes them (§1.1).

**Counterexamples.** f32 3-D forward convolutions (v2d_fprop3d_f32, 3 training shapes) must keep NCDHW; 2-D 16-bit
convolutions are NHWC already and must stay identical.

**Discriminating experiment L3D** (node step 150cz, `rounds/r03/inspect/experiments/l3d_force_nhwc{,_t}/`; ledger
experiment_result 14:53:00Z): `xla_gpu_force_conv_nhwc=true` (xla.proto field 146) on the 16-bit 3-D training
workloads (normal and scaled), the f32 3-D ones and one 2-D f16 one, exp = v3 + the option against v1.

### 1.1 L3D results

Checks: every changed program passes the oracle (normal and scaled kinds), with v1's max ratio; the 2-D f16 workload's
program is identical. Timing (cold, ABBA halves):

| workload | v1 µs | NHWC µs | speed-up (halves) | kernels v1 → exp |
|---|---|---|---|---|
| v2d_fprop3d_f16f32/4x16x28x28x64x64x3x3x3x1x1x0 | 185.1 | 122.5 | 1.511 (1.513, 1.510) | 7 → 2 |
| v2d_ssr_fprop3d_f16/4x16x28x28x32x32x3x3x3x1x1 | 112.6 | 74.3 | 1.515 (1.515, 1.515) | 7 → 3 |
| v2d_fprop3d_f32/2x8x28x28x32x64x3x3x3x1x1x0 | 452.0 | 495.9 | **0.911** (0.912, 0.911) | 4 → 2 |
| v2d_fprop3d_f32/4x16x28x28x64x64x3x3x3x1x1x0 | 2605.8 | 2610.0 | 0.998 (0.998, 0.999) | 45 → 45 |
| v2d_fprop3d_f32/2x8x28x28x32x32x3x3x3x1x1x2 | 304.5 | 330.9 | **0.920** (0.923, 0.917) | 4 → 3 |

The option removes the layout kernels of the 16-bit 3-D convolutions (1.51×, faster than torch's 135.5 µs on the
f16→f32 shape) and makes two of three f32 3-D convolutions slower: the rule must stay limited to 16-bit types, as r02's
was. (r02's L3D left the f32 3-D gradients within 1%; the forward f32 ones here lose up to 9%.)

**Rung and rule.** Rung 2 of CLAUDE.md (target-gated policy; L1 of XLA_INTEGRATION §9). r02 c1's rule, unchanged: on
CUDA compute capability 8.x a 16-bit (f16/bf16) convolution with 3 spatial dimensions gets NDHWC layouts as 2-D ones
get NHWC; f32 convolutions and other GPUs keep theirs. It covers every convolution kind (forward, backward data,
backward filter): r02's training evidence was the two gradients, r03's is the forward. Not a tuning opportunity alone:
`xla_gpu_force_conv_nhwc` flips every convolution of a module, f32 included, and L3D shows that this loses on f32.
Predicted changed: v2d_fprop3d_f16f32 and v2d_ssr_fprop3d_f16 (normal and scaled) and their evaluation shapes; in the
cumulative suite r02's v2c_dgrad3d_f16f32 and v2c_wgrad3d_f16f32 workloads and their r02 evaluation shapes. Predicted
unchanged: every f32 convolution, every 2-D convolution, attention, GEMMs. M3: 2 r03 families, 12 r03 evaluation
shapes. Does not change autotuning. Candidate **c1** (S6 development check: node step 152w, ledger 15:54:31Z).

## 2. r03-g2 — f32 convolutions at precision HIGHEST run on CUDA cores; example 28 runs them on tensor cores (3xTF32)

**Symptom.** v2d_fprop2d_f32, three of six timed training shapes, against CUTLASS example 28
(`examples/28_ampere_3xtf32_fast_accurate_tensorop_fprop`, corpus unit K0891), which passes the oracle on every shape it
accepts (max ratio below 0.01 of the bound, like XLA's):

| workload (normal) | XLA µs (kernels) | XLA's cuDNN conv µs | XLA layout µs | example 28 µs | torch µs | r_fast (halves) |
|---|---|---|---|---|---|---|
| 16x28x28x64x64x3x3 s1 | 122.4 (5) | 97.3 (Winograd, FMA) | 25.1 | 66.0 | 128.3 | 1.856 |
| 16x56x56x64x128x3x3 s2 | 262.7 (5) | 222.4 (implicit GEMM, FMA) | 40.4 | 114.1 | 741.0 | 2.303 |
| 16x56x56x64x64x3x3 s1 | 307.8 (5) | 260.0 (Winograd, FMA) | 48.0 | 216.7 | 626.3 | 1.421 |

On the family's other three shapes example 28 refuses the problem (the bias-ReLU and residual epilogue kinds, which its
wrapper does not implement, and C = 62, not a multiple of its 4-element accesses), and XLA is at parity with or faster
than the f32 SIMT units (K0742, K0743, K0752: 0.459–0.505 of their time) and torch. The single-pass TF32 units K0741
and K0751 fail the oracle (1.16–1.48 × the bound) on every shape they accept: TF32 alone is not accurate enough here.
Reproduce: `python3 tools/pair.py run v2d_fprop2d_f32/16x56x56x64x128x3x3x2x1x0/normal --xla <snapshots>/v3 --out rounds/r03/pairing`.

**Expert mechanism** (example 28, `ampere_3xtf32_fast_accurate_tensorop_fprop.cu`, read-only): `DefaultConv2dFprop` with
f32 NHWC activations, filters and output (:64-72), CTA 128x64x16, warps 64x32x16, TF32 `mma.sync` 16x8x8 (:81-87),
3 stages, optimized iterator (:93-96), and the math operator `cutlass::arch::OpMultiplyAddFastF32` (:122): each f32
operand fragment is split in registers into a TF32 "big" part and a TF32 "small" remainder, and every product is
computed as big·big + big·small + small·big on tensor cores with f32 accumulation (the small·small term is dropped).
The file builds the same kernel with plain `OpMultiplyAdd` (1xTF32) at :127-141 for comparison. One kernel, no
workspace, no layout conversion.

**XLA's program** (optimized HLO of the pairing compiles): XLA's layout assignment gives f32 convolutions NCHW
(`dim_labels=bf01_oi01->bf01`), so three transposes surround the cuDNN call (20–40% of the time above; cuDNN's f32
kernels are channels-first, so this part is not the gap: torch transposes too). The cuDNN engines it picks are FMA
kernels: `_5x_cudnn_ampere_scudnn_winograd_128x128_ldg1_ldg4_relu_tile148t_nt_v1` (with `generateWinogradTilesKernel`) and
`_5x_cudnn_ampere_scudnn_128x128_relu_small_nn_v1`. No tensor-core engine is considered: the autotuner allows TF32 only
when every operand precision is at most HIGH (`xla/backends/gpu/autotuner/cudnn.cc:335-340`), the exported convolution
has `precision_config = [HIGHEST, HIGHEST]` (`artifacts/mlir/x64_prec-highest_sdpa-ref/v2d_fprop2d_f32/*/w.mlir`), and
the engine filter drops tensor-core engines when TF32 is not allowed (`xla/stream_executor/cuda/cuda_dnn.cc:2712-2735`,
`CreateOpRunners` :5414-5530). cuDNN has no 3xTF32 engine.

**First divergent phase: P4 (backend and configuration)**, the arithmetic XLA's cuDNN path may use for a HIGHEST f32
convolution. XLA has the mechanism for dots only, and only on request: `DotAlgorithmRewriter`
(`xla/backends/gpu/transforms/dot_algorithm_rewriter.cc:298-304`, case `ALG_DOT_TF32_TF32_F32_X3` at :378) splits the
operands with the TF32 mask and sums three TF32 dots, replacing a non-finite partial sum by zero before the last term
(:177-232); a StableHLO convolution carries no algorithm field, so nothing can request it for a convolution.

**Explanations.** (1) *Chosen:* the arithmetic: FMA kernels (19.5 TFLOP/s peak) against TF32 tensor cores (156 TFLOP/s
peak) at the same f32-level accuracy; cuDNN's FMA kernel alone is slower than example 28's whole call on every gap
shape (97.3 vs 66.0, 222.4 vs 114.1, 260.0 vs 216.7 µs). (2) The layout transposes: a part of XLA's time (20–40%) but
not the gap: without them XLA would still trail by 1.20–1.95×; torch, whose tensors are channels-last like the
expert's, has cuDNN transpose them to NCHW as well and is slower than XLA. (3) Noise: no (both halves agree within 0.3%; 1.4–2.3×).

**Semantics.** Closing the gap changes the arithmetic of precision HIGHEST. 3xTF32 is not f32 FMA arithmetic: the
products are exact, the small·small term is dropped and the small parts are rounded to TF32, so results differ from
f32 at the level of a few f32 rounding errors; non-finite inputs need the dot rewriter's NaN guard. XLA maps HIGHEST to
full f32 for dots and convolutions and offers 3xTF32 only as an explicit dot algorithm. Making it the default for a
HIGHEST convolution is a change of the precision contract, which falls under CLAUDE.md's stop condition (a requirement
that cannot be met without changing program semantics): **no candidate this round without the user's decision.**

**Counterexamples.** Where XLA's FMA kernel is already ahead (16x56x56x62x120: 0.511 against the units; the bias-ReLU
and residual epilogue shapes), a rule for every HIGHEST f32 convolution must not lose; an f32 deconvolution and an f32
3-D convolution (other families the same rule would reach).

**Discriminating experiment X3T** (node step 161, `rounds/r03/inspect/experiments/x3t{,_t}/`, inputs and generator
`rounds/r03/inspect/experiments/inputs/x3t_tf32x3/`): the same 3xTF32 decomposition stated in StableHLO (TF32 split
of both operands by integer operations, three DEFAULT-precision convolutions, f32 sums), compiled by v3 as the exp
side against v1, on the three gap shapes, the family's other shapes, one deconvolution, one 3-D convolution and two
scaled kinds. It measures how much of the gap XLA's own cuDNN path can recover without a new kernel. Results: §2.1.

### 2.1 X3T and X3T2 results

X3T (node step 161, ledger experiment_result 19:11:51Z) and its follow-up X3T2 (steps 162a and 162b,
`tacc/steps/r03_x3t2.sh`, ledger 19:47:55Z; records `rounds/r03/inspect/experiments/{x3t,x3t3d,x3tn3d,x3tn2d}{,_t}/`):
exp = v3 compiling the edited module (three DEFAULT-precision convolutions of TF32-split operands, f32 sums), against
v1, in one ABBA session per workload; cold medians at the base clock, both halves within 0.3%; training workloads only.
X3T2 adds the other f32 3-D training workloads, and runs the same modules with `xla_gpu_force_conv_nhwc=true`
(xla.proto 146) to see whether the 2-D loss is the layout conversions.

**Correctness.** Every exp program passes the float64 oracle: 23 checks, the scaled kinds included. Its largest error is
2.8–23 times v1's (max ratio to the bound 0.0037–0.0114, v1 0.0005–0.0018): not f32 arithmetic, but within 1.2% of the
bound on these shapes.

**Speed with v3's own layouts.** "Conv kernels" is the sum of the convolution kernels alone (exp: the three TF32
kernels; v1: cuDNN's FMA kernel or kernels), from the ncu CSVs of the same runs:

| workload (normal) | v1 µs (kernels) | exp µs (kernels) | v1 ÷ exp | conv kernels µs, exp vs v1 |
|---|---|---|---|---|
| fprop2d 16x28x28x64x64x3x3 s1 | 122.5 (5) | 229.9 (17) | **0.533** | 108.5 vs 91.1 (Winograd) |
| — bias-ReLU epilogue | 122.5 (5) | 229.7 (17) | 0.534 | 108.4 vs 91.1 |
| — residual epilogue | 126.2 (5) | 237.2 (17) | 0.532 | 107.6 vs 90.9 |
| fprop2d 16x56x56x64x128x3x3 s2 | 262.7 (5) | 315.6 (15) | **0.832** | 148.2 vs 217.3 (implicit GEMM) |
| fprop2d 16x56x56x64x64x3x3 s1 | 307.8 (5) | 457.3 (15) | **0.673** | 280.0 vs 253.8 (Winograd) |
| fprop2d 16x56x56x62x120x3x3 s1 | 544.4 (5) | 630.4 (15) | 0.864 | 425.9 vs 471.0 (Winograd) |
| deconv2d 16x56x56x64x64x3x3 | 306.9 (5) | 457.0 (15) | 0.672 | 280.0 vs 253.7 |
| fprop3d 2x8x28x28x32x64x3x3x3 | 452.4 (4) | 252.8 (13) | **1.789** | 177.8 vs 430.5 (implicit sgemm) |
| fprop3d 2x8x28x28x32x32x3x3x3, residual | 305.6 (4) | 250.3 (13) | **1.221** | 175.4 vs 283.9 |
| fprop3d 4x16x28x28x64x64x3x3x3 | 2612.7 (45) | 800.1 (14) | **3.265** | 619.9 vs 2176.4 (cuDNN's FFT path, 45 kernels) |

Bold: the three gap shapes and the three f32 3-D training shapes. The rest of each exp program is XLA's split and sum
fusions and, around every TF32 convolution, cuDNN's own layout conversions (`nchwToNhwcKernel` for input and filter,
47–92 µs per module): v3 gives f32 convolutions NCHW, and cuDNN's TF32 engines run NHWC.

**With the channels-last option** (X3T2): 3-D 1.600, 1.074, 2.955 (default layout 1.789, 1.221, 3.265); 2-D 0.587,
0.806, 0.645, 0.802 and the deconvolution 0.643 (default 0.533, 0.832, 0.673, 0.864, 0.672). Slower than the default
layout in 7 of 8 cases; the exception (16x28x28x64x64) still loses.

**Reading.**
1. *Accuracy is not the obstacle:* 3xTF32 passes everywhere, as example 28 does.
2. *2-D:* XLA's own cuDNN path cannot reach the expert this way. On the 64-channel stride-1 shapes the three TF32 kernels
   alone take longer than cuDNN's one Winograd FMA kernel; on the stride-2 and C 62 / K 120 shapes they are faster, but
   the split, sum and layout work eats the margin; channels-last layouts do not change that. Example 28 runs the same
   arithmetic in one kernel (66.0, 114.1 and 216.7 µs on the gap shapes, cross-session pairing records), faster than
   even the three TF32 kernels' sum: it splits the fragments in registers between the shared-memory loads and the MMAs,
   so the operands are read once. Of X3T's planned alternatives, "the arithmetic, recovered by the decomposition" is
   refuted for 2-D, "the single fused kernel" is supported, and "the layout" is not the main cause.
3. *3-D:* cuDNN's FMA engines are slow for f32 3-D convolutions (an implicit sgemm kernel, or a 45-kernel FFT path), and
   its TF32 engines are fast, so the unfused decomposition is faster on all three f32 3-D training shapes, 1.22–3.27×
   (geomean 1.925). This is a different symptom from r03-g2's: the pairing found no gap on that family (all three
   shapes labelled parity; at most the f32 SIMT unit K0271 is 1.14× faster than XLA, on 2x8x28x28x32x64, below the 1.25
   threshold and with FMA arithmetic like XLA's); the evidence for 3xTF32 there is this controlled A/B.

**Rung and rule.** The rule proposed before X3T is refuted: a rung-3 pass (the convolution analog of
`DotAlgorithmRewriter`) for every HIGHEST f32 convolution would make the gap family itself 0.53–0.86× (M5). What remains:
- *The 2-D gap needs the fused form, rung 5:* a 3xTF32 implicit-GEMM convolution kernel emitted by XLA (or a custom
  kernel), as example 28's. One expert unit shows the mechanism. Not attempted this round.
- *A narrower rung-3 rule, for 3-D only:* on compute capability ≥ 8.0, an f32 convolution with 3 spatial dimensions
  whose operand precisions are HIGHEST becomes three TF32 convolutions of split operands with an f32 sum and the dot
  rewriter's guard for non-finite partial sums. It is supported on 3 of 3 training shapes. It changes the arithmetic of
  precision HIGHEST (the semantics paragraph above), so **no candidate without the user's decision.** If accepted:
  predicted changed v2d_fprop3d_f32 and the f32 3-D convolutions of the cumulative suite (r02's f32 3-D gradients, whose
  effect is not measured: cumulative workloads are not training evidence); predicted unchanged every 2-D convolution,
  every 16-bit convolution, attention and GEMMs. Counterexamples: the 2-D f32 shapes (identity), and the smallest f32
  3-D shape, where the split and sum work weighs most against the convolution (1.221 here). Changes autotuning: no (each sub-convolution is
  tuned as usual; three convolutions to tune instead of one).

## 3. r03-o1 (observation, not a qualifying gap) — one grouped shape: cuDNN splits the convolution per group

**Symptom.** `v2d_group2d_f16/32x28x28x256x512x3x3x1x1x2/normal` (per group 128 → 256 channels): XLA 358.1 µs, unit
K0879 271.3 µs (r_fast 1.320, halves 1.319 and 1.321, `gap, readable`); torch's cuDNN call 359.6 µs. On the other 7
grouped f16 training shapes and the f16→f32 one, XLA is at parity with the fastest side (0.825–1.008).

**Mechanism** (`rounds/r03/inspect/v2d_group2d/expert.md`). XLA hands cuDNN the NHWC tensors with
`feature_group_count=2`. The autotuner chose engine 45, which runs the grouped convolution as one dense convolution per
group: per group `nhwcSliceCKernel` gathers the group's input channels (20.7 µs), a dense
`cutlass_tensorop_f16_s16816fprop_optimized_f16_128x128_32x3_nhwc_align8` kernel runs (122.4 µs) and a second
`nhwcSliceCKernel` scatters its 256 output channels into the output (35.5 µs). The workspace is the two gathered
buffers (input 12845056 + output 25690112 + 32 bytes); 31% of the call is gather and scatter. On every other grouped
shape the autotuner chose engine 22, one NHWC grouped kernel with no workspace. The units map CTAs to groups and read
each group's channels in place (`include/cutlass/conv/kernel/implicit_gemm_convolution.h:299-304`).

**First divergent phase: P4**, the cuDNN engine set. Node step 152x (ledger experiment_result 15:51:12Z,
`rounds/r03/inspect/experiments/grp_autotune_log/`) logged every configuration XLA's autotuner measured (xla.proto
576 `xla_dump_autotune_logs_to`, fresh autotune): on the 128 → 256 shape cuDNN 9.28.1 offered 12 configurations of
engines 21, 27 and 45, every one with a gather workspace; the fastest, engine 45 at 332.8 µs, is the one in the pairing
program. On the 128 → 128 control it offered engine 22 (direct, 134.1 µs) and chose it. So cuDNN has no direct kernel
for this per-group shape; no engine choice or option in XLA reaches the expert (explanations "a direct engine exists
but measured slower" and "autotune noise" are refuted).

**Why it is not a gap of this round.** One training workload, the only one with more output than input channels per
group; the clustering rule needs ≥ 2 workloads (or one severe capability gap). Recorded for later rounds: a grouped
family with channel multiplier > 1 would test a rule (for example, G·m groups over channel-repeated input, which keeps
the FLOPs and adds one input copy, or per-group strided views).

## 4. Regression checks (no gap)

| family | units (timed shapes) | outcome | r_fast range (geomean) | note |
|---|---|---|---|---|
| v2d_fprop2d_f16 | 12 (12) | paired, parity | 0.781–1.014 (0.906) | XLA ahead of every unit (0.158–0.582); unaligned C (58, 60, 62) padded by XLA to 64 with two small kernels and still ahead of torch; the alignN units with f16 accumulators (K0282–K0286) fail the library tolerance |
| v2d_group2d_f16 | 8 (8) | paired, gap on one shape | 0.907–1.320 (1.015) | §3 |
| v2d_fprop2d_f32 | 6 (6) | paired, gap on three shapes | 0.511–2.303 (1.121) | §2 |
| v2d_fprop2d_f16f32 | 3 (3) | incomplete | 0.835–1.116 | §5 |
| v2d_fprop3d_f16f32 | 1 (1) | incomplete | 1.401 | §1 |
| v2d_ssr_fprop3d_f16 | 1 (1) | incomplete | 0.819 | §1 (7 kernels; parity only because torch is slower) |
| v2d_fprop3d_f32 | 3 (3) | incomplete | 0.854–1.140 | L3D counterexamples |
| v2d_deconv2d_f32 | 3 (3) | incomplete | 0.795–0.972 | SIMT units 3.4–8.1× slower than XLA |
| v2d_ssr_fprop2d_f16 | 1 (1) | incomplete | 0.840 | XLA fuses the scale-shift-ReLU into one elementwise kernel before cuDNN; example 25's mainloop fusion is slower |
| v2c_ssr_wgrad2d_f16 | 1 (1) | incomplete | 0.057 | weight gradient: torch's cuDNN path and example 26 are 17–26× slower (weak references) |
| v2d_group2d_f16f32 | 1 (1) | incomplete | 0.825 | |
| v2d_b2b2d_f16 | 2 (2) | incomplete | 0.386–0.446 | §6 |
| v2d_deconv2d_f16 | 1 (1) | incomplete | 0.966 | §6 |
| v2d_depthwise2d_f16 | 1 (1) | incomplete | 0.921 | §6 |

"Incomplete": fewer than 3 timed shapes (families of 1 or 2 units in batch 3) or no expert that passes on 3 shapes.

## 5. Frontend-origin difference (r02-g3 again, no compiler patch)

The f16 → f32 families (v2d_fprop2d_f16f32, v2d_group2d_f16f32, v2d_fprop3d_f16f32, the ssr families) export a
16-bit convolution followed by an explicit `stablehlo.convert` to f32 (`artifacts/mlir/x64_prec-highest_sdpa-ref/
v2d_fprop2d_f16f32/32x56x56x64x128x3x3x1x1x0/w.mlir`): the f16 rounding of the result is the program's semantics. The
f32-output experts (K0754, K0269, examples 16, 17, 25, 42) store their f32 accumulators directly, which is a different
and more precise program. XLA pays one convert pass, fused with the epilogue's elementwise work where there is some,
and stays at parity (1.035, 1.116 and 0.835 against the units). The cuDNN-graph option (CF, xla.proto 455; node step
150cz) takes the convert and the bias-ReLU into one cuDNN kernel on the epilogue workload and is slower (0.925×); on
the other four workloads it changes the programs and nothing else (0.998–1.000×).

## 6. Families without a passing expert (S1b rule)

v2d_deconv2d_f16 (unit K0890, example 34), v2d_depthwise2d_f16 (K0299, example 46) and v2d_b2b2d_f16 (K0607 and K0610,
example 13 with register-file and shared-memory residency) fail the library tolerance on every shape they accept: their
accumulators are fp16, which the contract's tolerance rule says can exceed FWD_TOL. Batch 3 has no further unit of
these families, so the S1b rule added none (ledger stage_end S1b, 15:55:47Z). Against torch's cuDNN path XLA is at
parity (0.921, 0.966) or well ahead on the back-to-back pair (0.386, 0.446: two cuDNN calls, each with its bias and
ReLU fused (`__cudnn$convBiasActivationForward`), against torch's separate kernels). No mechanism claim can be read from these experts.
