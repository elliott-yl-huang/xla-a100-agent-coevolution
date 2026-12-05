# Round r02 (run v2), S2–S4 triage: diagnosis

Batch 2 (training backward), XLA v_r = v2 (tag `v2`, c385181: v1 + r01's fused prefill attention). Training workloads
only (`rounds/r02/manifest.json`), pairing records `rounds/r02/pairing/` (table sha256 b475b946…, 2026-11-28T16:04Z).
The round evaluation set is sealed. All times are cold, at the A100's base clock (`ncu --clock-control base`), from the
pairing records unless an experiment is named; XLA's ABBA halves agree within 0.3% on every record quoted here.

Gaps: **r02-g1** attention backward materializes the [S, S] matrices (readable, the round's main gap);
**r02-g2** 3-D f16 convolutions run between layout transposes (readable on XLA's side; the reference is a vendor
library); **r02-g3** the f16→f32 convolution gradients pay a separate convert pass (frontend-origin, backend limit);
**r02-g4** XLA's G4 failure on `v2b_bwd_f16/2x16x16x2048x192x0x0/normal` (numerical, frontend: no compiler patch).
Regression checks only: the other conv families (parity or XLA fastest; XLA calls cuDNN everywhere).

## 1. r02-g1 — attention backward materializes the [S, S] matrices and computes masked tiles

**Symptom.** XLA trails FlashAttention-2/3 (sm80) on 15 of 19 timed shapes, by 1.30–5.05× (geomeans 1.99 f16, 1.51
bf16). XLA's time is nearly independent of the head size and of the causal mask: 4.2–6.9 ms on every shape, while the
experts take 1.07 ms (f16 2x32x32x2048x32, causal) to 5.9 ms (hd 256 softcap). Reproduce:
`python3 tools/pair.py run v2b_bwd_f16/2x32x32x2048x32x1x0/normal --xla <snapshots>/v2 --out rounds/r02/pairing`.

**Workloads and expert evidence.** v2b_bwd_f16 (14 normal + 2 scaled training workloads), v2b_bwd_bf16 (6 + 2);
corpus units K0143–K0172 (FlashAttention-2 `csrc/flash_attn/src/flash_bwd_hdim*_sm80.cu`, FlashAttention-3
`hopper/instantiations/flash_bwd_hdim*_sm80.cu`), expert notes `rounds/r02/inspect/v2b_bwd/expert.md`.

**XLA's program** (optimized HLO of the pairing compiles, `artifacts/compile/<key>/program/optimized_hlo.txt`; per-kernel
times from the cold ncu CSVs `rounds/r02/pairing/runs/<wid>/cold_{a,b}_xla.csv`): 7–12 kernels per call —
5 GEMMs (S = qs·kᵀ and dP = dO·vᵀ write [S, S] f16 matrices; dQ = dS·k, dK = dSᵀ·q, dV = Pᵀ·dO read them; Triton
`__triton_nested_gemm_fusion` 128×128 or `__cublas$lt$matmul`), two Triton block-level softmax fusions over full
2048-wide rows (`kind=__triton`, output tiles [1,1,8,2048] and [1,1,1,2048]: one recomputes P from S and writes dS, the
other recomputes P and writes it in f16), plus the scale multiply and K/V transposes. Peak memory 3.4 GB on
2x32x32x2048x32 (run log `mem_peak_bytes`). Split of XLA's time (19 timed shapes): GEMMs 2.2–3.7 ms, the other
kernels 34–60%; causal workloads take XLA as long as non-causal ones (5414 vs 5650 µs at 2x32x32x2048x32; FA2: 1072 vs
1733 µs). Example (f16 2x32x32x2048x32x1x0, 5414 µs per call; first profiled call): the two GEMMs that write [S, S]
matrices 498 and 492 µs, the two softmax fusions 2077 and 1096 µs, the three GEMMs that read them 425 (cuBLAS), 428
and 409 µs.

**Expert's program.** One backward kernel per (key/value block, batch, head) that keeps K and V resident, walks the
query blocks, recomputes P = exp2(S·scale·log2e − LSE) per tile, and runs the 5 GEMMs per tile pair with every [S, S]
tile in registers or shared memory; causal programs stop at the diagonal; D = rowsum(dO∘O) per row before the loop;
dQ through an f32 atomic accumulator and a convert kernel (FA2 `flash_bwd_kernel.h:457-689`,
`flash_bwd_launch_template.h:73-125`; FA3 `mainloop_bwd_sm80.hpp:684-833`).

**First divergent phase: P3 (fusion).** XLA has no fusion that keeps a GEMM's [S, S] output tile on chip through the
softmax gradient into the next GEMMs. Round r01's FusedAttentionRewriter (`xla/backends/gpu/transforms/
fused_attention_rewriter.cc`, matcher `xla/backends/gpu/codegen/triton/fused_attention.cc:483-702`, pass at
`xla/service/gpu/gpu_compiler.cc:2104`) matches only the forward: a softmax whose result, converted to the input type, is
used only by the second dot (every pattern instruction must have all its users inside the pattern, fused_attention.cc:
696-699). In the backward the f32 probabilities also feed the softmax gradient (rowsum(dP∘P) and P∘(dP − rowsum)), and
the only dot that reads them is dV = Pᵀ·dO, which contracts over the query dimension. So no rewriter claims the pattern,
and GemmFusion / the GEMM rewriters and priority fusion split it into the kernels above (v1 and v2 programs are
identical: step 113, `rounds/r02/inspect/g4_check/*/identity.json`).

**Explanations.**
1. *Chosen: materialization and no tile skipping (P3).* The [S, S] f16 matrices cross HBM about ten times per call
   (two GEMM outputs, two softmax passes that read S and dP and write dS and P, three GEMMs that read them), and every
   masked causal tile is computed. Consistent with: XLA's time scales with B·H·S², not with D; the non-GEMM kernels alone
   (1.5–3.4 ms) exceed the experts' whole time on 6 of 19 shapes and reach at least 75% of it on 5 more; causal costs XLA as much as non-causal.
2. *XLA's GEMMs are badly tuned (P4).* Refuted as the main cause: even XLA's GEMM time alone (2.2–3.7 ms) is above the
   expert's total on the small-head shapes (hd 32 causal: GEMMs 2.24 ms, FA2 total 1.07 ms), and a better tile cannot
   remove the softmax passes or the masked tiles.
3. *The experts compute something cheaper (D from O; no rounding of S).* Partly true: FA computes D = rowsum(dO∘O) from
   its own forward and never rounds S to the input type. The fused form below keeps the program's D = rowsum(dP∘P) and
   its rounding of S, and must still be faster; experiment X3 measures that.
4. *Timing noise.* No: every half pair agrees within 0.3%, far below 1.30.

**Counterexamples** (checkable): (a) head size above 128 (D 192, 256: 7 f16 + 2 bf16 training workloads) — the rule
must not fire there (out of the fused kernels' register budget, as r01 measured for the forward); identity check.
(b) Round r01's prefill forward workloads (cumulative suite): c1's programs must stay identical. (c) Decode and paged
families (q_len < 64): must not fire. (d) The scaled kinds (q × 100): must pass the oracle.

**Discriminating experiment X3** (`rounds/r02/inspect/experiments/inputs/x3_fused_bwd/gen_x3.py`, node steps 122 and
124): the fused form as three Triton IR kernels in one module — K1 row statistics (m, l and D = rowsum(dp·p) by an
online pass; 2 dots per tile), K2 dQ (3 dots per tile), K3 dK/dV per key tile looping over the group's query heads
(4 dots per tile); no atomics; causal programs skip masked tiles; the program's rounding steps kept (scale constant in
T, S rounded to T, softcap ops in T, P and dS rounded to T). Results: see §1.1 (filled from the records).

### 1.1 X3 results
Checks (step 122, `rounds/r02/inspect/experiments/x3_fused_bwd/`): the fused module compiles (three
`__gpu$xla.gpu.triton` custom calls, no other fusion or dot) and passes the oracle on all 15 workloads (12 normal, 3
scaled). Its worst error equals v1's to 16 digits on every MHA shape (the worst elements are set by the program's own
roundings — the f16 scale constant, S rounded to T); on grouped-query shapes it differs in both directions within the
bound (0.496 → 0.553, 0.627 → 0.545, 0.365 → 0.500), from the group sum kept in f32.
Timing (step 124, `x3_fused_bwd_t/`, cold, ABBA halves within 0.2%), speed-up of the fused form over v1's program:

| workload | v1 µs | X3 µs | speed-up |
|---|---|---|---|
| f16 2x32x32x2048x32, causal | 5419.5 | 2663.1 | 2.035 |
| f16 2x32x32x2048x64, causal | 5814.3 | 3710.5 | 1.567 |
| f16 2x32x32x2048x32 | 5550.9 | 4465.4 | 1.243 |
| bf16 2x32x32x2048x64 | 6068.3 | 6599.5 | 0.920 |
| bf16 2x32x32x2048x128 | 6944.2 | 10826.8 | 0.641 |
| bf16 2x32x8x2048x64 softcap (GQA 4) | 5933.9 | 10260.4 | 0.578 |
| bf16 2x32x8x2048x128 softcap (GQA 4) | 6857.2 | 13975.5 | 0.491 |
(the remaining 5 timed shapes: see the step-124 log and the ledger.)

Reading. The diagnosis holds where the fused form's work is small (head size 32, causal masks): removing the [S, S]
traffic and the masked tiles gives 1.24–2.04×. It does not hold for this *implementation* at head sizes 64–128 without
a causal mask: the three kernels reach only 20–41% of the A100's base-clock tensor peak (169 TFLOP/s; per-kernel ncu
times, e.g. bf16 hd 64: stats 1001, dq 1630, dk/dv 3968 µs; FlashAttention reaches about 57–60%), and they do 9 GEMMs per
tile pair against FlashAttention's 7 (deterministic dQ costs a second recompute pass). XLA's unfused program costs about
6–7 ms on every shape (memory-bound on the [S, S] traffic), so the fused form must be both efficient and do little
redundant work to win at larger heads. The dk/dv kernel is the largest part everywhere (55–60%); suspects: a per-element
f32 division (p = exp(s − m) / l), loading q and dO twice (normal and transposed), the library tanh under softcap, and
small key tiles. Variant X3b removes the first three (node step 126) — pending.

**Rung and rule.** Rung 5 of CLAUDE.md (emitter / fusion-kind extension; L4 of XLA_INTEGRATION §9), as r01's c1: a rewriter that recognizes the backward of the
frontend's attention composition (s = dot(g(q), kᵀ) → score chain → mask → softmax in f32 → P; dV = dot(convert(P)ᵀ,
dO); dP = dot(dO, vᵀ) → f32; dS = P∘(dP − rowsum(dP∘P)) [∘ (1 − t²)] → T; dQ = dot(dS, k)·c; dK = dot(dSᵀ, q)·c;
grouped-query heads through a K/V broadcast and a group reduction) and outlines it into three kCustom fusions whose
computations are the original ops (statistics: the row max, row sum and rowsum(dP∘P) reductions as a multi-output
fusion; dQ and dK/dV: the original ops with those three rows as parameters), each emitted as one Triton kernel. Not
rungs 1–4: no option or table moves the [S, S] matrices on chip, and a pass that only reorders HLO keeps them in
memory; not rung 6: no new opcode or custom call — the fusions keep the original HLO as their computations. Gates on the
rule: CUDA ≥ 8.0, padded head size ≤ 128, q_len ≥ 64, enough programs, no other users of the internal values.

**Predicted reach (training).** Changed: the 12 normal + 3 scaled training workloads with D ≤ 128 (f16: 2x32x32x2048 ×
{32, 32c, 64c, 96, 96c}, 2x32x8x2048 × {128, 64c, 96}; bf16: 2x32x32x2048 × {64, 128}, 2x32x8x2048 × {64, 128} softcap).
Unchanged: D 192/256 (9 normal + 1 scaled), every conv family, the cumulative suite's r01 programs. M3: 2 families; the
evaluation shapes of the two families with D ≤ 128 (sealed; expected several of the 12).

**Risks.** A second, larger emitter on top of c1's (more templates to maintain); grouped-query heads loop inside the
dK/dV program (fewer programs: 512 at Hkv 8, B 2); D 192/256 stay unfused; the fused form's rounding differs from the
program's in reduction order, in online statistics and in the group sum (checked by the oracle on every training shape
and kind). Does not change autotuning: the fused kernels have fixed tilings chosen by a rule; the dots they absorb are no
longer tuned; every other instruction is fingerprinted as before (decision reuse holds).

### 1.2 X3b, X3c, X3d and the tile sweeps (node steps 126, 128, 129a-129d)
All variants pass the float64 oracle on every workload and kind run (normal and scaled); cold timing, ABBA halves within
0.5%, clock control `base`; records `rounds/r02/inspect/experiments/<variant>{,_t}/`, ledger records of 2026-11-28.
- **X3b** (`gen_x3b.py`): p = exp(s - lse), lse = m + log l (no per-element division), each tile loaded once and
  transposed in registers, the hardware tanh for a 16-bit tanh (as c1): 10-20% faster than X3 everywhere (bf16 hd 64
  1.030, bf16 hd 128 0.771, f16 hd 64 causal 1.748, GQA hd 64 softcap 0.718, f16 hd 32 causal 2.477).
- **X3c** (`gen_x3c.py`): dQ by f32 atomic adds in the dK/dV kernel (7 dots per tile pair, not deterministic): slower on
  every shape (0.503-2.084; bf16 hd 64 0.756): the atomics cost more than the second recompute pass. Not used.
- **Tile sweep at hd 64** (step 129a, X3b): T1 = statistics 128 queries x 64 keys (4 warps, 3 stages), dQ 128 queries in
  32-key steps and dK/dV 128 keys in 32-query steps (4 warps, 5 stages; the shape of Triton's tutorial-06 backward):
  1.662 (bf16 hd 64) and 2.707 (f16 hd 64 causal); T2 1.386 / 2.331; T3 1.624 / 2.633 (X3b default 1.030 / 1.748).
- **X3d** (`gen_x3d.py`, step 129b): dK/dV per query head (G x the programs on grouped-query shapes), the group sum left
  to the program's own ops, which keeps its rounding; X3b's default tiles: GQA hd 64 softcap 0.752, GQA hd 64 causal
  1.758, GQA hd 128 0.764, GQA hd 128 softcap 0.677.
- **X3d with T1** (step 129c): f16 hd 32 2.499, hd 32 causal 3.889; GQA bf16 hd 64 softcap 1.141; GQA f16 hd 64
  causal 2.677.
- **X3d at padded head size 128** (step 129c T4: statistics 128x64 8 warps 2 stages, dQ 128x32 8 warps 3 stages, dK/dV
  64 keys x 32 queries 4 warps 4 stages; step 129d T5: dQ 64x32 4 warps 4 stages, dK/dV 128x32 8 warps 3 stages):
  non-causal bf16 hd 128 0.784 / 0.793, f16 hd 96 0.807 / 0.758, f16 GQA hd 128 0.788 / 0.746, bf16 GQA hd 128
  softcap - / 0.661; causal f16 hd 96 1.384 (T4) / 1.314 (T5).

Reading. With the tutorial-06 tiles and per-head dK/dV, the fused form beats v1's program on every training shape with
padded head size <= 64 (1.14-3.89x: causal or not, softcap, grouped queries). At padded head size 128 its nine dots per
tile pair cost more than the unfused program's [S, S] traffic when every score tile is computed (0.66-0.81x), and it
wins when a -inf mask lets the kernels skip about half the tiles (causal: 1.31-1.38x). Taking time as linear in the
fraction of score tiles computed (the dQ kernel's tiles: 0.531 for causal S 2048), the hd-96 pair (0.807 at 1.0, 1.384
at 0.531) puts break-even near 0.78 and 1.1x near 0.70 (0.77 and 0.69 with the hd-128 non-causal point). **Rule (c2):**
padded head size <= 64, or 128 with at most 2/3 of the score tiles computed; tiles T1 up to 64, T4 at 128. The rule names
no shape; it was set on training workloads only.

**Predicted reach (training), revised.** Changed: 9 workloads (7 normal + 2 scaled): f16 2x32x32x2048 x {32, 32 causal,
64 causal (normal, scaled), 96 causal}, f16 2x32x8x2048x64 causal; bf16 2x32x32x2048x64 (normal, scaled), bf16
2x32x8x2048x64 softcap. Unchanged by the rule: 6 workloads with padded head size 128 and no mask (f16 2x32x32x2048x96,
2x32x8x2048 x {96, 128}; bf16 2x32x32x2048x128, 2x32x8x2048x128 softcap normal and scaled), and D 192/256 (9 normal + 1
scaled). M3: 2 families.

## 2. r02-g2 — 3-D f16 convolutions run between layout transposes

**Symptom.** On the 3-D f16→f32 gradient workloads XLA runs cuDNN's tensor-core kernel between six layout kernels:
`v2c_dgrad3d_f16f32/4x16x28x28x64x64x3x3x3x1x1` 195.6 µs, of which the cuDNN kernel `sm80_xmma_dgrad_implicit_gemm_
f16f16_f16f32_f32_nhwckrsc_nhwc` 111.9 µs and 83.8 µs in `input_transpose_fusion`, `wrapped_transpose{,_1}` and cuDNN's
own `nchwToNhwcKernel`/`nhwcToNchwKernel`; torch calls the same cuDNN kernel (109.0 µs) without them (139.2 µs with
its convert). `v2c_wgrad3d_f16f32/4x16x28x28x64x128x3x3x3x1x1`: 326.6 µs, 98.6 µs (30%) in layout kernels. (Pairing
labels: dgrad3d `gap, unreadable` 1.405 — the fastest reference is torch's cuDNN path; wgrad3d `XLA fastest` against
weak references. Both families have one training shape each, so the table calls them incomplete.)

**Mechanism.** XLA's layout heuristic gives a convolution NHWC on CUDA before Hopper only when it is f16/bf16 *and*
rank 4: `xla/backends/gpu/transforms/layout_assignment.cc:169-176` ("If we're not Volta or not fp16/bfloat16, or not
conv2D, the decision is easy: Use NCHW"). A 3-D (rank-5) f16 convolution therefore gets NCDHW; cuDNN's Ampere
tensor-core kernels for it are channels-last (`…nhwckrsc_nhwc`), so cuDNN transposes in and out internally, and XLA
transposes from the frontend's channels-last layout into NCDHW and back. The comment above the branch says tensor-core
GPUs "work best using NHWC layouts" (layout_assignment.cc:143-145); Hopper excludes 3-D for a different reason (a TODO
about cuDNN's support surface, :157-164).

**First divergent phase: P2 (layout assignment)**, `HeuristicLayoutAssignment`.

**Explanations.** (1) Chosen: the rank-4 condition of the Ampere branch. (2) cuDNN picks a slower algorithm for 3-D:
refuted — its kernel time equals torch's call of it (111.9 vs 109.0 µs). (3) Noise: no (30–43% of the time).

**Counterexamples.** f32 3-D convolutions (v2c_dgrad3d_f32, v2c_wgrad3d_f32) must keep NCDHW (the rule fires only for
f16/bf16); 2-D f16 convolutions are already NHWC and must be unchanged (checked: `l3d_force_nhwc` on
v2c_dgrad2d_f16/16x56x56x128x128 leaves the program identical).

**Discriminating experiment L3D** (node steps 120 and 123): `xla_gpu_force_conv_nhwc=true` (xla.proto field 146) on the
two 3-D f16 workloads, normal and scaled, and on the f32 counterexamples. Results: §2.1.

### 2.1 L3D results
Checks (steps 120): every changed program passes; the 2-D f16 workload is unchanged. Timing (step 123,
`l3d_force_nhwc_t/`, cold, halves within 0.2% except where noted):

| workload | v1 µs | NHWC µs | speed-up | kernels v1 → exp |
|---|---|---|---|---|
| v2c_dgrad3d_f16f32/4x16x28x28x64x64x3x3x3x1x1 | 195.5 | 128.4 | 1.523 | 7 → 2 |
| v2c_wgrad3d_f16f32/4x16x28x28x64x128x3x3x3x1x1 | 327.0 | 233.7 | 1.399 | 8 → 3 |
| v2c_dgrad3d_f32/2x16x28x28x32x64x3x3x3x2x1 | 162.8 | 164.2 | 0.991 (halves 0.985, 0.997) | 5 → 5 |
| v2c_dgrad3d_f32/4x16x28x28x64x64x3x3x3x1x1 | 2616.6 | 2620.5 | 0.998 | 45 → 45 |
| v2c_wgrad3d_f32/2x8x28x28x64x64x3x3x3x1x1 | 1565.3 | 1569.9 | 0.997 | 4 → 4 |
| v2c_wgrad3d_f32/4x16x28x28x64x64x3x3x3x1x1 | 3759.9 | 3773.7 | 0.996 | 4 → 4 |

The option removes the layout kernels on the 16-bit 3-D convolutions (1.40–1.52×, the dgrad one now faster than torch's
139.2 µs) and leaves the f32 ones as they are (same kernel counts, within 1%): the rule is right to be limited to 16-bit
types, and the f32 counterexamples confirm it.

**Rung and rule.** Rung 2 of CLAUDE.md (target-gated policy; L1 of XLA_INTEGRATION §9): on CUDA compute capability 8.x, an f16/bf16 convolution with 2 or 3
spatial dimensions gets NHWC (NDHWC) layouts. Not a tuning opportunity alone: `xla_gpu_force_conv_nhwc` flips every
convolution of a module, f32 included, where cuDNN's f32 kernels are channels-first (L3D measures what it does there).
Predicted changed: v2c_dgrad3d_f16f32 and v2c_wgrad3d_f16f32 (normal and scaled); unchanged: all f32 and all 2-D
convolutions, all attention. M3: 2 families, their 12 evaluation shapes. Does not change autotuning (the conv
instructions are tuned as before, with their new layouts).

## 3. r02-g3 — f16→f32 convolution gradients pay a separate convert pass

**Symptom.** `v2c_dgrad2d_f16f32`: XLA 1.36–1.47× slower than the best CUTLASS unit (E_K0919) on 3 of 5 timed shapes;
XLA runs cuDNN's dgrad kernel writing f16, then `wrapped_convert` to f32: 29.4–57.8 µs, 21–43% of XLA's time (e.g.
32x56x56x128x256 stride 2: 180.0 + 57.8 µs vs CUTLASS 161.5 µs). CUTLASS units write f32 from their f32 accumulators in
one kernel.

**Mechanism and phase.** The rounding to f16 is in the exported module (P0): `convolution(...) -> f16`, then `convert`
to f32 (`dump/*.before_optimizations.txt` of the pairing compiles); XLA keeps it. Folding the convert into the
convolution would be excess precision, which XLA allows (`xla_allow_excess_precision`), but the library call cannot
absorb it (P4): cuDNN's legacy convolution API used by `__cudnn$convBackwardInput` has no f16-input/f32-output
configuration, and the experimental cuDNN-graph path rejects an upcast convert at a fusion output
(`conv_fusion_rewriter.cc`, IsConvFusionOutputsValid: "Disallow upcast converts at fusion outputs").
Residual after the convert: cuDNN's kernel is 1.11× slower than CUTLASS's best tile on the two strided 3×3 shapes
(105.7 vs 95.5, 180.0 vs 161.5 µs) and faster on the others — an unreadable part.

**Experiment CF** (node steps 121 and 123): `xla_gpu_experimental_enable_conv_fusion=true`: every program changes and
passes; speed §3.1.

### 3.1 CF results
Node step 123 (`rounds/r02/inspect/experiments/cf_conv_fusion_t/`, cold, clock `base`): every program changes and passes,
but the kernel counts stay (2-D dgrad 2, 2-D wgrad 3, 3-D dgrad 7: the convert stays a separate kernel, as
IsConvFusionOutputsValid predicts), and the times are 0.906-1.002x v1's: v2c_dgrad2d_f16f32 32x28x28x256x256 3x3 s2
0.913, 32x56x56x128x256 3x3 s2 0.999, 32x56x56x64x128 1x1 s2 0.906, 32x56x56x64x64 3x3 s1 1.002; v2c_dgrad3d_f16f32
0.998; v2c_wgrad2d_f16f32 1.001. No gain: not a tuning opportunity.

**Rung.** No candidate this round unless CF shows a gain: the fix needs either a cuDNN-graph engine with an f32 output
for f16 operands (an L2 predicate change in ConvFusionRewriter plus a default switch to an experimental path) or a
non-library convolution kernel; both are larger than the gap (≤ 1.47× on 3 workloads of one family).

## 4. r02-g4 — XLA's G4 failure is the frontend's scale constant

`v2b_bwd_f16/2x16x16x2048x192x0x0/normal`: max error 1.293× the bound on dV (all three outputs about 1e-3; FlashAttention
1.3–1.9e-4). v1 fails identically with the same program (step 113). The exported module multiplies q, and the dQ and
dK products, by 1/sqrt(D) rounded to f16 by jax (`stablehlo.constant dense<7.214350e-02> : tensor<f16>`, 3.5e-4 below
1/sqrt(192)); torch's same-dtype reference and the oracle use the exact scale. Experiment G4 (step 120,
`inputs/g4_exact_scale/gen_exact_scale.py`): the same module with those multiplies done in f32 with the exact constant
and rounded once passes at 0.496; every elevated margin of the family falls to about 0.50 (D 192: 0.909 → 0.499, softcap
0.591 → 0.531; D 96: 0.858 → 0.497; D 32: 0.731 → 0.499), the control with an exact f16 constant (D 64, 0.125) is
unchanged, and sending every dot to cuBLAS leaves the failure unchanged (G4b). Class: numerical, P0 (frontend).
**No compiler patch** (`references/XLA_INTEGRATION.md` §2); reported to the user. Gate: a failure of v_r (and v1), excluded
from a round-2 candidate's M2 and reported; a candidate that keeps the program's constant keeps it.

## 5. Regression checks (no gap)

v2c_dgrad2d_f16 (parity / XLA fastest; XLA pads channel counts 60/62/124 to tensor-core multiples and still beats torch),
v2c_dgrad2d_f32 (parity: the same cuDNN engine as torch), v2c_dgrad3d_f32 (parity), v2c_wgrad2d_f16, v2c_wgrad2d_f16f32,
v2c_wgrad2d_f32, v2c_wgrad3d_f32 (XLA fastest or parity against weak references: torch's cuDNN path and the units take
0.9–24 ms where XLA's cuDNN call takes 0.07–3.8 ms; e.g. 32x56x56x64x256 1×1 f16f32: XLA 71 µs, torch 3186 µs, best unit
4469 µs). Six conv families have 1–2 units each in batch 2 (one training shape per unit) and stay `incomplete`; in two
of them (dgrad2d_f32, wgrad2d_f16) no unit passes G2, and batch 2 has no further unit.
