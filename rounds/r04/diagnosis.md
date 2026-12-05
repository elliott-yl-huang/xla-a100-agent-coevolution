# r04 diagnosis: fam04 (f32 GEMM at f32 accuracy) and fam14 (grouped fp16 GEMM), v_r = v4

v4 = `f3d13caa018f`. Training workloads only (`rounds/r04/manifest.json`). All times are ncu kernel times at the A100's base clock (765 MHz), cold, median of the ABBA halves unless marked "reduced" (`references/MEASUREMENT.md` §7). Ratios are v4 time / other time; above 1 means the other side is faster.

Evidence:
- the pairing table: `pairing/pairing_table.json` (job 3624450 and 3625853);
- XLA-side notes: `inspect/fam04/xla.md`, `inspect/fam14/xla.md`, `inspect/fam04/xla_source_v4.md`;
- expert-side notes: `inspect/fam04/expert.md`, `inspect/fam14/expert.md`;
- the discriminating experiments: job 3626753, `inspect/experiments/` (log `knob.3626753.out`, records `<experiment>/{check,timing}`, the exp-side programs `programs/<compile key>/program/`). Follow-up job 3628949 (F3–F5) is queued; §4 lists what it decides.

Reproduce one experiment side (on a compute node, inside a job, as `tacc/knob_experiments.slurm` does):
```
python tools/run_workload.py fam04/1775x4322x952/normal --side v1=$WORK/xla_a100/snapshots/v4 \
  --side exp=$WORK/xla_a100/snapshots/v4 --exp-input rounds/r04/inspect/experiments/modules/fam04_1775x4322x952_x3.mlir \
  --steps check,time --out <dir>
```
(`--exp-flags=<option>=<value>` for an option experiment; the knob script passes exactly these arguments.)

## 1. Pairing

| Workload | v4 µs | Best expert µs (kernel) | v4 / expert | Label |
|---|---|---|---|---|
| fam04/1775x4322x952 | 1879.7 | 839.3 (CUTLASS 3xTF32, alignment 1) | 2.24 | gap, readable |
| fam04/3277x181x51 | 20.2 | 17.9 (same) | 1.13 | parity |
| fam04/43x2549x28 | 11.6 | 14.6 (same; cuBLAS 13.2) | 0.80 | parity |
| fam04/949x25x227 | 14.6 | 33.3 (same; cuBLAS 20.9) | 0.44 | XLA fastest |
| fam14/1928x728x249x60x556x52x11x3 | 168.5 | 59.2 (CUTLASS example 24, grouped) | 2.85 | gap, readable |
| fam14/2120x1000x1x5x1x25 | 101.2 | 35.9 (same) | 2.82 | gap, readable |
| fam14/528x2000x1x2x8x36 | 136.2 | 58.3 (same) | 2.34 | gap, readable |
| fam14/752x400x2x459 | 34.9 | 24.4 (same) | 1.43 | gap, readable |

Both gaps are readable: the fast experts are open-source CUTLASS kernels written for sm_80.

## 2. Experiments (job 3626753, 2026-12-01 09:49–10:51Z, c301-002)

Every exp program compiled and passed the oracle check, normal and scaled kinds. Each exp side is one fresh compile (§6 below on noise).

| Experiment | What it emulates | 1775x4322x952 | 3277x181x51 | 43x2549x28 | 949x25x227 |
|---|---|---|---|---|---|
| F1 `xla_gpu_enable_triton_gemm=false` | cuBLAS only | 1.270 | 0.995 | 1.000 | **0.699** |
| F2 algorithm `ALG_DOT_TF32_TF32_F32_X3` | a rule "HIGHEST f32 dot → 3xTF32" | **1.826** | 1.087 | 1.307 | 0.941 |

| Experiment | What it emulates | 1928x728 (G = 6) | 2120x1000 (G = 4) | 528x2000 (G = 4) | 752x400 (G = 2) |
|---|---|---|---|---|---|
| G1 `xla_gpu_experimental_enable_horizontal_fusion=true` | existing option | 1.077 | unchanged | 1.131 (reduced) | unchanged |
| G2 one `chlo.ragged_dot` + `xla_gpu_experimental_use_ragged_dot_fusion=true` | cuDNN grouped GEMM | 0.855 | 2.296 | 4.589 (reduced) | 1.307 |
| G3 one `chlo.ragged_dot`, no option | a rule "per-group dots + concatenate → ragged dot" | **0.855** | **2.286** | **4.558** (reduced) | **1.302** |

"(reduced)": at 528x2000 v4's check run took 121.5 s, so its side was timed with the reduced protocol (3 samples, 4 launches each, median 136.7 µs); the exp side has the full protocol. The knob summary omitted these three rows; they are computed from the timing records and recorded in the ledger.

Absolute times after the experiment, against the expert:
- fam04/1775x4322x952 with X3: 1028.3 µs, 14.2 TFLOP/s, expert 839.3 µs: 1.23 left (2.24 before).
- fam14 with the ragged dot: 44.4 vs 35.9 µs (1.24 left), **30.0 vs 58.3 µs (XLA faster than CUTLASS)**, 26.8 vs 24.4 µs (1.10 left); 197.5 vs 59.2 µs at G = 6 (worse than v4's 168.9).

## 3. Gap r04-g1: f32 GEMMs at HIGHEST run on the FP32 FMA units (fam04)

**Symptom.** 2.24 behind CUTLASS at 1775x4322x952; 1.13 at 3277x181x51.

**Workloads.** fam04/1775x4322x952/normal, /scaled; fam04/3277x181x51/normal. The small shapes 43x2549x28 and 949x25x227 have no gap (XLA ties or wins).

**Mechanisms.**
- Expert (`inspect/fam04/expert.md`): CUTLASS's 3xTF32 GEMM. Each f32 operand is split into a TF32 "big" part and a TF32 remainder; big·big, big·small and small·big are summed on TF32 tensor cores (`mma.sync ... tf32`) with f32 accumulation. Three tensor-core products cost less than one FP32 FMA product on the A100: 3xTF32 reaches 17.4 TFLOP/s at the base clock, above the 10.6 TFLOP/s SIMT peak.
- XLA v4 (`inspect/fam04/xla.md`): the dot has `operand_precision={highest,highest}` and no algorithm (`ALG_UNSET`). Every shape runs on FP32 FMA: the Triton GEMM's PTX has 2048 `fma.rn.f32` and no `mma` at 1775x4322x952; cuBLASLt's `ampere_sgemm_128x32_nn` at 3277x181x51.
- v4 already has the expert's algorithm: `ALG_DOT_TF32_TF32_F32_X3` is supported on CUDA ≥ Ampere for f32 (`xla/service/algorithm_util.cc` `IsSupportedDotAlgorithmOnGpu`), and so are `ALG_DOT_BF16_BF16_F32_X6` and `_X9` (`:355-359`). StableHLO reaches all three (`xla/hlo/translate/mhlo_to_hlo/attribute_exporter.cc:476-483,522-529`). Nothing maps HIGHEST to any of them (no option in `xla/xla.proto`).

**First divergent phase.** Algorithm selection for the dot, before emission. Once the dot reaches the Triton GEMM emitter with f32 HIGHEST and `ALG_UNSET`, an FMA kernel is the correct lowering; the decision that differs from the expert is that no algorithm with tensor-core products is chosen.

**Three explanations.**
1. *No tensor-core algorithm is selected for HIGHEST f32 (chosen).* F2 sets only the algorithm, and the same compiler then emits 96 `mma.sync ... tf32` and 32 `cvt.rna.tf32` per unrolled K step with no FMA (`programs/11243d48.../program/dump/module_0000.jit_jax_func.1.ptx`). It runs 1.83 x faster, within 1.23 of the expert.
2. *XLA's SIMT kernel is poor.* Partly true: cuBLAS's SIMT sgemm is 1.27 x faster at the large shape (F1; equal to torch.matmul's 1478.9 µs). But SIMT cannot exceed 10.6 TFLOP/s, and the expert runs at 17.4: explanation 2 is at most 1.27 of the 2.24. Why the autotuner preferred the slower Triton kernel is not established (the autotune cache keeps only the winner; F5 in job 3628949 dumps the autotuner's log).
3. *Autotuning noise.* Rejected for the large effect: the v4 and F2 programs differ in structure (FMA against tensor-core instructions), not in one tile choice. Not rejected for the small ratios (0.94, 1.09, 1.31): one compile per side.

**Counterexamples.**
- 949x25x227: the rule fires and the program changes, but F2 is 0.941 (14.4 → 15.3 µs). A rule that fires here may break M5 (1.05) if this reproduces. It must be confirmed with a second fresh compile, or the rule must exclude such shapes. See §6, the size gate.
- fp16 dots must be unchanged (identical programs): fam01, fam11, fam14, fam20. All their exported dots are f16 x f16 → f16 (`artifacts/mlir/x64_prec-highest_sdpa-ref/<family>/*/w.mlir`, 0 f32 dots in 41 modules).

**Rung and rule.** L2, a target-gated policy (no new op, no new option). On CUDA ≥ sm_80, an f32 x f32 → f32 dot with HIGHEST on both operands and `ALG_UNSET` gets a multi-pass tensor-core algorithm that XLA already supports: `ALG_DOT_TF32_TF32_F32_X3` (measured) or `ALG_DOT_BF16_BF16_F32_X6` (F3, queued).
- Rung 1 (tuning) does not fit: no option maps HIGHEST to an algorithm, and F1 (an option) is the SIMT gap only.
- Rung 3 and up are not needed: the emitter already emits the algorithm.

**Predicted reach.**
- fam04: every shape that passes the gate.
- The model suite (read only to predict reach, not as motivation): v4's HLO has f32 HIGHEST dots in 8 of the 12 models:
  - MLP L3_3: 16 of 1024 x 1024, one 1024 x 8192;
  - transformers L3_29 (28 dots) and L3_32 (38 dots, 10 to 40 rows);
  - RNN L3_34: 512 dots of 8 rows;
  - L3_46: [204800, 48] and a batched [2048, 32, 512];
  - one classifier dot each in the CNNs L3_10, L3_19 and L3_27.

  The 4 models without dots are predicted unchanged.

**Numerics.**
- The contract is a relative Frobenius error ≤ 1e-4. F2's errors are 1.5e-7 to 4.2e-7 (v4's FMA kernels: 0.9e-7 to 5.5e-7), normal and scaled kinds.
- 3xTF32 keeps about 22 significand bits per operand (TF32 big part 11, remainder 11) and drops the small·small product. 6xBF16 splits each operand into three 8-bit parts (24 bits) and keeps the six largest of the nine products.
- JAX documents HIGHEST as "On TPU: performs float32 computations in 6 bfloat16 [passes] ... On GPU: uses float32" (jax 0.12.1, `jax/_src/lax/lax.py:2338-2340`). So XLA's TPU backend already implements HIGHEST as 6 bf16 passes, while the GPU behaviour documented today is plain f32.

**Experiments still queued (job 3628949).**
- F3, F4: the same modules with `ALG_DOT_BF16_BF16_F32_X6` and `_X9`, for their speed and errors.
- F5: v4 with `xla_dump_autotune_logs_to`, for explanation 2.

**Risks.**
- **Semantics (the main one).** Mapping HIGHEST to a multi-pass algorithm changes what the GPU backend computes for every f32 HIGHEST dot. Every result stays within f32-level error, but the bits are not those of a sequential FMA dot. This is the user's decision (§7 of `strategies.md`), then `/xla-ir-review`'s.
- **M5 on small dots.** These are 949x25x227 and the RNN's 512 eight-row dots, depending on the gate.
- **M3 if gated.** Reach needs ≥ 5 of the 6 fam04 evaluation shapes, since models are not families, or a second family. A size gate that excludes small shapes could leave fewer than 5.

## 4. Gap r04-g2: a grouped GEMM written as per-group dots and a concatenate (fam14)

**Symptom.** 1.43 to 2.85 behind CUTLASS's grouped GEMM on all four shapes.

**Workloads.** fam14/1928x728x249x60x556x52x11x3/normal, fam14/2120x1000x1x5x1x25/normal, fam14/528x2000x1x2x8x36/normal, fam14/752x400x2x459/normal and /scaled.

**Mechanisms.**
- Expert (`inspect/fam14/expert.md`): CUTLASS example 24, one persistent kernel, min(tiles, 216) CTAs, walking the tiles of every group and writing each tile into C_cat's rows. No concatenate.
- XLA v4 (`inspect/fam14/xla.md` §2–3):
  - one Triton fp16-mma GEMM fusion per group, launched one after another, most with fewer CTAs than the 108 SMs;
  - then a concatenate copy (8.2 to 9.8 µs);
  - a one-row group is rewritten by `DotStrengthReduction` (`gpu_compiler.cc:1021`; `dot_strength_reduction.cc:689-732`) into multiply + reduce, which priority fusion may place inside the concatenate's fusion as a serial K loop per thread (43.5 µs of 101.2 at 2120x1000, 76.2 of 136.2 at 528x2000).

**First divergent phase.** HLO optimization: no pass recognises G dots over consecutive row slices of one operand, each with its own slice of a stacked rhs, concatenated in order, as one grouped GEMM. v4 has the grouped form (`ragged-dot`, from frontends that emit it). Its sm_80 lowering, the expansion seen in G3, is one launch.

**What v4 does with a ragged dot on sm_80** (G2 = G3: the optimized HLO is identical on all 4 shapes, so the cuDNN path was not taken; the compile dumped a cuDNN `MOE_GROUPED_MATMUL` graph, `programs/8b07a503.../program/dump/module_0002.ragged-dot.1.cudnn_fusion_fusion.json`, and then expanded):
1. a select/transpose fusion scatters each row of A_cat into its group's slot of a zero-filled [M, G·K] (or [G, M, K]) operand;
2. **one** dense GEMM over the G·K contraction (cuBLASLt at 1928x728, `programs/86cf2a98...`; Triton at 2120x1000 and 752x400; cuBLASLt batched at 528x2000);
3. a slice, or a reduce over G.

It does G times the useful multiply-adds, but in one launch that fills the GPU, with no concatenate and no strength-reduced one-row dots.

**Three explanations.**
1. *The cost is the launch structure: G small launches that underfill the GPU, plus the concatenate and the one-row-group loop (chosen).* G3 removes them and wins 1.30 to 4.56 x on the three shapes whose total row count is small (32 to 461 rows), even while doing G times the work.
2. *The per-group kernels are slow.* Rejected as the main cause: they are fp16 tensor-core kernels; at G = 6 the six GEMMs total 159 µs against PyTorch's per-group cuBLAS loop's 119.8 µs, but the expert is at 59.2 µs.
3. *Autotuning noise.* Rejected for the large ratios (2.29, 4.56): the programs differ in structure (4 kernels → 3, a different kernel set). The small G1 ratios (1.08, 1.13) are not established.

**Counterexample.** 1928x728x249x60x556x52x11x3 (G = 6, 931 rows): the expansion's 6 x work (a [936 x 4368] x [4368 x 1928] GEMM, 15.7 GFLOP against 2.6 useful) makes it 0.855. The rule must not fire there, or it breaks M5.

**Rung and rule.** L3 (a pass), plus a target-gated cost decision.
- The pass rewrites `concatenate(dot(slice_rows(A, o_i, o_i + M_i), B_i) for i in 0..G-1)` into one `ragged-dot(A, stack(B_i), group_sizes)`, where:
  - the slices are consecutive and cover A's rows in order;
  - each B_i is a slice of one stacked [G, K, N] operand along the group dimension, or G operands of the same shape;
  - the dots share precision and dimension numbers;
  - the concatenate is along rows.
- It fires only when the expanded GEMM is predicted faster than the per-group dots on this GPU. The prediction uses XLA's own GEMM cost model (`xla/service/gpu/model/gpu_dot_fusion_cost_model.cc`, `matmul_interpolator.cc`, in v4), to be read in S5.
- Rung 1: G1, the only existing option, gives 1.08 to 1.13 on 2 of 4 shapes.
- Rung 5 (a grouped-GEMM emitter like CUTLASS's) would also win at G = 6, but it is a new emitter. Out of scope for this round's time; the ragged form the pass produces is what such an emitter would consume.

**Predicted reach.**
- fam14 only, on the shapes the cost decision accepts.
- The exported modules of fam01, fam11, fam17 and fam20 have no concatenate at all (0 of 40 files), so the rule cannot fire there.
- The models were not checked for a concatenate of dots. A compile-to-HLO check in S6 does that.

**Risks.**
- **M3.** Reach is ≥ 5 of the 6 fam14 evaluation shapes. A cost decision that refuses large-M shapes reduces it.
- **The pattern match.** Group sizes must be static. The exporter's per-group slices of B must be recognised. Zero-size groups.
- **Numerics.** The expansion multiplies zeros into the f32 accumulator, which is exact. The output is still one f16 rounding of an f32 sum, as before.

## 5. Gap r04-g3: a strength-reduced one-row dot inside a concatenate fusion (fam14, 2 shapes)

- **What happens.** At 2120x1000 and 528x2000, `DotStrengthReduction` turns each one-row group into multiply + reduce. Priority fusion then puts that reduce, and at 528x2000 also two split-K reductions, into the concatenate's input fusion. There one thread per output column loops serially over K = 1000 or 2000 (`inspect/fam14/xla.md` §3.3; PTX `setp.gt.u32 %p1, %r4, 527`): 43.5 and 76.2 µs.
- **Where it diverges.** Priority fusion, which accepts a reduction into a concatenate's fusion without a cost for the serial loop.
- **Relation to r04-g2.** r04-g2's rewrite removes it on fam14: the ragged form has no one-row dots.
- **As a standalone fix.** Fusion policy, rung L2/L3. It is not measured: no option or module edit isolates it in v4. Kept as a recorded gap, not proposed this round.

## 6. Noise and the size gate

- **Timing noise.** Identical programs differ by 0.3 to 0.9% on this node at the base clock (`references/MEASUREMENT.md` §11). Every ratio above that is ≥ 1.05 or ≤ 0.95 is outside it.
- **Autotuning.** Each exp side is one fresh compile (`autotune_tuned_here` = 1 to 7, nothing seeded). The structural effects (FMA → mma, G launches → 1) are not autotuning choices. The small ratios (0.94, 1.09, 1.13, 1.31) are single samples. S6's development check repeats the changed training shapes with a second fresh compile before any of them is used for a gate decision.
- **The fam04 gate.** It is decided in S5 from F3–F5 and the repeat. The candidates:
  - none, if 949x25x227's 0.94 does not reproduce;
  - a gate that keeps the FMA kernel for dots that cannot fill one wave of tensor-core tiles. The SM count comes from the device description, not from the training shapes.

  M5 and M3 pull in opposite directions here (§3 Risks).

## 7. Addendum: follow-up job 3628949 (2026-12-01 11:27–11:46Z, c301-002)

Written after §1–6. It corrects §3's explanation 2 (ledger `correction` record of 2026-12-01).

| Experiment | 1775x4322x952 | 3277x181x51 | 43x2549x28 | 949x25x227 | Error (rel. Frobenius) |
|---|---|---|---|---|---|
| F2 TF32 x3 (from §2) | 1.826 | 1.087 | 1.307 | 0.941 | 1.5e-7 to 4.2e-7 |
| F3 BF16 x6 | 1.656 | 0.980 | 1.289 | **0.562** (4 kernels) | 6.0e-8 to 1.2e-7 |
| F4 BF16 x9 | not timed | not timed | not timed | not timed | **2.9e-4, fails the 1e-4 contract** |
| F5 v4 again (autotune log) | **1.271** (another tile) | unchanged | unchanged | unchanged | as v4 |

**A's variant is TF32 x3.** BF16 x6 is the most accurate, but it is slower than TF32 x3 on every shape. At 949x25x227, XLA splits the operands in three extra kernels before the GEMM: 25.8 against v4's 14.5 µs. Both meet the contract with a margin of about 250 x or more.

**Latent bug: BF16 x9 computes at TF32 precision on sm_80.**
- The optimized HLO keeps `algorithm=dot_bf16_bf16_f32_x9`. The Triton kernel, however, converts the operands with `cvt.rna.tf32.f32` and multiplies with `mma.sync … tf32` (64 per unrolled K step, no bf16 mma): `inspect/experiments/programs/40fe4284…/program/dump/module_0000.jit_jax_func.1.ptx`.
- The error, 2.9e-4 on every shape, is single-pass TF32's.
- A program that asks for X9 on an A100 silently gets less precision than it asked for. No suite workload asks for X9, so no gate can see it. It is recorded here and in the ledger, and is not proposed this round.

**§3 explanation 2, corrected: the 1.27 x was an autotuning sample, not cuBLAS.**
- F5 compiled the unchanged fam04 module once more. It picked a different Triton FMA tile: block_k 16, 4 warps, against the pairing compile's block_k 32, 8 warps. That tile runs in 1479.0 µs, the same as cuBLAS (1478.8 µs, F1), against 1879.4.
- The autotuner's own log (`F5_autolog/1775x4322x952.autotune_logs.txt`, 57 profiles of Triton and cuBLASLt) times the two tiles at 1.170/1.226 ms and 1.229/1.277 ms. Repeat measurements of one tile differ as much as the tiles do, so the pick is a coin flip, while under the protocol (ncu, base clock, cold) the two picks differ by 27%.
- So v4's time at 1775x4322x952 is 1479 or 1879 µs depending on the compile. A's gain there is **1.44 to 1.83 x**. Even the better v4 sample is 1.76 x behind the expert, and A brings it to 1.23.

**For the gate.** A changes the dot instruction, so the candidate side tunes it afresh, while the v_r side keeps whatever tile its compile picks. MEASUREMENT.md §9 rule 5 (confirm a difference with a second pair of fresh compiles) applies to the fam04 shapes.

## 8. Addendum: S5 findings on strategy B (2026-12-01, after the user chose B)

**v4's ragged-dot expansion is not NaN-isolated between groups.**
- On sm_80, `RaggedDotRewriter` (`xla/hlo/transforms/expanders/ragged_dot_rewriter.cc`) expands a ragged dot:
  - `RaggedToDense` (lines 147-245) masks the lhs into [G, M, K], with zeros outside each row's group;
  - the dot then contracts over the group dimension and K (`CreateRaggedNonContractingDotDims`, `RaggedToGeneral`).
- So row m adds `0 · B[g', k, n]` for every other group g'. An inf or NaN in any other group's B makes the row NaN.
- The per-group program never mixes groups. Emitting `ragged-dot` from fam14's form would therefore change results for non-finite inputs.
- Found by reading the source; not measured. No suite workload uses `ragged-dot` directly, so the expander is recorded, not changed.
- Strategy B keeps its mechanism (one GEMM launch for all groups, decided by the cost model) but emits a form whose output elements depend only on their own group.
- Three such forms are measured in job 3629905 (H1 outflat, H2 outbatch, H3 padbatch; `inspect/experiments/make_modules.py`). The choice rule was recorded before the results (ledger `preregistration`).

**The cost model reproduces G3's decisions.**
- What was run: a Python mirror of `gpu_dot_fusion_cost_model.cc`'s `EstimateRunTimeForDotOpWithBlockParameters`:
  - with the A100's device numbers (`target_config/specs/a100_sxm_40.txtpb`; live devices get the same F16 tensor-core rate from `cuda_core_info_table.cc:108`);
  - taking the best over the autotuner's 30 default A100 configurations (`autotuner/triton/default_configs/a100.txtpb`).
- What it predicts for the ragged form, per-group / form: 0.97, 1.66, 1.38 and 1.47.
- That is the measured direction on all 4 training shapes: G3 measured 0.855, 2.29, 4.56 and 1.30. The G = 6 margin is 3%.
- The predictions for H1–H3 are in the ledger (`model_prediction`). Design-time only; the pass calls the C++ model.

**Reach of the rule in the suite (static check of the exported modules).**
- No concatenate in the 12 suite models has a dot result as a direct operand:
  - L3_29: 0 of 3;
  - L3_32: 0 of 1;
  - L3_34: 0 of 273, where each concatenate feeds a dot rather than consuming one;
  - the other models have no dot or no concatenate.
- fam01, fam11, fam17 and fam20 have no concatenate; fam04 has one dot.
- Predicted changed: fam14 only. S6 confirms this with the program identity check.

**Design experiment H1–H3 (job 3629905, 2026-12-02 05:00–05:48Z, c301-004)** (added after the results):
- All three NaN-isolated forms pass the oracle on all 5 workloads.
- Speed-up over v4 (G = 6 / 2120x1000 / 528x2000 / 752x400):
  - H1 outflat: 0.840 / 1.75 / 3.35 / 0.939;
  - **H2 outbatch: 0.719 / 2.34 / 3.80 / 1.18**;
  - H3 padbatch: 0.975 / 2.17 / 3.40 / 0.957.
- H2 compiles to 2 kernels: a Triton batched GEMM with the broadcast fused in, and a concatenate fusion.
- H2 was chosen by the pre-registered rule.
- The cost model at the device's 1.41 GHz calls G = 6 a near-tie (1.02) for H2. At half the clock it predicts 0.75, against 0.72 measured. The decision therefore requires a win at both clocks (`proposals/c1/design.md` §4).
