# Round r04 strategies: fam04 (f32 GEMM at f32 accuracy) and fam14 (grouped fp16 GEMM), v_r = v4

**For:** the owner of the XLA part, to choose which strategy becomes candidate c1 of round r04 (and possibly c2).

The evidence is in `diagnosis.md`. All numbers are speed-ups over v4 on the round's timed training shapes:
- GPU kernel time at the base clock, cold, ABBA;
- one fresh compile per experiment side;
- edited modules or options run by job 3626753 (`inspect/experiments/`).

Follow-up job 3628949 (done 11:46Z) measured the bf16 x6 and x9 variants of A and logged v4's autotuner (`diagnosis.md` §7).

## The two gaps in one paragraph each

**fam04 (gap r04-g1).**
- XLA runs every f32 matmul that asks for `HIGHEST` precision on the FP32 FMA units. At 1775x4322x952 that is 1879.7 µs, 7.8 TFLOP/s; the SIMT peak at the base clock is 10.6.
- The sm_80 expert (CUTLASS 3xTF32) splits each f32 value into two TF32 parts and does three tensor-core products. That gives 17.4 TFLOP/s and f32-level error (839.3 µs, 2.24 x faster).
- XLA v4 already has that algorithm, and two bf16 variants. Nothing selects them for HIGHEST.

**fam14 (gap r04-g2).**
- The program is a grouped GEMM written as one slice + matmul per group and a concatenate.
- XLA launches one GEMM per group, one after another, each filling part of the 108 SMs, then copies the results into place.
- A group of one row becomes a serial per-thread loop inside the copy (gap r04-g3, 43 to 76 µs).
- CUTLASS's grouped kernel does all groups in one launch: 1.43 to 2.85 x faster.

## Strategies

| | Strategy | Change (rung) | Emulated by | Speed-up over v4, training shapes | Geomean | ÷ expert after |
|---|---|---|---|---|---|---|
| **A** | **HIGHEST f32 matmuls use a multi-pass tensor-core algorithm on sm_80** | a target-gated policy: an f32 dot with HIGHEST and no algorithm gets `ALG_DOT_TF32_TF32_F32_X3` (rung 2) | F2 (measured, TF32 x3) | **1.83** (1775x4322x952; **1.44** against v4's other autotune sample), 1.09 (3277x181x51), 1.31 (43x2549x28), **0.94** (949x25x227) | 1.25 (1.18 with 1.44) | 1.23, 1.03, 0.60, 0.46 |
| A' | same with bf16 x6 (TPU's HIGHEST algorithm) | same | F3 | 1.66, 0.98, 1.29, **0.56** | 1.04 | slower than A everywhere |
| **B** | **Per-group matmuls + concatenate become one ragged dot, when the cost model says it is faster** | a pass that recognises the grouped-GEMM pattern and emits XLA's existing `ragged-dot`, gated by XLA's GEMM cost model (rung 3) | G3 (measured, ungated) | 0.86 (G = 6), **2.29** (2120x1000), **4.56** (528x2000, reduced protocol), 1.30 (752x400) | 1.85 ungated; **1.92** if the gate keeps G = 6 unchanged | 3.34 (G = 6 if it fired), 1.24, **0.51**, 1.10 |
| C | Stop fusing a one-row matmul's reduction into the concatenate | a fusion-policy change (rung 2/3) | not emulable in v4 | not measured; at most the 43 and 76 µs loops on 2 shapes | — | — |
| D | A grouped-GEMM emitter in XLA (CUTLASS's mechanism) | a new Triton emitter for ragged dots (rung 5) | not emulable without building it | ceiling: CUTLASS's times (1.43 to 2.85) | ≤ 2.28 | 1.00 |
| T1 | Horizontal fusion option | existing option (tuning) | G1 | 1.08, unchanged, 1.13, unchanged | — | — |
| T2 | cuBLAS instead of Triton | existing option (tuning) | F1 | 1.27 (= another Triton autotune sample, F5), 1.00, 1.00, **0.70** | — | negative |

"÷ expert after" = the strategy's time divided by the best expert's; 1.00 is expert speed and below 1 is faster than the expert. The expert's times come from the pairing jobs and the strategies' from the experiment job (different runs, both at the base clock), so this column is indicative.

## My notes on each, from the hardware side

- **A: why it speeds up.**
  - An A100 does 156 TFLOP/s of TF32 tensor-core math at boost clock against 19.5 of FP32 FMA, 8 x. Three TF32 products per f32 product still leave 2.7 x of headroom; bf16 x6 runs on the 312 TFLOP/s bf16 path, so it has about the same headroom.
  - F2's kernel has 96 `mma.sync … tf32` and no FMA per K step. It reaches 14.2 TFLOP/s, above anything SIMT can do; CUTLASS reaches 17.4. The rest of the gap is in Triton's tile choice (64x64x32, one stage, no `cp.async` pipelining), which the autotuner picks.
  - **v4's own time at the large shape depends on autotuning.** Another fresh compile of the unchanged program (F5) picked a different Triton FMA tile that runs in 1479 µs instead of 1879 µs. The autotuner's repeat timings of one tile differ as much as the tiles do. So A's gain there is 1.44 to 1.83 x; the earlier "cuBLAS is 1.27 x faster" was this same effect.
  - **Not luck:** the instruction mix changes from FMA to tensor-core, the two ABBA halves agree to 0.05%, and the gain is near what the mechanism predicts (expert 2.24 x, F2 1.83 x).
- **A: what else changes.**
  - Error against the float64 oracle: 1.5e-7 to 4.2e-7 relative (bound 1e-4). v4's FMA kernels: 0.9e-7 to 5.5e-7. The result bits change, the accuracy class does not.
  - Reach beyond fam04: no other kernel family has f32 matmuls (all fp16). 8 of the 12 models do (MLP, 2 transformers, the RNN, 3 CNN heads, one other). They would change, which is reach for the gate and also risk.
- **A: the risks.**
  - **What HIGHEST means.** JAX documents HIGHEST as "On TPU: 6 bfloat16 passes; on GPU: float32". XLA already implements it as an emulation on TPU, but on GPU today it is plain f32 FMA. A changes that on sm_80. The bf16 x6 variant is the same algorithm TPU uses, which is why I want F3's numbers before choosing between x3 and x6. **This is your call** (question 2 below).
  - **Small matmuls.** 949x25x227 got 6% slower in F2 (one compile; it may be noise). Above 5% the gate rejects (M5), and the RNN model has 512 matmuls of 8 rows. Two ways to handle it:
    - confirm with a second compile;
    - or keep FMA for matmuls too small to fill one wave of tensor-core tiles. That threshold comes from the GPU's SM count, not from our shapes.

    I decide this in S5 from the evidence. The catch: a gate that excludes small shapes might leave fewer than 5 of the 6 fam04 evaluation shapes changed, which the gate's reach rule (M3) needs.
  - **bf16 x6 / x9 are out.** x6 is slower than TF32 x3 on every shape, and 0.56 x at 949x25x227 (three extra kernels). x9 fails the accuracy contract: on the A100, XLA v4 silently computes it with single-pass TF32 (2.9e-4 error; a latent XLA bug, recorded in `diagnosis.md` §7).
- **B: why it speeds up.**
  - v4 on sm_80 lowers a ragged dot into one dense GEMM. It lays each group's rows into its own slot of a G·K-wide operand, zeros elsewhere: G x the multiply-adds, but one launch that fills the GPU, no concatenate copy, and no serial one-row loop.
  - When the per-group GEMMs are small (total rows 32 to 461), launches and underfill cost more than the wasted math: 1.30 to 4.56 x. At 528x2000 it beats CUTLASS (30.0 against 58.3 µs).
  - At G = 6 with 931 rows, the wasted math dominates (6 x, a 15.7 GFLOP GEMM for 2.6 GFLOP of work), so B must not fire there. XLA has a GEMM cost model (`gpu_dot_fusion_cost_model.cc`); B uses it to compare the two forms.
  - **Not luck:** the kernel count drops (4 → 3, 3 → 2), the structure is visible in the HLO, and the gain grows as the total row count falls, as the mechanism predicts.
- **B: the risks.**
  - **Reach (M3).** It needs ≥ 5 of 6 fam14 evaluation shapes changed. If the cost model refuses large shapes, reach can fall short.
  - **A pattern-matching pass.** In r03, XLA's maintainers called rewriters that recover structure from op soup brittle (r03 strategies, risk of A). B matches a simpler, fixed structure: slices of one tensor, one matmul per slice, one concatenate. It emits an op XLA already has.
  - **The cuDNN grouped path is not used on sm_80** (G2 = G3, identical programs), so B depends on XLA's own expansion.
- **C** helps only shapes with a one-row group and is subsumed by B on fam14.
- **D** is the faithful route and would also win at G = 6. It is a new emitter, too big for the time left before the presentation.

## Effort and time

- **A** is the smaller patch: one policy where dot algorithms are resolved, plus tests.
- **B** is a pass with a pattern match and a cost decision, plus tests.

Each candidate then needs a build, a development check on the A100, the gate (2 to 3 A100 jobs) and, if you approve, the S9 rerun of the cumulative suite. The A100 dev queue is the bottleneck at our fair share: the last experiment job waited 13.8 h (submitted 2026-11-30 20:00Z, started 12-01 09:49Z). At that rate one candidate to a registered v5 takes about 2 to 3 days, so even A may not be registered before 12/3. A second candidate in this round would land after it.

## Recommendation

**A as c1, then B as c2 if time allows.**
- A closes most of the round's largest gap (2.24 → 1.23), reaches the most workloads, and is the smaller change.
- B has the larger gains on its family, but its reach depends on a cost decision I can only validate on 4 training shapes.

If you do not want HIGHEST to change meaning on GPU, take B as c1 instead.

## What I need from you

1. **Which strategy:** A, B, or A then B.
2. **For A: may a compiler rule implement f32 HIGHEST matmuls on sm_80 with TF32 x3?** Results stay at f32-level error (1.5e-7 to 4.2e-7; contract 1e-4), but the bits differ from plain f32 FMA. Each operand keeps about 22 of f32's 24 significand bits. F3 ruled out bf16 x6, TPU's HIGHEST algorithm: it is slower on every shape.

## Decision (2026-12-01)

The owner chose **B only**. B becomes candidate c1 of r04. A is not taken this round, neither as c1 nor as c2, so the question about HIGHEST's meaning is moot. Ledger: `user_decision`.
