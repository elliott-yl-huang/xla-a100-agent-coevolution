# r04-c1: one GEMM launch for a grouped GEMM written as per-group dots and a concatenate

Strategy B of `rounds/r04/strategies.md`, chosen by the user on 2026-12-01 ("I choose B only"). Gap r04-g2 (`rounds/r04/gaps.json`, `diagnosis.md` §4). Base: v4 = `f3d13caa018f`. Every source location below was read at v4 with `git show v4:<file>`.

**Change from the strategy as presented.** Strategy B said the pass would emit XLA's `ragged-dot` and let v4 lower it. S5 found that v4's lowering of a ragged dot on sm_80 is not NaN-isolated between groups (§3). The pass therefore emits a dense form in which every output element depends only on its own group's operands. The mechanism (one launch for all groups instead of G launches and a copy, decided by XLA's GEMM cost model) is unchanged. The form was chosen by design experiment H1–H3 (job 3629905) under a rule recorded before its results (ledger `preregistration`). See §2.

**Revision 1 (S6, 2026-12-02; ledger `design_revision`, the candidate's one design revision).** The first build matched 2 of the 4 fam14 training shapes: G = 6, refused as designed, and 752x400, rewritten. It never matched the two shapes with one-row groups, 2120x1000x1x5x1x25 and 528x2000x1x2x8x36.
- **Cause** (per-pass compile dump, job 3631553): the algebraic simplifier of the pre-SPMD pipeline runs before the optimization pipeline. It removes a one-row dot's unit row dimension, giving `reshape[1, N](dot[N](reshape[K](slice(A)), rhs))`.
- **What was wrong:** the original §1.3 required rank-2 dots, and §5 claimed that no pass before the position touches the dots.
- **Revision:**
  - §1 also matches the one-row form;
  - §4 estimates every group as its rank-2 dot [M_i, K] · [K, N], because the cost model rejects a rank-1 lhs;
  - §5 states the actual input.
- **Unchanged:** the mechanism, the emitted form, the cost rule and the placement.

## 1. Rule

A new HLO pass, `GroupedDotRewriter` (name `grouped-dot-rewriter`), looks in every non-fusion computation for

```
C = concatenate(D_0, ..., D_{G-1}), dimension 0
D_i = dot(slice(A, rows [o_i, o_i + M_i)), reshape(slice(B, [j_i : j_i + 1] along dimension d)))
```

and replaces C by the form of §2 when **all** of these hold.

1. **Target.** CUDA compute capability major 8, from `DeviceDescription::gpu_compute_capability()`. Other CUDA generations, ROCm and oneAPI never run the rewrite (§7).
2. **Groups.** G ≥ 2. Every operand of C is a dot, appears once in C, and has C as its only user.
3. **Dots.** Each dot has no batch dimensions, exactly one contracting dimension per operand, and no sparsity.
   - Its operands are rank 2. The one exception is a one-row group in the form the algebraic simplifier gives it: `reshape[1, N](dot[N](reshape[K](slice(A, one row)), rhs))`. There the reshape of the lhs keeps only K, and the reshape of the result only adds the unit row dimension back (revision 1). All G dots have the same dimension numbers, the same `precision_config` (operand precisions and algorithm), and the same lhs, rhs and result element types. The types are F16 or BF16; the result type equals the operand type. These are the types where tensor cores give the same rate on sm_8x and the training evidence exists.
4. **Lhs.** Each lhs is a stride-1 slice of one rank-2 array A. It is full along A's contracting dimension and cuts A's non-contracting dimension. The cuts are consecutive in C's order: o_0 = 0, o_{i+1} = o_i + M_i, and o_{G-1} + M_{G-1} = A's size there. Every M_i ≥ 1, so a zero-row group never matches.
5. **Rhs.** Each rhs is a reshape that removes dimension 0 from a stride-1 slice of one rank-3 array B, so B is [G, K, N] or [G, N, K] with the groups outermost.
   - The slice has size 1 along dimension 0 and is full along B's other two dimensions.
   - B is the same for all G.
   - The start indices j_0 … j_{G-1} are a permutation of 0 … B.dim(0) − 1, so each of B's groups is used exactly once.
   - The group dimension must be outermost because the emitted dot uses it as a batch dimension. With the groups outermost, B is read in place. A group dimension in the middle would need a transpose of B that §4 does not cost.
6. **Output.** C concatenates along the result dimension that comes from A's non-contracting dimension, so C's shape is [A's rows, N].
7. **No sharding and no control dependencies** on C or the dots.
8. **The cost decision says the new form is faster** (§4). Otherwise nothing changes.

Shapes are static by construction; a dynamic dimension never matches. The slices, reshapes and B may have other users; they stay.

## 2. Emitted form

The concatenate C is replaced by (H2, "outbatch"):

```
Ab  = broadcast(A), dimensions={1,2}                  [G, S, K]  (A as stored; for A stored [K, S], [G, K, S])
F   = dot(Ab, B), lhs_batch={0}, rhs_batch={0},
      lhs_contracting={A's contracting dim + 1}, rhs_contracting={B's K dim},
      precision_config of the matched dots           [G, S, N]
C'  = concatenate( reshape(slice(F, [j_i : j_i + 1, o_i : o_i + M_i, 0 : N])) for i in C's order ), dimension 0
                                                       [S, N]
```

- **Every row against every group.** F is every row of A multiplied by every group of B, in one batched GEMM.
- **Each group reads only its own block.** Group i's rows are read from batch j_i, its own group of B. The other G − 1 blocks of each row are computed and never read.
- **NaN isolation.** Output element (m, n) of group i is `F[j_i, m, n] = Σ_k A[m, k] · B[j_i, k, n]`: the frontend's dot, over the same K products. An inf or NaN in another group's B can only reach blocks that are dropped. This is the property §3's ragged form lacks.
- **Only existing ops:** broadcast, dot, slice, reshape and concatenate.

**What v4 compiles it to** (experiment H2, `inspect/experiments/programs/30b46cfb…/program/optimized_hlo.txt` at 752x400x2x459): two kernels.
- One Triton batched GEMM fusion, with the broadcast fused into its operand. A is not copied G times in memory.
- One concatenate fusion that gathers each group's rows.

At 528x2000x1x2x8x36 the autotuner picked split-K for the GEMM.

**Measured, design experiment job 3629905** (v4 on both sides, the form written as a module, base clock, cold, ABBA; speed-up over v4; `inspect/experiments/H*`):

| Form | 1928x728, G = 6 | 2120x1000 | 528x2000 | 752x400 | Kernels |
|---|---|---|---|---|---|
| ragged-dot (G3, not NaN-isolated) | 0.855 | 2.29 | 4.56 | 1.30 | 2 to 3 |
| H1 outflat: [S, K] · [K, G·N] | 0.840 | 1.75 | 3.35 | 0.939 | 3 to 4 (v4 materializes the transpose of B) |
| **H2 outbatch** (chosen) | **0.719** | **2.34** | **3.80** | **1.18** | **2** |
| H3 padbatch: groups padded to the largest | 0.975 | 2.17 | 3.40 | 0.957 | 3 |

- **Oracle.** All 15 compiles pass (4 shapes normal, 752x400 also scaled).
- **528x2000.** Ratios from the reduced protocol, because v4's check run exceeds 60 s (`references/MEASUREMENT.md` §7).
- **Choice.** H2, by the rule recorded before the results (ledger `selection`): highest geometric mean with refused shapes at 1.0, and H3 (within 3%) emits more ops.
- **G = 6.** H2 must not fire there. §4's decision refuses it, and §4 explains why the model first got it wrong.

**Expected result on the training shapes with the decision of §4:**
- G = 6 unchanged (1.0);
- 2.34, 3.80 and 1.18 on the other three;
- geomean 1.80.

## 3. Why not `ragged-dot` (the strategy as presented)

- v4 expands a ragged dot on sm_80 (`xla/hlo/transforms/expanders/ragged_dot_rewriter.cc`): `RaggedToDense` (lines 147-245) builds the lhs as [G, M, K], with each row kept in its group's slot and zeros elsewhere. The dot then contracts over the group dimension and K (`CreateRaggedNonContractingDotDims`, `RaggedToGeneral`).
- Row m of group g therefore sums `0 · B[g', k, n]` for every other group g'. With an inf or NaN anywhere in another group's B, that term is NaN, and so is the row.
- The frontend's program never mixes groups: row m depends on A[m, :] and its own group's B only. Emitting `ragged-dot` would change the program's results for non-finite inputs. CLAUDE.md lists "requirement cannot be met without changing program semantics" as a stop condition, and here a form exists that does not change them (§2), so the stop does not apply.
- The cuDNN grouped path that would avoid the expansion is not taken on sm_80 (experiment G2: optimized HLO identical to G3 on all 4 shapes).
- The expander's behaviour is a property of v4 that affects programs which use `ragged-dot` directly. No suite workload does. It is recorded as a finding (ledger `finding`, `diagnosis.md` §8) and not changed in this candidate.

## 4. Cost decision

The pass compares two estimates, both from XLA's GEMM cost model for the target device. Neither depends on the training shapes.

- **Per-group:** the sum of the cost model's estimates for D_0 … D_{G−1}. Each group is estimated as its rank-2 dot [M_i, K] · [K, N], with A's and B's orientation, also when it arrived in the one-row form (revision 1). The cost model rejects a dot with a rank-1 lhs: `IsSupported` needs one non-contracting dimension per operand.
- **New form:** the estimate for the batched dot F, with batch G, M = S, N and K.

The copies are left out on both sides:
- The per-group program's concatenate and the new form's gather move the same S·N elements, so they cancel.
- The broadcast is fused into the GEMM (§2), so it adds no kernel.
- The model counts F's lhs as G·S·K bytes read from HBM. The fused broadcast reads only A's S·K bytes, so the estimate for the new form is conservative.

The pieces of the estimate:
- **GEMM estimate.** `gpu_dot_fusion_cost_model::EstimateRunTimeForDotOpWithBlockParameters` (`xla/service/gpu/model/gpu_dot_fusion_cost_model.h`). Take the minimum over the device's default Triton GEMM configurations without split-K, from `GetDefaultTritonConfigs(compute_capability)` (`xla/backends/gpu/autotuner/triton/triton_configs.h`; for 8.0 the list is `default_configs/a100.txtpb`). The model covers tile and wave quantization over the device's SM count, an HBM roofline, shared-memory occupancy and a per-K-iteration latency term. The minimum over the default configurations stands in for the autotuner's choice. The autotuner ranks these configurations with this same model (`cost_model_config_optimization.cc`).
- **Scratch module.** Every GEMM, the G per-group dots and the new one, is estimated on a copy: a dot with the same shapes, types, dimension numbers and precision config, built in a separate scratch `HloModule` with parameters as operands.
  - A refused rewrite leaves the module untouched.
  - The estimate does not depend on the rest of the program. The model's `IsSupported` walks every transitive user of a dot and refuses if any is a transpose (`gpu_dot_fusion_cost_model.cc:709-729`). On the original dots, a transpose anywhere downstream of the concatenate would block the estimate.
- **Fire rule: the new form must win at both ends of the clock range.** The pass makes two comparisons:
  - one with the device description as given;
  - one with a copy whose SM clock (`clock_rate_ghz`), and the F16/BF16 matrix-unit rate that follows it, are scaled by `kMinSustainedClockFraction` = 0.5. Memory bandwidth is unchanged.

  The rewrite fires only if the new form's estimate is lower in both.
- **Cost-model failure.** If the model cannot estimate any dot (an unsupported form, or a status error), the pass does not rewrite.

**Why two clocks** (design revision, ledger `design_revision`).
- The model's compute time uses `DeviceDescription::clock_rate_ghz`. On a live A100 that is the maximum, 1.41 GHz.
- The timing protocol locks the base clock, 765 MHz, and sustained tensor-core work runs below the maximum in practice too.
- H2 trades G launches for G times the tensor-core work. Its advantage therefore shrinks as the SM clock drops, while the memory system's speed does not change.
- At 1.41 GHz the model calls G = 6 a near-tie, 1.02, and would fire; the measured result is 0.72. At 0.705 GHz it predicts 0.75.
- A rule that replaces launches with extra arithmetic should not depend on where in its clock range the GPU happens to run.
- **Why 0.5.** It is below the base/boost ratio of NVIDIA's datacenter GPUs: A100 PCIe 0.54, A100 SXM 0.78, H100 SXM 0.80. Since a form with more arithmetic only gets relatively worse as the clock drops, the lower end is the binding check.
- **How it was chosen.** The factor was introduced after seeing H2's G = 6 result. Any factor from 0.1 to 0.95 gives the same 4 training decisions (sweep without the copy terms, as in this section); 1.0 does not.

**Design-time check of the decision** (Python mirror of the same functions with the A100's device numbers, scratchpad `model/mirror.py`; ledger `model_prediction`, `design_revision`):

| H2, predicted per-group / H2 | G = 6 | 2120x1000 | 528x2000 | 752x400 |
|---|---|---|---|---|
| at 1.41 GHz | 1.02 | 2.55 | 3.29 | 1.79 |
| at 0.705 GHz (0.5 x) | 0.75 | 2.55 | 2.75 | 1.75 |
| decision | refuse | fire | fire | fire |
| measured (base clock) | 0.72 | 2.34 | 3.80 | 1.18 |

The decision is right on all 4. Two caveats:
- **Accuracy.** The predicted ratio is not accurate. At 528x2000 it is pessimistic (2.75 against 3.80), and at 752x400 it is optimistic (1.75 against 1.18).
- **Small-group dots.** The model estimates a one-row group as a GEMM. v4 strength-reduces such a dot instead (`diagnosis.md` §5).

## 5. Placement

In `RunOptimizationPasses` (`xla/service/gpu/gpu_compiler.cc`), immediately before the `simplification` fixed-point pipeline.

**What reaches this position** (revision 1, from the per-pass dump of job 3631553):
- The pre-SPMD pipeline's algebraic simplifier has already run. It rewrites a one-row group's dot into a rank-1 dot between two reshapes; §1.3 matches that form.
- Multi-row groups reach the pass as the frontend wrote them: v4's per-pass dump shows no other change to them before this position. That is after `CallInliner` and the expanders, so the dots are in one computation. It is before `DotStrengthReduction`, the first pass of that pipeline (gpu_compiler.cc:1021), which would otherwise turn a one-row group's dot into multiply + reduce. It is also before `DotMerger`, `DotDecomposer`, GEMM fusion, layout assignment and autotuning, so the emitted ops go through the same pipeline as any program.

The experiment modules H1–H3 enter v4's pipeline from the start. After the pass, the module is the H2 form, which then goes through the same passes as H2's module, so the experiment compiles what the pass produces.

*(Original text, superseded by revision 1: "The passes before this position do not touch dot, slice, reshape, pad, broadcast or concatenate". The pre-SPMD algebraic simplifier does reshape one-row dots.)*

## 6. Semantics and numerics

- **Values.** Output element (m, n) of group g is computed from A[m, :] and B's group j_g only, over the same K products as the frontend's dot, with f32 accumulation and one rounding to the result type. This is the same function. The sum order over K can differ, because a different GEMM tile or split-K can be chosen. That is the same freedom the autotuner already has for the per-group dots, so the result is not bit-identical to v4 but is in the same accuracy class.
- **Non-finite inputs.** An inf or NaN in A's row m or in group g's B reaches the same outputs as before and no others (§2 states which computed elements are dropped).
- **Determinism.** One compile gives one program. Run-to-run determinism is that of the GEMM backend the autotuner picks, as for any dot.
- **Precision config.** Carried over unchanged from the matched dots.

## 7. Failure behaviour and other targets

- Any condition of §1 that does not hold, or a cost-model failure: no change, and the pass returns false for that concatenate.
- Internal invariant violations are `TF_RET_CHECK`s, as in other XLA passes.
- Compute capability other than 8.x: the pass does nothing. The evidence is A100-only. On Hopper and newer, cuDNN's grouped GEMM can take `ragged-dot` (`RaggedDotRewriter::RunImpl`, `ragged_dot_rewriter.cc:526-583`), so a different lowering may be better there.
- ROCm: hipBLASLt grouped GEMM exists for `ragged-dot` on some targets (`CanBeHandledByGpublasltGroupGemm`). No evidence, not enabled.
- No new opcode, fusion kind, custom-call target, `backend_config` field, `DebugOptions` field or proto field. The GPU AOT rules for serialized artifacts are not engaged.

## 8. Existing constructs considered (G1)

| Construct | Why not sufficient | Evidence |
|---|---|---|
| `ragged-dot` + v4's `RaggedDotRewriter` | Cross-group NaN propagation (§3) | source reading; G3 measured its speed |
| cuDNN ragged-dot fusion (`xla_gpu_experimental_use_ragged_dot_fusion`) | Not taken on sm_80 | G2: optimized HLO identical to G3 |
| Horizontal fusion option | Small-grid kernels only, up to 108 blocks in total; 1.08 to 1.13 on 2 of 4 shapes, nothing on 2 | G1, `tuning_opportunities.md` T1 |
| `DotMerger` | Merges dots that share an operand; the per-group dots share none | `xla/hlo/transforms/simplifiers/dot_merger.cc` |
| H1: one [S, K] · [K, G·N] dot over all groups | NaN-isolated too, but v4 materializes a transpose of B; 0.939 at 752x400 | job 3629905 |
| H3: groups zero-padded to the largest group, batched dot | NaN-isolated, less arithmetic, but one more kernel to stack the padded groups; 0.957 at 752x400 | job 3629905 |
| A grouped-GEMM emitter (strategy D) | Rung 5, a new emitter; out of scope for this round | `strategies.md` |
| The frontend writing a batched GEMM | The frontend is fixed by the protocol | `references/XLA_INTEGRATION.md` §2 |

No existing option or pass predicate turns G dots over row slices into one launch.

## 9. Changes autotuning

`changes_autotuning`: false.
- A matched program loses G autotuned GEMM fusions and gains one. That GEMM is autotuned like any dot, over the same backends and search space.
- Nothing about what the autotuner considers or how it ranks changes.
- Unmatched programs keep identical HLO, and so identical autotune keys (S6 program identity check).
- The gate runs without `--fresh-autotune`. The new GEMM is not in v4's cache, so its timing is a fresh-compile sample anyway (`references/MEASUREMENT.md` §9).

## 10. Risks and what is not established

- **M3 reach.**
  - At least 5 of the 6 fam14 evaluation shapes must change.
  - The decision refuses shapes where G times the arithmetic costs more than the launches it saves, at either end of the clock range. The G = 6 training shape is one.
  - If 2 of the 6 evaluation shapes are like it, M3 fails. This is a property of the mechanism, not something to tune: a refused shape is one where the single launch is predicted to be slower.
- **M5 near the decision boundary.**
  - A shape where the decision fires but the measured ratio is below 0.95 breaks M5.
  - On the 4 training shapes the predicted ratio misses the measured one by −28% to +48%: 2.75 against 3.80, 1.75 against 1.18, at the binding 0.5 x clock. All decisions are on the right side, but a shape whose prediction is between 1.0 and about 1.5 could measure below 1.
  - The model's constants come mostly from H100 measurements (its comments on L2 bandwidth and the loop latency tax), and its A100 accuracy is not measured beyond these 4 shapes.
- **The clock factor.**
  - 0.5 is a hardware-derived constant (§4), but it was introduced after seeing one training result.
  - The gate's evaluation shapes are its first test on unseen data.
- **Memory.**
  - F holds G·S·N elements, G times the output.
  - The decision has no memory term; it bounds F only through the arithmetic, which grows with it.
  - At the training sizes F is at most 6·931·1928·2 B = 21 MB, at G = 6, which is refused.
  - Buffer assignment accounts for F like any temporary.
- **Compile time.**
  - Per matched concatenate, the decision evaluates up to ~30 configurations, for G + 1 dots, at 2 clocks. That is milliseconds of arithmetic at most.
  - Compile wall time against v4 is recorded in S6.
- **Not established.**
  - Behaviour on sm_86 and sm_89: gated in but untested; same rule, with device numbers from their own descriptions.
  - Groups larger than the training range (G up to 6).
  - B with the group dimension not outermost: not matched (§1).

## 11. Files

- `xla/backends/gpu/transforms/grouped_dot_rewriter.{h,cc}` (new pass), `grouped_dot_rewriter_test.cc`, BUILD targets.
- `xla/service/gpu/gpu_compiler.cc`: one `AddPass` before the simplification pipeline, plus its BUILD dependency.
