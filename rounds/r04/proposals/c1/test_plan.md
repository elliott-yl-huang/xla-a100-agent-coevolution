# r04-c1 test plan

"The form" is the emitted form of `design.md` §2.

## T1: unit tests

`grouped_dot_rewriter_test` (`xla_cc_test`, hardware independent).
- The pass is constructed with an A100 `DeviceDescription` (compute capability 8.0, 108 SMs, the spec's F16 matrix-unit rate).
- The cost decision can be replaced by a test hook, a callback returning fire / refuse, so the matcher is tested apart from the model. Cases marked *(model)* use the real decision.

**Positive** (the concatenate is replaced by the form, the per-group dots are gone, and the HLO verifier passes on the result):
1. *(model)* fam14's own form, as v4's HLO importer produces it from `exported/fam14/528x2000x1x2x8x36/w.mlir`: duplicated slices, `reshape(slice(B))` rhs, f16 HIGHEST dots. It checks the emitted form exactly (design §2):
   - one broadcast of A to [G, S, K];
   - one batched dot with `operand_precision={highest,highest}`;
   - G slices of the dot's result, in C's order and from batch j_i;
   - G reshapes and one concatenate;
   - no per-group dot left.
2. *(model)* The same structure at 752x400x2x459 (G = 2, one large group).
3. BF16, B laid out [G, N, K] (the rhs contracting dimension is B's last).
4. Groups used in permuted order of B (j = 2, 0, 1).
5. A stored [K, rows]: contracting dimension 0, slices along dimension 1.
6. The slices and B have other users. Those users are untouched.
7. Idempotence: a second run returns false and changes nothing.
7a. *(model)* 2120x1000x1x5x1x25 in the form it reaches the pass, with both one-row groups simplified (taken from the compile dump of job 3631553): rewritten. Revision 1.
7b. kThreeGroups with its one-row group in the simplified form: rewritten, and the same results under `HloEvaluator`.

**Negative** (the module is unchanged, compared as text, and the pass returns false):
8. *(model)* G = 6 at 1928x728x249x60x556x52x11x3: the cost decision refuses.
9. Lhs slices with a gap; overlapping slices; slices that do not start at row 0 or do not end at A's last row.
10. A dot with a second user.
11. Different `precision_config` between two dots, and a different algorithm.
12. F32 dots.
13. One of B's groups used twice, or one not used.
14. Dots with a batch dimension.
15. The concatenate along dimension 1, and B with its group dimension in the middle ([K, G, N]; design §1.5).
16. A slice of A with stride 2.
17. Compute capability 7.0, 9.0 and a ROCm target.
18. A control dependency on a dot; sharding on the concatenate.
18a. A one-row-form dot whose lhs is not a reshaped slice of A (a parameter): no rewrite.
19. The cost model cannot estimate a dot (forced error from the hook): no rewrite and no stray instruction.

**Decision (two clocks, design §4), real model, A100 device description:**
- 19a. 1928x728x249x60x556x52x11x3: predicted to win at the reported clock and lose at 0.5x, so the decision refuses. This pins the design revision.
- 19b. 752x400x2x459 and 2120x1000x1x5x1x25: both clocks predict a win, so the decision fires.

**Semantics (G2), with `HloEvaluator`:**
- 20. For cases 1, 3, 4 and 5, evaluate the module before and after the pass on the same random inputs. Finite inputs must give equal results, within one f16 ulp per element for accumulation order.
- 21. Repeat with an inf in one group's B and a NaN in one row of A.
  - The positions of NaN and inf in the outputs must be identical before and after.
  - The rows of the other groups must stay finite. The ragged-dot expansion fails exactly this test (design §3).
  - As a control, the same check run on `ragged-dot` + `RaggedDotRewriter` must show the cross-group NaN. This confirms that the test can detect it.

**Existing tests that must still pass:**
- `gpu_compiler_test`;
- `ragged_dot_rewriter_test`;
- `gpu_dot_fusion_cost_model_test`;
- `triton_configs_test`.

All are built and run with `tools/build_and_test.py --phase dev`.

## T2: development check (S6), on the A100

- **Correctness.** `run_workload.py --steps check` with sides `vr=v4 cand=r04-c1` on all 5 fam14 training workloads, normal and scaled, against the float64 oracle.
  - **Failure:** a workload that passes with v4 fails with the candidate, or a compile fails.
  - Compile wall time is recorded against v4's.
- **Program identity** (`tacc/program_diff.py`) against v4 on every other suite program:
  - 11 fam01, 11 fam11, 11 fam17, 11 fam20;
  - the 5 fam04 training workloads;
  - the 12 models.
  - **Failure:** any program differs (prediction: all identical, `diagnosis.md` §8).
- **The decision on the training shapes.** The pass logs its two estimates at `VLOG(1)` for every matched concatenate. On the 4 fam14 shapes, the dumped optimized HLO shows the form where the model fires and v4's program where it refuses.
  - **Failure:** a fire or refuse that disagrees with job 3629905's measured direction for the form.
- **Development timing** (training shapes only), v4 against the candidate, ABBA cold. On the shapes that fire, a second pair of fresh compiles (`references/MEASUREMENT.md` §9 rule 5).
  - **Expected:** the measured H2 numbers of job 3629905 (2.34, 3.80, 1.18) within autotune spread, and G = 6 identical to v4.
  - **Failure:** a fired shape below 0.95 in both pairs. That is a design defect, which sends the design back to S5.

## T3: what the candidate emits

On 2120x1000x1x5x1x25 and 752x400x2x459:
- the optimized HLO has one Triton batched GEMM fusion with the broadcast fused in, one concatenate fusion, and no per-group GEMM or strength-reduced one-row reduce. This is what experiment H2 compiled to;
- the profiled kernels (ncu) match that list, and every extra kernel is named and explained;
- grid and block sizes are read from the ncu record.

## T4: repeatability (hardware safety, G6)

- The candidate emits only XLA-generated kernels (Triton or cuBLAS GEMM, loop and concatenate fusions). No hand-written kernel, no new launch configuration logic.
- **Repeat runs.** The oracle check 3 times each on 528x2000x1x2x8x36 and 752x400x2x459 (`tacc/repeat_runs.slurm`).
  - **Failure:** outputs differ between runs. A split-K GEMM with atomics could do that; it would be named and reported before the gate.
- **Sanitizers.** `compute-sanitizer --tool racecheck` and `--tool memcheck` on 752x400x2x459 with the candidate, if the cluster's CUDA toolkit has them. If not, recorded as not done.

## T5: the merge gate

M1 to M7 on the frozen candidate, without `--fresh-autotune` (design §9). Raw records go under `rounds/r04/candidates/c1/`.
