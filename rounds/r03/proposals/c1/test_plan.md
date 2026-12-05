# r03-c1 test plan

## T1: unit tests

`cudnn_flash_attention_rewriter_test` (`xla_cc_test`, hardware independent). It gets the support check as a lambda: Allow, or Forbid with a message.

**Positive:**
1. fam11's own form at the pass's position, taken verbatim from the deviceless dump at v3 (`proposals/c1/deviceless/`): one `__cudnn$fmhaSoftmax`. It checks the backend config (`fmha_scale` = the folded constant, NO_MASK, `is_flash_attention`, dropout 0, the bmm1/bmm2 dimension numbers), that the operands are q, k, v (through the bitcasts that add unit dims), and that no dot, reduce or exp remains.
2. Rank-4 form (two batch dims), F16 dot result converted to F32, scale on q by multiply: the operands are the parameters themselves, and `fmha_scale` = c.
3. BF16, first dot with an F32 result, scale on x by divide: `fmha_scale` = 1/c.
4. No scale at all: `fmha_scale` = 1.
5. Scale with a second user: not folded, `fmha_scale` = 1, and the multiply stays.

**Negative:** the module is unchanged and the pass returns false.

6. The softmax output has a second user (fam20's backward form).
7. A mask added before the softmax.
8. F32 q, k, v (the models' form).
9. Head dim 256, and head dim 100 (not a multiple of 8).
10. Reduction over a non-last dim.
11. The divisor is not the sum of the same exp.
12. Compute capability 7.0 and 9.0.
13. `xla_allow_excess_precision=false`, and `xla_gpu_exclude_nondeterministic_ops=true`.
14. The support check forbids: no custom call is left behind, and no stray bitcast.

**After every positive case:** the HLO verifier passes on the rewritten module.

**Existing tests** that must still pass: `cudnn_custom_call_compiler_test` if it exists at v3, and `nvptx_compiler_test`. They are built and run with `tools/build_and_test.py --phase dev` (`tacc/candidate_s6.slurm`).

## T2: development check (S6), on the A100

- `run_workload.py --steps check` with sides `vr=v3 cand=r03-c1` on all 5 fam11 training workloads, normal and scaled, against the float64 oracle.
  - **Failure:** a workload that passes with v3 fails with the candidate, or its compile fails.
  - Also record each compile's time (`compile.json`) against v3's.
- **Program identity** (`tacc/program_diff.py`) on the cumulative suite's other workloads (11 fam01, 11 fam17, 11 fam20) and the 12 models, against v3. This is the r02 `suite.py required` set plus r02's additions.
  - **Failure:** any of these programs differs from v3's (prediction: all identical; `strategies.md`, "Reach and risk").
- **Deviceless check** with `tacc/hlo_opt_cpu.slurm` on the candidate snapshot: the same 3 fam11 modules produce the custom call. This also exercises the probe's deviceless path.

## T3: what the candidate emits

On fam11 2871 (the largest), 2463 (odd length, B = 1) and 233 (smallest):
- the optimized HLO has one `__cudnn$fmhaSoftmax` per call, `fmha_scale` = 0.08837890625 (fp16 1/11.3125), and no GEMM or softmax fusion left;
- the profiled kernels are one cuDNN `sdpa…flash_fprop` kernel per call, plus any copy the layout needs. Every extra kernel is named and explained;
- grid and block size are read from the ncu record.

## T4: repeatability (hardware safety, G6)

- The oracle check 3 times each on fam11/4x32x2871x2871x128 and fam11/3x8x233x233x128 (`tacc/repeat_runs.slurm`).
  - **Failure:** outputs differ between runs. That would contradict §3's assumption and be reported before the gate.
- `compute-sanitizer --tool racecheck` and `--tool memcheck` on fam11/3x8x233x233x128 with the candidate, if the cluster's CUDA toolkit has them. If not, this is recorded as not done.
  - **Failure:** any reported hazard or invalid access.

## T5: the merge gate

M1 to M7 on the frozen candidate, without `--fresh-autotune` (design §8). Raw records go under `rounds/r03/candidates/c1/`.

## T6: what the protocol does not count

The output zeroing before each fMHA call (design §9) is measured with `nsys` (CUDA memset trace) on fam11 2048 and 2871 with the candidate, if `nsys` runs on the node. If not, the bound from bytes is reported. The result goes into the decision report next to the gate's ratios. It does not change the gate's measurement.
