# Round r04, triage addendum for candidate c2 (2026-11-30)

**Why.** The user accepted c1's REJECT and left the decision to build c2 (strategy A′, `strategies.md` §2) to the agent,
who decided to build it (ledger `m7_decision` and `decision`, 16:20:21Z). c1 was rejected for two defects of substance
(`candidates/c1/decision.md` §1–2): the smallest int8 GEMM of its evaluation set ran 1.21× v3's time (M5), and the
fold exposed an XLA bug in which Triton int8 GEMMs with a 16-wide K tile return twice the right result (G6). This
addendum establishes what c2 needs before its design: which pass splits the small dot, whether keeping it unsplit is
enough (x5), and whether the bug is v3's and reachable outside the autotuner's check (x6).

**Data.** The r04 training workloads; c1's gate records; and c1's opened evaluation set, validation data since it was
opened (PROTOCOL §2): its 18 int8 shapes are timed again in x5. The next evaluation set stays sealed until c2's
freeze. Times are cold, at the A100's base clock (`ncu --clock-control base`), from `tools/run_workload.py` ABBA runs.
The experiments' names follow the c2 decision record (x5, x6; there is no x4).

## 1. x5a: the pass that splits the folded dot over K

- **Run:** node step 213 (c306-002, job 3618426), `tools/run_workload.py v2e_gemm_s8s32/32x192x864x1x0x0/normal
  --side v1 --side exp=<r04-c1-gate> --exp-flags=xla_dump_hlo_pass_re=.* --steps compile`
  (`inspect/experiments/x5/x5a/`; compile record `artifacts/compile/ea6c0128c6368756bc9892e7e3e11d3c/`).
- **Result:** the first dump that holds the split dot is
  `module_0000.jit_jax_func.0024.hlo_normalization.after_splitk-rewriter.before_triton-gemm-rewriter.txt`:
  `%dot.3 = s32[2,192,32]{2,1,0} dot(%reshape, %reshape.1), lhs_batch_dims={1}, lhs_contracting_dims={2}, ...`. The
  dump before it holds the folded, unsplit dot `%dot = s32[192,32]{1,0} dot(%Arg_1.1, %Arg_0.1)` (s8 operands).
- **The pass:** `SplitkRewriter` (`xla/backends/gpu/transforms/splitk_rewriter.cc`), added before `GemmFusion` when
  Triton GEMMs are on (`gpu_compiler.cc:2111`). It skips any dot with an s32 operand ("neither cuBLAS nor Triton
  support s32"), which is why v3's widened dots were never split, and chooses the split from a cost model
  (`EstimateGemmCostAfterSplitK`, A100 weights compute 100, memory 0.0667, reduction memory 467.8, reduction launch
  5.65·10^7). For 32×192×864 it predicts 7.08·10^8 unsplit and 4.45·10^8 with a split of 2 (computed from the
  source). The only option is `xla_gpu_experimental_force_split_k` (`xla.proto` 472; 0 = the heuristic, 1 = no
  split); split-K autotuning was removed (`xla_gpu_enable_split_k_autotuning` is reserved).

## 2. x5b: the int8 GEMM unsplit, against v3 and c1's split

- **Runs:** node steps 213–215 (c306-002, v330-010, v330-014; 16:26–17:00Z), `tools/run_workload.py <wid> --side v1
  --side vr=<v3> --side exp=<r04-c1-gate> "--exp-flags=xla_gpu_experimental_force_split_k=1
  xla_dump_autotune_logs_to=<log>" --steps check,time` on c1's 23 changed int8 workloads (5 training, 18 of c1's
  opened evaluation set) (`inspect/experiments/x5/x5b/`, summary `x5/summary.json`, step `tacc/steps/r04_c2_x5.sh`).
  v1 and v3 compile to the same program on every one (the harness aliased and timed them once).
- **All 23 unsplit programs pass the exact integer rule.** Cold medians per half; the table shows the mean of the
  two halves. "c1, split as chosen" is c1's gate session (its own v3 times), so "unsplit ÷ split" compares two sessions
  through v3's program; independent compiles of the same structure also differ (896×1664×6336: one kernel in both, a
  14% difference), so differences under about 15% are not read as effects of the split.

| Tier | Workload | Multiply-adds | v3 (µs) | c1, split as chosen (µs, ÷ v3) | c1 unsplit (µs, ÷ v3) | Unsplit ÷ split | Kernels v3 / c1 / unsplit | Unsplit backend |
|---|---|---|---|---|---|---|---|---|
| val | s8s32 32x192x864x1x0x0 | 5.3 M | 12.0 | 14.6 (1.213) | 14.0 (1.167) | 0.962 | 1 / 2 / 1 | triton |
| val | s8f16 64x480x320x1x0x1 | 9.8 M | 21.1 | 14.4 (0.682) | 6.9 (0.326) | 0.478 | 2 / 2 / 1 | triton |
| val | s8s32 32x576x704x1x0x0 | 13.0 M | 26.2 | 14.1 (0.538) | 10.4 (0.397) | 0.739 | 2 / 2 / 1 | triton |
| val | s8s32 32x672x800x1x0x0 | 17.2 M | 30.4 | 16.2 (0.542) | 14.0 (0.461) | 0.850 | 2 / 2 / 1 | cublas |
| val | s8f16 2208x32x640x1x0x1 | 45.2 M | 64.5 | 10.3 (0.160) | 10.8 (0.168) | 1.045 | 2 / 1 / 1 | triton |
| val | s8f16 3136x32x1952x1x0x1 | 195.9 M | 129.6 | 23.7 (0.183) | 27.5 (0.212) | 1.155 | 1 / 2 / 2 | cublas |
| val | s8s32 6240x32x2880x1x0x0 | 575.1 M | 365.7 | 30.6 (0.084) | 30.6 (0.084) | 0.997 | 1 / 2 / 1 | cublas |
| val | s8 128x8416x736x1x0x1x13 | 792.9 M | 696.2 | 25.7 (0.037) | 26.1 (0.038) | 1.015 | 2 / 1 / 1 | triton |
| val | s8s32 64x2848x4736x1x0x0 | 863.2 M | 913.8 | 33.4 (0.036) | 37.8 (0.041) | 1.137 | 1 / 2 / 1 | cublas |
| train | s8 32x8192x4096x1x0x1x14 | 1.07 G | 770.8 | 42.6 (0.055) | 37.6 (0.049) | 0.883 | 2 / 2 / 1 | triton |
| val | s8f16 32x4448x14784x1x0x1 | 2.10 G | 2012.1 | 79.5 (0.040) | 114.2 (0.057) | 1.438 | 1 / 2 / 1 | triton |
| val | s8 288x4256x1728x1x0x1x13 | 2.12 G | 1109.3 | 37.4 (0.034) | 37.3 (0.034) | 0.997 | 2 / 1 / 1 | triton |
| train | s8 512x512x8192x1x0x1x14 | 2.15 G | 2155.1 | 47.7 (0.022) | 64.8 (0.030) | 1.352 | 2 / 2 / 2 | cublas |
| val | s8f16 32x11072x8512x1x0x1 | 3.02 G | 3424.8 | 111.4 (0.033) | 92.5 (0.027) | 0.830 | 1 / 2 / 1 | triton |
| val | s8s32 640x512x14176x1x0x0 | 4.65 G | 4265.6 | 191.6 (0.045) | 99.2 (0.023) | 0.517 | 1 / 4 / 1 | cublas |
| val | s8 1120x2496x2816x1x0x1x14 | 7.87 G | 4940.6 | 100.6 (0.020) | 98.3 (0.020) | 0.979 | 2 / 1 / 1 | triton |
| val | s8f16 896x1664x6336x1x0x1 | 9.45 G | 8429.5 | 131.0 (0.015) | 112.5 (0.013) | 0.860 | 1 / 1 / 1 | triton |
| val | s8 3008x8768x512x1x0x1x12 | 13.50 G | 13980.7 | 169.2 (0.012) | 168.1 (0.012) | 0.994 | 2 / 1 / 1 | triton |
| val | s8 352x6048x7904x1x0x1x14 | 16.83 G | 19099.0 | 215.7 (0.011) | 219.2 (0.011) | 1.013 | 2 / 2 / 2 | cublas |
| train | s8f16 2048x4096x4096x1x0x1 | 34.36 G | 25222.6 | 314.9 (0.013) | 312.2 (0.012) | 0.993 | 1 / 1 / 1 | triton |
| val | s8 1056x12320x2784x1x0x1x14 | 36.22 G | 23851.1 | 390.5 (0.016) | 395.1 (0.017) | 1.010 | 2 / 2 / 2 | cublas |
| train | s8 4096x4096x4096x1x0x1x14 | 68.72 G | 50261.5 | 573.9 (0.011) | 580.5 (0.012) | 1.010 | 2 / 1 / 1 | triton |
| train | s8s32 4096x4096x4096x1x0x0 | 68.72 G | 50201.0 | 652.7 (0.013) | 606.9 (0.012) | 0.931 | 1 / 1 / 1 | cublas |

- **The flagged shape stays slower without the split:** 32×192×864 unsplit takes 14.0 µs, 1.167× v3 (c1 split:
  1.213×). The loss is not the split. With an output of 32 × 192 (two 128 × 32 tiles), the GEMM walks K = 864 in a
  serial loop, while v3's one reduction kernel spreads the multiply-adds over the whole GPU; unsplit time grows with
  K at small outputs (6.9, 10.4, 14.0 and 14.0 µs at K = 320, 704, 800 and 864).
- **Above the flagged shape, every folded program is faster than v3, split or not:** from 0.33 to 0.011 of v3's time
  unsplit, 0.68 to 0.011 split.
- **`SplitkRewriter`'s split helps some int8 dots and hurts others, by up to about 2× either way:** unsplit is faster on
  64×480×320 (0.48), 640×512×14176 (0.52, where the split made 4 kernels) and 32×576×704 (0.74); the split is faster
  on 32×4448×14784 (1.44 unsplit ÷ split), 512×512×8192 (1.35, training) and 3136×32×1952 (1.16).

## 3. x6: the 16-wide K tile bug at v3

- **Runs:** node step 216 (c306-002, 16:53–16:55Z), checks only (`tacc/steps/r04_c2_x6.sh`,
  `inspect/experiments/x6/`), on the training workload `v2e_gemm_s8s32/4096x4096x4096x1x0x0/normal`. The input
  `x6/inputs/v2e_gemm_s8s32__4096x4096x4096x1x0x0__direct_s8_dot.mlir` is its StableHLO with the converts removed: the
  `dot_general` takes the s8 operands with an i32 result (what JAX emits for an int8 matmul with an int32 result; for
  K ≤ 2^17 − 1 the same integers as the widened form). Forced configuration:
  `xla_gpu_override_triton_config=block_m:128,block_n:128,block_k:16,split_k:1,num_stages:3,num_warps:4,num_ctas:1`
  (`xla.proto` 577) with `xla_gpu_cublas_fallback=false` (247) and `xla_gpu_autotune_level=1` (123; the output check
  runs only at ≥ 4).

| Run | Compiler | Input | Configuration | Program's dot | Check |
|---|---|---|---|---|---|
| x6a | v3 | direct s8 dot | forced, block_k 16, level 1 | Triton nested GEMM, contraction tile 16 | **fail**: 16,777,196 of 16,777,216 elements wrong |
| x6b | v3 | direct s8 dot | forced, block_k 32, level 1 | Triton, tile 32 | pass (exact) |
| x6c | v3 | direct s8 dot | default (level 4) | Triton, tile 64 | pass (exact) |
| x6d | c1 | the workload's own (widened) | forced, block_k 16, level 1 | Triton, tile 16 | **fail**: as x6a |

- **What the wrong values are** (node step 217, `tacc/steps/r04_c2_x6_outputs.py`, `x6/outputs.json`): the
  recorded programs of x6a, x6d and x6b run once more with the harness's own run command, outputs kept. In x6a and
  x6d every element whose correct value is nonzero is **exactly twice** it (ratio 2.0 on all 16,777,196); the 20
  elements whose correct value is 0 are 0 (hence the 20 matches). x6b's output equals the reference.
- **Reading:** the bug is v3's (and XLA's at the pinned commit): a Triton GEMM of an s8 x s8 -> s32 dot with a 16-wide
  contraction tile computes twice the result. XLA's own search space generates such tiles for 8-bit operands
  (`dot_search_space.cc:419` `GetMinContractingTileSize`: max(128 bits / 8, 16) = 16 elements, while the int8 MMA of
  Triton's programs on the A100, `mma.sync.m16n8k32`, consumes 32), and only the autotuner's output check at level ≥ 4
  keeps them out (c1's autotune log: 8 of 19 configurations rejected as wrong results). With a forced configuration
  at a level below 4 (x6a, x6d) the doubled result reaches the program's output. The same follows, by inference and not
  run here, for autotune results loaded from a file or cache (applied without the output check) and for an autotune at
  levels 1–3 that chooses a 16-wide tile. v3 meets it for any program that writes an s8 dot directly; c1's fold makes
  every widened int8 GEMM such a program (x6d).
- **Not established:** where in Triton's lowering the doubling arises; whether a level-1 to level-3 autotune would
  choose a 16-wide tile on its own (x6 forces it); loaded results (not run); other GPUs.

## 4. What c2 takes from this

1. **A size bound on the fold** (gap r04-g1, revised rule). Keeping the small dot unsplit does not remove the loss
   (x5); keeping it unfolded does (v3's program). The bound is on the multiply-adds (result elements, batch included,
   times K): v3's reduction costs about 4 µs + 1.5 µs per million multiply-adds on these shapes (c1's gate: 12.0, 21.1,
   26.3, 29.9 and 64.4 µs at 5.3, 9.8, 13.0, 17.2 and 45.2 million), while the folded programs take 10–16 µs split as
   `SplitkRewriter` chooses and 7–14 µs unsplit there. c2 folds from 2^24 (16.8 million) multiply-adds, where v3 is
   predicted at about 29 µs: a margin of about 1.8× over the slowest folded small program (16.2 µs), which also covers
   `SplitkRewriter` choosing up to 2× worse than the alternative (§2). A small output with a long K is the adverse case
   (the flagged shape's kind). At the bound such a dot gets a deep split: computed from the cost model's source, not
   measured, a 32 × 192 output at 2^24 (K = 2731) gets a split of 16 (estimates 7.91·10^8 against 8.39·10^8 for 8 and
   2.24·10^9 unsplit), so its serial K loop is about 171 deep instead of 2731. It keeps 3 of c1's 18 evaluation shapes on
   v3's path (5.3, 9.8 and 13.0 million), and gives up the gains of two of them (split 1.47× and 1.86×, unsplit 3.1× and
   2.5×).
2. **The guard on 8-bit integer K tiles** (gap r04-g5, below): in `ConvertTritonGemmConfig`, the one pass every Triton
   GEMM configuration takes to code generation (autotuner candidates, `triton.cc:358`; the final compile,
   `gpu_compiler.cc:3393`; overrides and loaded results), a contraction tile below 32 of a dot whose operands are both
   8-bit integers becomes 32. The search space's minimum (the root of the candidates) is left for later: changing it
   changes the autotuner's search space, and with it the gate's protocol (fresh autotuning, MEASUREMENT §9 rules 4–5;
   fresh compiles differ for 2 of 3 workloads on this node type, `versions/v1/autotune_noise_v2.json`).
3. **`SplitkRewriter` unchanged:** its choices are mixed for int8 (§2) and no folded shape at or above the bound loses
   to v3 either way.
4. **Recorded, not taken:** int8 dots between 5.3 and 16.8 million multiply-adds would gain 2.5–3.1× unsplit (§2);
   `SplitkRewriter`'s cost model mis-ranks split and unsplit int8 GEMMs by up to 2× (its weights do not distinguish int8
   from 16-bit operands). Both would need a policy measured on more small shapes than this round has.

## 5. Gap r04-g5 (appended to `gaps.json`)

Class `legality/verification`, readable. A wrong-result bug in XLA's Triton int8 GEMM: a contraction tile narrower
than the int8 MMA's 32 elements doubles the result. Phase P4/P5 (configuration to tiles, code generation): the search
space offers 16-wide tiles for 8-bit operands and `ConvertTritonGemmConfig` passes any tile to the emitter. Rung 2 (a
legality policy where configurations become tiles). Rule: a Triton GEMM tile of a dot whose two operands are 8-bit
integers has a contraction size of at least 32. Predicted change at the default autotune level: none in any program
(the output check already rejects the 16-wide tiles; the tuning itself sees 16-wide candidates compile to 32-wide
tilings); with a forced or loaded 16-wide configuration, or at autotune levels 1–3: the program's int8 GEMMs use
32-wide tiles and their results are right. Counterexample: an f16 dot with a 16-wide tile keeps it (its MMA consumes 16).
