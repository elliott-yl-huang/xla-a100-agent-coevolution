# r04 c2 design: c1's int8 fold with a size bound, and a guard on 8-bit integer K tiles

Gap r04-g1 (`rounds/r04/diagnosis.md` §1) and the latent bug c1 exposed (`candidates/c1/decision.md` §2; gap r04-g5,
`rounds/r04/triage_addendum_c2.md`). v_r = v3 (4b036b3). Stage S5 (design review, `/xla-ir-review`). c2 is strategy A′
of `rounds/r04/strategies.md`; the user accepted c1's REJECT on 2026-11-30 and left the decision to build c2 to the
agent (ledger `m7_decision`, `decision` 16:20:21Z).

**Data used.** The r04 training workloads; c1's gate records and c1's opened evaluation set, validation data since it
was opened (PROTOCOL §2), through experiments x5 and x6 (`triage_addendum_c2.md`). c2's gate takes M4 from the next
evaluation set and re-checks c1's set as validation data for M2 and M5.

## 1. The change

c2 = c1 (commit `1e68605`, unchanged in substance) + two changes.

1. **A size bound on the fold** (`integer_dot_convert_folding.cc`, `CanFold`): fold only a dot with at least
   2^24 multiply-adds (the product of the dot's result dimensions, batch included, and its contracting size). A smaller
   widened dot keeps v3's path: `DotStrengthReduction`'s broadcast, multiply and reduce, one kernel.
2. **A guard on 8-bit integer K tiles** (`xla/backends/gpu/transforms/convert_triton_gemm_config.cc`,
   `RewriteFusion`): when both operands of the fusion's dot are 8-bit integers (s8, u8), a Triton GEMM configuration
   with `block_k` < 32 is widened to `block_k` = 32 before it becomes the dot's contraction tile and the fusion's
   block-level parameters. The pass converts every Triton GEMM configuration into tiles, whatever its source: the
   autotuner's candidate compiles (`xla/backends/gpu/autotuner/triton.cc:358`), the final compile after the autotuner
   (`xla/service/gpu/gpu_compiler.cc:3393`), `xla_gpu_override_triton_config(s_file)`, and loaded autotune results.
3. **Tests:** c1's test file with its folded and kept modules enlarged to at least 2^24 multiply-adds (so that each
   kept case is kept for its own reason, not for its size), plus the bound's boundary cases; three new cases in
   `convert_triton_gemm_config_test`.

No new opcode, fusion kind, emitter, custom call, backend config, proto field or debug option. No change to the
autotuner, its search space, configuration tables or cost model (§5).

## 2. Necessity (G1)

### 2.1 The size bound (c1's M5 failure)

| Existing construct | Why it does not close the gap |
|---|---|
| `xla_gpu_experimental_force_split_k=1` (no split over K) | x5: the unsplit int8 GEMM of the flagged shape (s8s32 32×192×864) still takes 1.17× v3's time (c1's split: 1.21×). The loss is the GEMM path's fixed cost, not the split. |
| A change to `SplitkRewriter` | Same reason; and x5 shows the split helps larger int8 dots (64×2848×4736: unsplit 1.14× the split's time). |
| `IsMatrixMultiplicationTooSmallForRewriting` (`matmul_utils.cc:1137`), `DotStrengthReduction`'s threshold 10,000,000 | It measures (M + N)·K, a proxy built for matrix-vector dots. It ranks the flagged dot (193,536) above 64×480×320 (174,080), which gains 1.47× from the fold, and it would keep winning shapes unfolded (288×4256×1728: 7.9 M, a 29.7× gain in c1's gate). |
| `xla_gpu_gemm_rewrite_size_threshold` (GemmFusion, GemmRewriter) | Decides between a GEMM and the classical emitters for tiny dots (default threshold far below these sizes); not the strength-reduction choice. |
| The autotuner | The fold is an HLO rewrite before autotuning; XLA's autotuner no longer compares split and unsplit forms either (`xla_gpu_enable_split_k_autotuning` is reserved). |

**The bound.** v3's path for a widened int8 dot is one input-reduce kernel whose time grows with the multiply-adds:
c1's gate measured 12.0, 21.1, 26.3, 29.9 and 64.4 µs at 5.3, 9.8, 13.0, 17.2 and 45.2 million multiply-adds (cold,
base clock), about 4 µs + 1.5 µs per million. The int8 GEMM path costs 10.3 to 16.2 µs on the same shapes split as
`SplitkRewriter` chooses, 6.9 to 14.0 µs unsplit (x5), nearly independent of size there; what grows is the serial K
loop of a GEMM with few output tiles, the flagged shape's case. At 2^24 (16.8 million) v3's kernel is predicted at
about 29 µs, against at most 16.2 µs for the GEMM path: a margin of 1.8×, against the gate's 5% limit, which also
covers `SplitkRewriter` choosing up to 2× worse than the alternative (x5). 2^23 would leave no margin (v3 predicted at
16.6 µs).
The bound is a property of the product (rung 2: a target policy constant, on the A100, the only target folded and
measured), not a list of shapes: in c1's evaluation set it keeps 3 of 18 shapes on v3's path (5.3, 9.8 and 13.0
million multiply-adds), giving up the 1.47× and 1.86× gains of two of them.

### 2.2 The guard (G6 of c1)

| Existing construct | Why it does not close the gap |
|---|---|
| The autotuner's output check | It rejects the 16-wide K tiles of int8 dots (c1's autotune log: 8 of 19 configurations, every element twice the right value), but only at `xla_gpu_autotune_level` ≥ 4 (`config_assigner_pass.cc:405, 434`). x6: at level 1, or with a forced configuration, the wrong result reaches the program's output, at v3 for a direct s8 dot. |
| `TritonDotFusionSearchSpace::GetMinContractingTileSize` (`dot_search_space.cc:419`) | The root cause of the candidates: max(128 bits / operand width, 16) = 16 elements for 8-bit operands, while the int8 MMA Triton emits on the A100 (`mma.sync.m16n8k32`) consumes 32. Raising it to 32 for 8-bit integers would stop generating the candidates, but it does not cover forced configurations or loaded autotune results, and it changes the autotuner's search space (a fresh-autotune gate, MEASUREMENT §9 rules 4 and 5). Recorded as a follow-up (§9). |
| `TritonGemmConfig::FromProto` (`matmul_utils.cc:1084`) | Sees the configuration, not the dot's operand types. |

`ConvertTritonGemmConfig` is the one place that sees both the configuration and the dot, on every path to code
generation (§1.2).

## 3. Semantic contract (G2, G4)

- **The fold** keeps c1's contract (c1_design.md §3): for s8 values and K ≤ 2^17 − 1 every partial sum stays in the s32
  range, so the folded dot returns the same integers in every summation order. The bound only narrows the set of dots
  that fold; an unfolded dot is v3's program.
- **The guard** changes no value semantics: it replaces a tiling that computes wrong results with one the hardware
  instruction supports. Integer accumulation is exact, so the tile size does not change the result. A K smaller than 32
  is masked by the emitter as for any tile larger than the dimension.
- **Types:** the guard applies to dots whose two operands are 8-bit integer types (s8, u8, signed or not); every other
  dot keeps its configuration unchanged.
- **Failure behaviour:** none new. A forced configuration whose widened tile no longer fits is handled as any
  configuration that does not tile (FindBlockLevelParameters returns an error, the autotuner skips the candidate). For
  8-bit operands the widened tile uses at most (block_m + block_n) × 32 bytes per pipeline stage.
- **Target:** the fold stays CUDA ≥ 8.0 only. The guard runs wherever Triton GEMMs do; on every target it only removes
  tilings narrower than the 32-element integer MMA shape of NVIDIA GPUs from compute capability 8.0 on.

## 4. Lowering and consumers (G3, P5, P7)

As c1 (c1_design.md §4), plus:

| Consumer | Effect |
|---|---|
| `ConvertTritonGemmConfig` | The guard (§1.2): the dot's contraction tile and `FindBlockLevelParameters` take the widened configuration. |
| Triton backend candidate compile (`triton.cc:358`) | Uses the pass: a 16-wide candidate of an 8-bit integer dot compiles to the 32-wide tiling. |
| Final pipeline (`gpu_compiler.cc:3393`) | Uses the pass after the autotuner: any configuration, overridden or loaded, is widened. |
| `GemmFusion` (`gemm_fusion.cc:752`) | Calls `FindBlockLevelParameters` with the default configurations only to decide fusibility; not a path to code. |
| Autotune results and caches | Store the configuration as chosen (possibly `block_k` 16 for an 8-bit integer dot, which now runs as 32): no format change. |

Serialized artifacts: none changes (`GpuExecutableProto`, `ThunkProto`, custom-call targets, runtime-read
`DebugOptions`).

## 5. Autotuning

`changes_autotuning: false`.

- No autotuner code, backend, configuration table, search space or cost model changes. The autotuner considers the
  same configuration list for every instruction.
- The guard changes the code that a 16-wide configuration of an 8-bit integer dot compiles to (from wrong results to
  the 32-wide tiling), like an emitter fix. Every such dot in this suite is a dot c2 folds, a new instruction that no v3
  autotune cache holds, so it is tuned afresh under decision reuse as well; no reused decision can mask the change
  (MEASUREMENT §9 rule 4's concern). v3's programs hold no 8-bit integer dot: in v3's optimized HLO of c1's 652 gate
  workloads (651 on file), no computation holds both a dot and an s8 or u8 array (checked 2026-11-30:
  `inspect/c2_review/v3_int8_dots.py`, output `v3_int8_dots.out`).
- Effect on the folded dots' tuning: the 16-wide candidates, rejected as wrong results under c1, now compile to valid
  32-wide tilings and can be chosen; the result is the same integers.

## 6. Predicted reach (M3)

- **Changed:** the int8 families (`v2e_gemm_s8s32`, `v2e_gemm_s8f16`, `v2e_gemm_s8`): all 5 training workloads (1.07
  to 68.7 billion multiply-adds) and their scaled kinds; in c1's evaluation set (validation) 15 of 18 shapes.
- **Unchanged (identity with v3):** the int8 dots below 2^24 multiply-adds (in c1's set: s8s32 32×192×864, s8f16
  64×480×320, s8s32 32×576×704); every float workload of r04; all of `suite/cumulative.json`; the model suite.
- One-workload wins: none; the rules are a type property and a size class.

## 7. Test plan (G2, G3, G5, G6)

- **Unit, `integer_dot_convert_folding_test`:** c1's folded cases at ≥ 2^24 multiply-adds (plain, convert of a
  transpose, batched transpose of a convert, K = 131071); new: a 256×256×256 dot (exactly 2^24 multiply-adds) folds,
  a 256×255×256 dot (2^24 − 65,536) does not, and a batched dot whose batch takes it over the bound folds;
  c1's kept cases (s16, u8, f16 → f32, s8 → f32, one widened operand, s64 result, K = 131072, convolution) enlarged
  past the bound.
- **Unit, `convert_triton_gemm_config_test`:** an s8 × s8 → s32 dot with `block_k` 16 gets the contraction tile 32;
  a u8 dot likewise; an s8 dot with `block_k` 64 keeps 64; an f16 dot with `block_k` 16 keeps 16.
- **Existing targets rerun:** `convert_operand_folding_test`, `dot_strength_reduction_test`,
  `convert_triton_gemm_config_test` (whole), `dot_search_space_test` (unchanged code, sanity).
- **S6 GPU development check:** `tools/run_workload.py --steps check` with the vr (v3) and cand sides on the 5 int8
  training workloads, normal and scaled (changed, exact integer rule), and c1's counterexamples (f16, f16 → f32, bf16,
  f32, f64, grouped f16, bias + GELU GEMMs: programs identical to v3's).
- **G6 (hardware safety, execution):** on the c2 development snapshot, x6's two failing runs repeated: the direct s8
  dot module and the widened 4096³ s8 → s32 training workload, each with the forced configuration `block_k` 16 at
  autotune level 1 without cuBLAS fallback. Pass: both exact. Then the PTX of the forced program: `mma.sync.m16n8k32`
  with `.s32.s8.s8.s32`, a K-loop step of 32 elements, `cp.async` waits and barriers before the `ldmatrix` reads.
  Failure: any mismatch, or a 16-element K step.

## 8. Principles

| | Score | Why | Counterexample considered |
|---|---|---|---|
| P1 ergonomic | 3 | No interface; a bound in a 20-line policy and a 10-line guard | none |
| P2 transparent | 3 | The fold and the tiles are in the optimized HLO (`backend_config` sizes); the guard logs at VLOG(1) | a widened override is not reported to the user above VLOG |
| P3 canonical | 3 | No new form | none |
| P4 type-checked | 3 | The fold admits one type triple, static shapes, ALG_UNSET, bounded K and a size class; the guard is keyed to the operand types | the bound is a measured constant for one target |
| P5 analysis-friendly | 3 | Data dependences unchanged | — |
| P6 test-gated | 3 | Unit tests per rule and per rejection; GPU check of the forced 16-wide case; gate | — |
| P7 analysis-consistent | 3 | Every consumer of a Triton GEMM configuration audited (§4); the guard is on the one conversion every path takes | a future path that emits a Triton GEMM without the pass |
| P8 hardware-grounded | 3 | The 32-element K tile is the int8 MMA shape; the fold's CUDA ≥ 8.0 gate is unchanged | the bound is measured on the A100 only |

## 9. Not in c2 (recorded)

- `GetMinContractingTileSize` for 8-bit integer operands (the root of the 16-wide candidates): a search-space change
  for a later candidate, with a fresh-autotune gate. Until then the guard makes those candidates compile correctly.
- The bound's value on other GPUs; int8 dots between 5.3 and 16.8 million multiply-adds, where the fold may gain
  (c1's 9.8 and 13.0 million shapes: 1.47× and 1.86×) but the margin is not established.
- Where in Triton the 16-wide int8 tile doubles the result (the guard does not depend on it).
