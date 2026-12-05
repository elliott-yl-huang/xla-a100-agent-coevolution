# Round r05 (run v2): tuning opportunities

Existing XLA options measured on training workloads only, with the experiment side of `tools/run_workload.py` (exp = v4 +
the option, against v1 in the same ABBA runs; oracle-checked; cold times at the A100's base clock, `ncu --clock-control
base`). Recorded, not applied: a tuning opportunity is not a compiler patch.

## `xla_gpu_enable_triton_gemm=false` (xla.proto field 188), gaps r04-g2 and r05-g1

**Speed (experiment X3B, node step 260c, `rounds/r05/inspect/experiments/x3b/`):** every dot to cuBLAS(Lt).

| Workload | v1 us | exp us | v1 / exp | note |
|---|---|---|---|---|
| v2f_trmm_f32/2048x2048x0x0x0x0x1x1 | 2568.2 | 1798.1 | 1.428 | v1 and v4 chose a Triton f32 GEMM |
| v2f_syrk_f32/2048x4096x0x1x1 | 3579.4 | 3394.8 | 1.054 | |
| v2f_mixed_bf16/4096x4096x4096x1x0x1x1x1 | 979.6 | 979.4 | 1.000 | this compile of v1 already chose cuBLAS (the pairing's v4 compile chose Triton: 1630.1 us) |
| v2f_sparse_f16/2048x2048x8192x0x0x1 | 476.7 | 476.8 | 1.000 | v1 already cuBLAS here (the pairing's v4 compile: Triton, 544.5 us) |
| v2f_b2b_gemm_f16/81920x576x64x128 | 133.9 | 152.7 | 0.877 | slower: Triton is the better choice |
| v2f_mixed_bf16/4096x16x4096x1x0x1x1x1 | 37.1 | 84.7 | 0.439 | slower: Triton is the better choice |

Every program passes the oracle. As in r04 (its X2), the option wins where the autotuner's Triton choice is the slower one
and loses up to 2.3x where Triton is right: a module-level choice for f32-heavy programs, not a default and not a rule.
Two of the four shapes changed backend between compiles of the same module (the pairing's v4 compile against this
session's v1 compile): see the triage addendum on backend selection.

**Accuracy (experiment X1, node step 260a, `x1/`), gap r05-g1:** on v2f_b2b_grouped_f16/15x2048x1024x64x128 the option
sends the 30 dots to cuBLASLt with epilogue `BIAS_RELU`, which adds the bias before the one rounding to fp16: the scaled
kind then passes (0.500x the bound, as torch) where v1 and v4's Triton programs fail (1.145x); the normal kind 0.499x
against 0.727x. The plain fp16 pair shows the same effect (X3B: 0.499x against v1's 0.860x on the normal kind). This is
not a fix of the frontend's double rounding (r05-g1), only XLA's cuBLASLt path folding it away.

## `xla_gpu_autotune_num_timed_runs=200` (field 571), gap r05-g5: not a tuning opportunity

Experiment X3C (node step 260d, `x3c/`): 200 timed runs per autotuner candidate instead of the default, from an empty
autotune cache. It changes which candidates are profiled in a clock burst, not the bias: trmm_f32 1.428x and syrk_f32 1.055x
faster than v1 (cuBLASLt chosen), the mixed-input 4096^3 and the two Triton-favoured shapes unchanged, but the dense fp16
2048x2048x8192 GEMM 0.877x (Triton chosen; profiled 359.0 us, runs 545.0 us at base clock). See
`triage_addendum_backend.md`.

## No existing option: r05-g2, r05-g3

- **r05-g2:** no option changes `FuseConvertToS8`'s patterns; the only way to the s8-output convolution today is a module
  without the explicit round (X2), which is not the contract's program. A pass predicate (candidate c1).
- **r05-g3:** no option changes `ShouldFuseUser`'s side-input rule; the bias's type is the contract's. A pass predicate
  (candidate c1).
