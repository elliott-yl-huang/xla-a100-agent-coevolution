# Round r04 (run v2): tuning opportunities

Existing XLA options and constructs measured on training workloads only, with the experiment side of
`tools/run_workload.py` (exp = v3 + the option, against v1; oracle-checked, ABBA, base clocks). Recorded, not applied:
a tuning opportunity is not a compiler patch.

## `xla_gpu_enable_triton_gemm=false` (xla.proto 188), gap r04-g2

Experiment X2 (node step 191, `rounds/r04/inspect/experiments/x2{,_t}/`): every dot to cuBLAS. On the f32 (precision
HIGHEST) training shapes where v3's autotuner chose a Triton GEMM fusion, cuBLAS's SGEMM is faster:

| Workload | v1 µs | exp µs | v1 ÷ exp |
|---|---|---|---|
| v2e_gemm_f32/2048x2048x2048x1x0x1 | 2563.5 | 1774.7 | 1.444 |
| v2e_gemm_f32/2048x4096x1024x1x0x1 | 2120.5 | 1768.2 | 1.199 |
| v2e_gemm_f32/3456x4096x4096x1x0x1 | 14298.7 | 11202.8 | 1.276 |
| v2e_gemm_f32/4096x4096x2048x0x0x1 | 8090.7 | 6643.4 | 1.218 |
| v2e_gemm_f32/2048x2048x2048x0x0x1 | 1709.9 | 1709.9 | 1.000 (v1's own compile already chose cuBLAS; v3's chose Triton, 2550.4 µs in pairing) |
| v2e_gemm_f32/1024x1024x1024x0x0x0 | 233.6 | 233.5 | 1.000 (cuBLAS in both) |
| v2e_grouped_f32/16x1024x512x512x1x1x0 | 933.5 | 862.4 | 1.082 |
| v2e_grouped_f64/8x512x512x512x1x1x0 | 322.9 | 309.8 | 1.043 |
| v2e_grouped_f32/8x512x1024x1024x1x1x0 | 770.9 | 807.5 | 0.955 (slower: Triton was the better choice) |
| v2e_gemm_f64/27x31x17x1x0x1 | 5.2 | 7.7 | 0.679 (slower: Triton was the better choice) |

Every program passes the oracle (normal and scaled kinds). The option applies to every dot of a module, 16-bit ones
included, where XLA's Triton GEMMs are at parity with or ahead of cuBLAS in this round's pairing (f16, bf16); it is a
module-level choice for f32-heavy programs, not a default.

## Dot algorithm `TF32_TF32_F32_X3`, gap r04-g3

Experiment X3 (node step 192, `x3{,_t}/`, edited modules in `inputs/x3_tf32x3/`): an existing construct a program can
ask for (JAX: `precision=lax.DotAlgorithmPreset.TF32_TF32_F32_X3`); the frontend's matmul precision "highest" does not.
All 16 f32 and grouped f32 programs pass the f32 rule (errors 0.16–0.26% of the bound). Times against v1 (v1 = cuBLAS or
Triton as v1 chose):

| Workload | v1 µs | exp µs | v1 ÷ exp |
|---|---|---|---|
| v2e_gemm_f32/2048x2048x2048x1x0x1 | 2564.1 | 1181.8 | 2.170 |
| v2e_gemm_f32/2048x4096x1024x1x0x1 | 2120.8 | 1069.8 | 1.983 |
| v2e_gemm_f32/3456x4096x4096x1x0x1 | 14294.2 | 7329.7 | 1.950 |
| v2e_gemm_f32/4096x4096x2048x0x0x1 | 8096.6 | 4175.5 | 1.939 |
| v2e_gemm_f32/256x512x1024x1x0x1 | 65.6 | 40.8 | 1.608 |
| v2e_gemm_f32/5120x4096x4096x1x0x1 | 16850.2 | 10971.3 | 1.536 |
| v2e_gemm_f32/2048x2048x2048x0x0x1 | 1709.9 | 1185.8 | 1.442 |
| v2e_gemm_f32/1024x1024x2048x1x0x1 | 454.6 | 322.1 | 1.411 |
| v2e_gemm_f32/1024x1024x1024x0x0x0 | 233.5 | 171.2 | 1.364 |
| v2e_gemm_f32/1024x1024x1024x0x1x1 | 236.7 | 168.5 | 1.405 |
| v2e_gemm_f32/1024x1024x4096x0x1x1 | 860.6 | 597.3 | 1.441 |
| v2e_grouped_f32/16x1024x512x512x1x1x0 | 933.4 | 608.7 | 1.533 |
| v2e_grouped_f32/8x512x1024x1024x1x1x0 | 771.6 | 500.3 | 1.542 |

Geomean over the 13 normal workloads 1.62×, every one faster. XLA's TF32x3 is still about 1.5× slower than CUTLASS
example 27 on the large shapes. Not applicable without a program
change: it changes what the program asks for (diagnosis §3).

## No existing option: r04-g1, r04-g4

- **r04-g1 (int8):** the option that turned dot strength reduction off is gone (`xla.proto` reserves
  `xla_gpu_enable_dot_strength_reduction`), and the s32 dot would then go to the loop emitter; no option folds
  converts into dots. A pass (candidate c1).
- **r04-g4 (grouped GEMMs):** no option fuses independent dots into one kernel. Concurrent execution of the per-group
  kernels (command-buffer scheduling, extra compute streams) does not reduce the kernel count, and this harness, which
  sums per-kernel times under `ncu`, cannot measure overlap.
