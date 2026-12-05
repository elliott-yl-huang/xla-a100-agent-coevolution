# r04 tuning opportunities (existing options; recorded, not patched)

All on v4 (`f3d13caa018f`), training workloads, base clock, cold. Ratio = v4 time / time with the option. Each option side is one fresh compile. Records: `inspect/experiments/<name>/`, job 3626753.

| ID | Option (v4 `xla/xla.proto`) | Family | Effect | Verdict |
|---|---|---|---|---|
| T1 | `xla_gpu_experimental_enable_horizontal_fusion=true` | fam14 | 1.077 (1928x728, 7 → 6 kernels); 1.131 (528x2000, reduced protocol, 4 → 3 kernels); program unchanged at 2120x1000 and 752x400 | **Small positive.** Experimental option; it merges independent small-grid kernels up to 108 blocks in total (`horizontal_fusion.h`), so it cannot give one grouped launch. Useful to a user who cannot change the program; it does not close r04-g2 (1.43 to 2.85). |
| T2 | `xla_gpu_enable_triton_gemm=false` | fam04 | 1.270 (1775x4322x952: cuBLAS SIMT 1478.8 µs against Triton SIMT 1878.7); 0.995 (3277x181x51); 1.000 (43x2549x28); **0.699** (949x25x227: 2 kernels instead of 1) | **Negative as a global option.** It helps only the large shape and costs 1.43 x on a small one. The large-shape result does show that v4's autotuner picked a SIMT kernel 1.27 x slower than cuBLAS's; why is not established (F5 in job 3628949 dumps the autotuner's log). |
| — | `xla_gpu_experimental_use_ragged_dot_fusion=true` (with a ragged-dot program) | fam14 | Program identical to the ragged dot without the option on all 4 shapes | **No effect on sm_80.** The cuDNN grouped-GEMM graph was built and dumped but not used. |

No option maps an f32 HIGHEST dot to a tensor-core algorithm, and none rewrites per-group dots into one grouped GEMM. Both gaps go to compiler changes (`strategies.md`).

**Addendum (job 3628949, 2026-12-01).** T2's large-shape gain is not specific to cuBLAS. Another fresh compile of the unchanged module (F5) picked a different Triton FMA tile that runs in the same 1479 µs. The 1.27 x is the spread of v4's autotuning at that shape (`diagnosis.md` §7). The verdict is unchanged: negative as a global option.
