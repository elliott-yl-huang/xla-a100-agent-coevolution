# Round r02 (run v2): tuning opportunities (existing options; recorded, not patched)

Existing XLA options tried on the training workloads with the exp side of `tools/run_workload.py` (option names checked
in `xla/xla.proto` of the pinned commit). A tuning opportunity is an option that closes most of a gap on the training
shapes; it is per-module configuration, not compiler evolution (`config/experiment.json` → `tuning_opportunities`:
"record only, no patch").

| Gap | Option (xla.proto field) | Workloads | Effect | Verdict |
|---|---|---|---|---|
| r02-g2 (3-D f16 conv layout) | `xla_gpu_force_conv_nhwc=true` (146) | v2c_dgrad3d_f16f32, v2c_wgrad3d_f16f32 (normal and scaled) | 1.523x (195.5 -> 128.4 us, 7 -> 2 kernels) and 1.399x (327.0 -> 233.7 us, 8 -> 3 kernels); oracle passes on all four (steps 120, 123) | **tuning opportunity** for these modules. The option flips every convolution of a module to NHWC (f32 included), so it is a per-module setting; the compiler change that makes the same choice by default for the 16-bit 3-D class only is candidate r02-c1 (gap r02-g2) |
| r02-g2 counterexamples | same | v2c_dgrad3d_f32 (2), v2c_wgrad3d_f32 (2), v2c_dgrad2d_f32, v2c_dgrad2d_f16 | f32 3-D: same kernels, 0.991-0.998x; 2-D f16: program identical (already NHWC) | the option does not help f32: the policy stays 16-bit only |
| r02-g3 (f16→f32 convert pass) | `xla_gpu_experimental_enable_conv_fusion=true` (455) | v2c_dgrad2d_f16f32 ×4, dgrad3d_f16f32, wgrad2d_f16f32 | every program changes and passes; kernel counts unchanged (the convert stays a separate kernel); 0.906-1.002x v1 (step 123; diagnosis section 3.1) | none: no gain |
| r02-g1 (attention backward) | none | — | No option fuses the backward or skips masked tiles: `xla_gpu_experimental_disable_triton_fused_attention` (r01's option) only turns the forward fusion off; GEMM-backend and tiling options (`xla_gpu_enable_triton_gemm`, `xla_gpu_cublas_fallback`, Triton configuration overrides) act on the GEMMs only, which take 40–66% of XLA's time; the non-GEMM [S, S] passes alone exceed the experts' whole time on 6 of 19 shapes and reach at least 75% of it on 5 more (diagnosis §1), so no GEMM option can close the gap there. Not measured further. | none |
| r02-g4 (G4 failure) | `xla_gpu_enable_triton_gemm=false` (188) | v2b_bwd_f16/2x16x16x2048x192x0x0/normal | unchanged (1.2929 × the bound): the failure is the frontend's scale constant, not the GEMM backend | none (frontend) |
