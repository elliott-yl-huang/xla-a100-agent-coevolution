# Round r03 (run v2): tuning opportunities (existing options; recorded, not patched)

Existing XLA options tried on the training workloads with the exp side of `tools/run_workload.py` (option names
checked in `xla/xla.proto` of the pinned commit). A tuning opportunity is an option that closes most of a gap on the
training shapes; it is per-module configuration, not compiler evolution (`config/experiment.json` →
`tuning_opportunities`: "record only, no patch").

| Gap | Option (xla.proto field) | Workloads | Effect | Verdict |
|---|---|---|---|---|
| r03-g1 (3-D 16-bit conv layout) | `xla_gpu_force_conv_nhwc=true` (146) | v2d_fprop3d_f16f32, v2d_ssr_fprop3d_f16 (normal and scaled) | 1.511x (185.1 -> 122.5 us, 7 -> 2 kernels) and 1.515x (112.6 -> 74.3 us, 7 -> 3); oracle passes on all four (node step 150cz) | **tuning opportunity** for modules whose convolutions are all 16-bit. The option turns every convolution of a module channels-last, f32 included, where it loses (next row); the compiler change that makes the same choice for the 16-bit 3-D class only is candidate c1 |
| r03-g1 counterexamples | same | v2d_fprop3d_f32 (3), v2d_fprop2d_f16 | f32 3-D: 0.911x, 0.998x, 0.920x (4 -> 2, 45 -> 45, 4 -> 3 kernels); 2-D f16: program identical | the option hurts f32 3-D forward convolutions: not to be set for mixed modules |
| f16 -> f32 convert, ssr prologue | `xla_gpu_experimental_enable_conv_fusion=true` (455) | v2d_ssr_fprop2d_f16 (2), v2d_ssr_fprop3d_f16, v2c_ssr_wgrad2d_f16 (2), v2d_fprop2d_f16f32 (2) | every program changes and passes; 0.998-1.000x with the same kernel counts, and 0.925x on the f16->f32 bias-ReLU workload (2 -> 1 kernels, slower) | none |
| r03-o1 (one grouped shape) | none | v2d_group2d_f16/32x28x28x256x512x3x3x1x1x2 | XLA's autotune log (`xla_dump_autotune_logs_to`, 576; node step 152x): cuDNN offers no direct engine for per-group 128 -> 256; every configuration gathers and scatters per group; the fastest is already chosen | none: no option or autotuning setting reaches the expert |
| r03-g2 (f32 HIGHEST on CUDA cores) | none | v2d_fprop2d_f32 | no option allows tensor-core arithmetic for a HIGHEST convolution (the precision is read from the module; `xla/backends/gpu/autotuner/cudnn.cc:335`); 1xTF32 would not pass the oracle anyway (the TF32 units K0741 and K0751 fail at 1.16-1.48 x the bound) | none |
