# Round r03 tuning opportunities (fam11)

| Id | Knob | Effect on the 4 timed training shapes, v3 / exp (S = 2463, 233, 2048, 2871) | Verdict |
|---|---|---|---|
| T1 | `xla_gpu_fusion_autotune_top_k_configs=8` (default 1; `xla/xla.proto`, verified for r01 at the same proto) | 0.994, 1.048, 1.257, 1.110; geomean 1.10 | **Helps where the softmax kernel is large.** All of it is in the softmax kernel (2048: 549.1 → 322.6 µs; 2871: 5316.6 → 3885.6 µs); at 2463 the cost model's tile already was the best of the eight. The same option on fam20 in r01 gave 1.03 to 1.27 (r01 T1). Recorded, not patched; the user decided on 2026-11-26 not to promote it. |

Experiment `X3_topk8` (job 3621871, `inspect/experiments/X3_topk8/`). The exp compile is not seeded with v3's autotune cache, so the GEMM kernels it chose (2048: GEMM o went to cuBLAS, 214.0 → 208.4 µs) are autotuner choices, not effects of the option.

No existing option sends the attention subgraph to a fused kernel: `xla_gpu_enable_cudnn_fmha` is reserved (removed) in the pinned `xla/xla.proto:2114`, and no Triton option fuses a dot with a reduction and a second dot. Gap r03-g1 therefore has no tuning route.

Negative, recorded so it is not tried again: none among the options (X2 is an edited module, not a knob; `diagnosis.md` §4).
