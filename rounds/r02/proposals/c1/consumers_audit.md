# r02-c1: consumers of a convolution's operand precision and of its layout (read at v2 = 5ece36e)

| Site | What it does with precision or layout | After c1 |
|---|---|---|
| `xla/backends/gpu/transforms/conv_rewriter.cc:120-200` | copies `precision_config` into the `__cudnn$conv*` custom call | carries `HIGH` |
| `conv_kind_assignment.cc:162-211`, `conv_fusion_rewriter.cc:311` (experimental, off by default) | copy or swap the precision | carry `HIGH` |
| `xla/backends/gpu/autotuner/cudnn.cc:335-337` | `allow_tf32 = all operand precisions ≤ HIGH` → `EngineOptions` | **TF32 algorithms are offered** (the intended effect) |
| `xla/stream_executor/cuda/cuda_dnn.cc:967-982, 1370, 5425, 5758` | gates tensor-op math on `engine_options.allow_tf32 && tsl::tensor_float_32_execution_enabled()` | unchanged; the global TF32 switch still wins |
| `gpu_conv_runner.cc`, `backends/gpu/runtime/convolution_thunk.cc` | no reads of precision; run the chosen algorithm | unchanged |
| `cudnn_pad_for_convolutions.cc`, `cudnn_support_utils.cc` | no reads of precision | unchanged |
| `layout_assignment.cc:137-175` (`HeuristicLayoutAssignment`) | NHWC for int8, f8, f16 and bf16 on Volta+; F32 NCHW below Hopper; Hopper+ NHWC | **adds:** F32 2-D, Ampere+, TF32 permitted and exact → NHWC |
| Autotune cache key (HLO text of the custom call) | includes the precision and layouts | new keys only for matched convolutions |

**Not read and not changed:** the ROCm and oneAPI branches, which the pass does not run on (NVPTX only); `GpuAlgebraicSimplifier` in convolution canonicalization mode, which does not inspect precision. The unit tests and the gate's identity checks on all non-matching workloads cover them.
