# r03-c1: consumers of a `__cudnn$fmhaSoftmax` call created after layout assignment (read at v3 = aea7e3a)

The pass produces an existing custom call. XLA already compiles and runs it from a frontend that emits it: experiment X1 ran it end to end on all 5 training workloads through the same v3 snapshot. So every consumer below is exercised by X1. What is new is only **where** the call appears: after layout assignment, and possibly with non-descending operand layouts or prepended unit dims.

**Read at v3:**

| Consumer | Location | What it requires | How the pass meets it |
|---|---|---|---|
| Kind and target helpers | `cublas_cudnn.cc:144-153` (`IsFwdCustomCallTofMHA`), `cublas_cudnn.h:221-222` | the target string | uses `kCudnnfMHASoftmaxCallTarget` |
| Instruction naming | `cublas_cudnn.cc:312-317` (`SetFMHAInstructionName`) | none | called on the new call, as frontends' calls are named |
| Graph builder | `cudnn_custom_call_compiler.cc:106-207` | 3 operands, a 2-tuple result (o, workspace); q, k and v descriptors from bmm1/bmm2 dims and each operand's layout; o from tuple index 0 | 3 operands, tuple (o, u8[0]); dimension numbers taken from the two dots, shifted for prepended unit dims |
| cuDNN graph | `cuda_dnn.cc:4045-4296` | equal I/O types; 4-D q, k, v and o; strides from layouts; `attn_scale`; plan by heuristics | rule 3 (types); unit dims make every tensor 4-D; layouts are the post-layout ones; the probe builds this exact graph (design §4) |
| Workspace | `cudnn_custom_call_compiler.cc` (`AddWorkspace`) | last tuple element is u8[N] | u8[0]; the compiler sets N |
| Compile-time support | `cudnn_support_utils.cc:239-267` (`ResolveCudnnSupport`) | a stream executor, or deviceless with cuDNN ≥ 9.8 | the probe calls the same compiler, so it resolves the same way |
| Thunk | `thunk_emitter.cc:483-485, 1205-1225` (`EmitCuDnn`), `cudnn_thunk.cc:52-62, 112-121` | fingerprint of the backend config; zeroes the outputs | nothing to add; the zeroing is a measurement caveat (design §9) |
| Layout assignment | `layout_assignment.cc` (no fMHA rule at v3) | none | the call is created after it; only bitcasts that keep the physical order are added |
| Pipeline placement | `nvptx_compiler.cc:296-322` | the pre_pipeline runs before `GpuCompiler::OptimizeHloPostLayoutAssignment` | added there, under the binary-library condition of `CudnnNormRewriter` |

**Not read line by line; covered by X1 end to end:**

| Consumer | Why X1 covers it | Residual difference |
|---|---|---|
| Post-layout fusion passes (Triton softmax rewriter, GEMM fusion, priority fusion, multi-output fusion) | a cuDNN custom call is not a fusion candidate; X1's program kept the call unfused | none |
| Layout normalization and the layout-sensitive algebraic simplifier | X1's call went through them | X1's operands had descending layouts. A non-descending k may get a copy here, which T3 would show as an extra kernel |
| Scheduler and latency estimate | X1 scheduled the call | none |
| Buffer assignment | X1: 60 MiB total at S = 2048, no S × S buffer | none |
| Executable serialization (`CuDnnThunk` in the thunk proto) | X1 serialized `m.xla` and loaded it for every check and timing | none |
| Autotuner | the call is not autotuned; X1's compile tuned only the q-scale fusion | the folded scale removes that fusion |
| hlo-opt pass registry | not registered; hlo-opt runs the full pipeline, so T2's deviceless check exercises the pass | `--passes=cudnn-flash-attention-rewriter` alone is not available |

**No other construct changes.** The HLO verifier, the fusibility predicates, the Triton support checks, the cost models and the autotuner fingerprint see an existing custom call, and no new opcode, fusion kind, attribute or proto field.
