# fam17 Conv2d forward: expert mechanism (CUTLASS example 16, sm_80)

Source: CUTLASS@e13f5cd4, `examples/16_ampere_tensorop_conv2dfprop/ampere_tensorop_conv2dfprop.cu`. The source is untrusted and was only read. The pairing wrapper `inputs/expert_wrappers/fam17/cutlass_fam17.cu:11-18` instantiates the same configuration unchanged.

Corpus units: K0282 to K0286 and K0289 (families A26 and A29, batch b03). All are CUTLASS sm80 conv2d fprop.

| Aspect | Expert | Source lines |
|---|---|---|
| Data types | A and B fp16 (`half_t`); accumulator f32; output f32; epilogue f32 | 234-238 |
| Layout | NHWC activations, KRSC filter, NHWC output; no transpose anywhere | 240-242 |
| Instruction | tensor-core MMA (`OpClassTensorOp`, `Sm80`), instruction shape 16x8x16, i.e. `mma.sync.m16n8k16` with f16 inputs and f32 accumulation | 245-257 |
| Tiles | threadblock 128x128x64, warp 64x64x64 (4 warps) | 251-254 |
| Staging | 3 stages, a multistage `cp.async` global-to-shared pipeline | 263 |
| Algorithm | implicit GEMM, `kOptimized` iterator, unit stride; GEMM M = N·P·Q, N = K, K = C·R·S | 266 |
| Epilogue | `LinearCombination`: alpha·acc + beta·C, 128-bit vector stores | 273 |
| Alignment | requires C % 8 == 0 and K % 8 == 0 (8 fp16 = 128-bit loads); the contract's precondition | 345-348 |
| Launch | one kernel per call, identity swizzle, split-K 1 | 260, wrapper:5 |

**What the expert relies on.** It multiplies the fp16 operands as fp16 on tensor cores. The product of two fp16 values is exact in f32, and the accumulation runs in f32. That is exactly the contract's math: fp16 in, f32 accumulate, f32 out. The expert does no layout conversion and has no separate convert kernel.

**What varies across the corpus units.** Only the tile configuration of the sm80 tensor-op implicit GEMM. The data path never varies: fp16 operands on tensor cores, f32 accumulation, NHWC.
