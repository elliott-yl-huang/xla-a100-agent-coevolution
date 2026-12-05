# c1, G6 hardware safety: PTX of the generated kernel (S6, before the freeze)

Source: deviceless compile of three prefill training modules with snapshot r01-c1 (hlo-opt --stage ptx, autotune
level 0, device description `rounds/r01/inspect/a100_gpu_target_config.pbtxt`): `deviceless_attempt1/c1_*_ptx.ptx.txt`
(job 3616101). Counts are static instruction counts in the PTX text.

| module | kernel | .reqntid | mma.sync | ldmatrix | cp.async (cg) | commit/wait group | bar.sync | ex2.approx | tanh.approx |
|---|---|---|---|---|---|---|---|---|---|
| f16 4x32x8x2048x64 causal GQA | fused_attention | 128,1,1 | 128 | 48 | 24 | 8 | 6 | 68 | 0 |
| bf16 2x32x8x2048x128 causal GQA | fused_attention | 128,1,1 | 256 | 96 | 32 | 6 | 10 | 68 | 0 |
| f16 4x32x8x2048x96 causal softcap | fused_attention | 128,1,1 | 256 | 96 | 32 | 6 | 10 | 68 | 64 |

Reading:
- one kernel per attention; 4 warps (128 threads) as configured;
- tensor-core MMAs (`mma.sync`, m16n8k16) fed by `ldmatrix` from shared memory;
- K/V tiles staged by `cp.async` with commit/wait groups (the Triton software pipeline) and `bar.sync` barriers between
  the completion of a stage's copies and its `ldmatrix` reads;
- the softmax exponent by `ex2.approx` (the Triton lowering of `math.exp`); `tanh.approx` only where the softcap tanh
  is 16-bit;
- the kernel text writes no shared memory itself: staging buffers and their barriers come from the Triton pipeliner.

Work per thread: the f32 accumulator [128, Dp] over 128 threads = 64 (Dp 64) or 128 (Dp 128) values per thread; the
score tile [128, 64] = 64 values per thread, as the Triton MMA layout assigns them.

Race and memory checks on the A100: compute-sanitizer racecheck and memcheck (fused-attention kernels only) in node
step `083_r01_c1_s6_check` (results in `logs/*.sanitizer_*.log`).
