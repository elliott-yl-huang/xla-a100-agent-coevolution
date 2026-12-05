# v2f_sparse_s8s32 (and the 2:4 sparse families): inspection notes (round r05, training data only)

Contract: `[M, N, K, ta, tb, tc]`, `D = A B + C` with s8 A, B and s32 C, D, where A has the 2:4 pattern (at most two
nonzeros in every group of four along K) and is passed **dense**; an expert compresses A into values and metadata in setup
(untimed, as a pruned weight is compressed once). Training shapes (normal): `[512, 512, 1024, 1, 0, 1]` (1.23, parity)
and `[512, 8192, 4096, 1, 0, 1]` (1.42, gap, readable).

## Experts (CUTLASS e13f5cd; untrusted, read-only)

- `E_cutlass15_visitor` (`examples/15_ampere_sparse_tensorop_gemm/ampere_sparse_tensorop_gemm_with_visitor.cu`):
  `GemmSparseUniversal`-style sparse GEMM with an epilogue visitor tree (bias applied in the epilogue, `:122-145`),
  threadblock 128x128x128, warp 64x64x128, `mma.sp` 16x8x64 on sparse tensor cores (`:80-84`), `OpMultiplyAddSaturate`
  (`:97`), 3 stages (`:100`), A row-major, B column-major (`:70-71`), s32 accumulation and output (`:62-66`).
- `E_K0340` (unit test, `GemmSparseUniversal`, threadblock 32x128x128): passes, slower (286.7 us at the large shape).

## XLA v4 (pairing session, ncu, base clocks, cold medians)

| Shape | XLA | E_cutlass15_visitor | E_K0340 | V_torch_int_mm |
|---|---|---|---|---|
| 512x8192x4096 | 186.7 us, one Triton GEMM fusion (dense s8 x s8 -> s32, IMMA since v4, C added in the epilogue) | 131.1 us | 286.7 us | 1102 us |

**Mechanism difference.** The expert skips the zero half of A on sparse tensor cores (`mma.sp`, at most 2x the dense
peak) from a compressed operand; XLA multiplies the dense A. XLA already runs the dense int8 GEMM on IMMA within 1.42x of
the sparse kernel.

**Not addressable by a compiler rule.** The sparsity is a property of the data, not of the program: nothing in the HLO says
that A has the 2:4 pattern, and XLA at e605e44 has no sparse dot (no `SparsityDescriptor` in `xla/xla_data.proto` or the HLO
instruction classes). A program would have to state the compressed operand and its metadata, which the frontend cannot
express. The same holds for v2f_sparse_f16 (torch's semi-structured cuSPARSELt kernel 1.37x faster than XLA; CUTLASS
K0410 weak), v2f_sparse_f16f32 (1.18-1.19, parity) and v2f_sparse_f32 (parity).
