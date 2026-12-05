# Expert wrappers

A wrapper turns one expert kernel into something the pairing harness can call with a workload
contract's tensors. These files come from the IREE part's expert pairing study, kept for the
families whose expert is **written for sm_80** (`cutlass::arch::Sm80`, or FlashAttention-2's
`_sm80` kernels); wrappers of experts tuned for other GPUs were removed (expert filter,
`config/experiment.json`).

| Family | Wrapper | Kernel it instantiates | Corpus units it stands for |
|---|---|---|---|
| fam01 | `fam01/cutlass_fam01.cu` | CUTLASS `GemmUniversal`, `Sm80` tensor-op 128x128x32 / 64x64x32 / 16x8x16, 4 stages; 4 configurations (stream-K, data-parallel, split-K 2 and 4) | gemm, 16-bit float; `examples/47_ampere_gemm_universal_streamk` |
| fam14 | `fam14/cutlass_fam14.cu` | CUTLASS `GemmGrouped`, `Sm80` | `examples/24_gemm_grouped` |
| fam16 | `fam16/cutlass_fam16.cu` | CUTLASS `GemmSoftmax`, `Sm80`, 3 stages | `examples/35_gemm_softmax` |
| fam17 | `fam17/cutlass_fam17.cu` | CUTLASS conv2d fprop, `Sm80` 128x128x64, 3 stages | conv2d forward, 16-bit float; `examples/16_ampere_tensorop_conv2dfprop` |
| fam19 | `fam19/cutlass_fam19.cu` | CUTLASS strided conv2d dgrad, `Sm80`, 3 stages | conv2d data gradient; `examples/34_transposed_conv2d` |
| fam20 (fam09 can be wired the same way) | none: `tools/harness/references.py` calls the library's own extension module, built by `build_fa2_sm80.sh` | FlashAttention-2, `flash_fwd_hdim128_fp16_sm80` and `flash_bwd_hdim128_fp16_sm80`, through the module's entry points `fwd` and `bwd` | attention backward (forward and backward inside the timed call, as the contract says) |
| fam11 | none: the same module as fam20 | FlashAttention-2, `flash_fwd_hdim128_fp16_sm80`, through the module's entry point `fwd` with `flash_attn_func`'s defaults (wired 2026-11-29 for round r03) | attention prefill forward |

**Building (gate G1).** `build_sm80.sh <family>` compiles a CUTLASS wrapper with `nvcc -arch=sm_80`,
out of tree, into `$EXPERT_BUILDS/cutlass_pairing/`. Set `EXPERT_SOURCES` (`expert_sources_readonly`)
and `EXPERT_BUILDS` (`expert_builds` of `config/environment.json`). Build inside a job.

**FlashAttention (gate G1 for the attention families).** `build_fa2_sm80.sh` compiles the library's own
extension module `flash_attn_2_cuda` for sm_80 only, out of tree, into `$EXPERT_BUILDS/flash_attn_sm80/`:
the 97 sources and the compiler flags are read from the library's `setup.py` as text, and that script is
never run. It needs CUTLASS at the commit FlashAttention pins as its submodule (`cutlass-fa2` in
`third_party/SOURCES.lock.json`; the submodule inside the clone stays empty) and a host compiler with
C++20. `tacc/build_expert_fa2.slurm` runs it on a CPU node. `fam*/attn.py` are the IREE study's drivers,
kept for reference: they show which library calls that study timed; the harness does not run them.

**Calling.** `tools/harness/references.py` holds each wrapper's calling convention and the
family's vendor references. fam01, fam11, fam16, fam17, fam19 and fam20 are wired; fam14 (grouped GEMM)
and fam09 are not yet.

The wrappers' comments still name the study they were written for (`expert_pairing_sm120`); the
kernels they instantiate are the Ampere ones named above, which is why they carry over unchanged.
A family whose expert unit has no wrapper needs one written the same way: instantiate the corpus
unit's configuration, read the contract's tensors, and state in a header comment which source
lines the configuration comes from.
