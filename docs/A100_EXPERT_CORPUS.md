# The A100 expert corpus: 1,000 kernels written for sm_80

*How the XLA part chose its expert kernels, what the corpus contains, and what it does not show.*

The group decided on 2026-11-24 that each stack uses only expert kernels written or tuned for its own GPU. For this part that is the NVIDIA A100, compute capability 8.0 (`sm_80`, Ampere). This document follows steps 1 to 4 of `KERNEL_CORPUS_TO_WORKLOAD_CONTRACTS.md` for that target.

## 1. Result in short

| | |
|---|---|
| Sources scanned | CUTLASS `e13f5cd4` and FlashAttention `cc7b69d4`, the commits the IREE part pinned |
| Kernel units found | 6,597 (CUTLASS 6,050; FlashAttention 547) |
| Written for sm_80 | **1,896** (CUTLASS 1,660; FlashAttention 236) |
| Whole kernels among them (the pool) | 1,656, in 67 operator-and-precision families |
| Corpus | **1,000 units**, 10 batches of 96 to 107 units, each family in exactly one batch |
| Units whose workload already has a contract in the harness | 179, in 9 contract families |

Files: `inputs/expert_corpus_a100/inventory/units.jsonl` (every unit, every class), `corpus.json`, `families.json`, `batches.json`, `pool_summary.json`. The sources themselves are in `third_party/kernel_refs/`.

## 2. How a unit is counted

The unit is the IREE study's, so counts compare across the team:
- **CUTLASS:** one unit-test configuration (a `TEST` case, which instantiates one kernel configuration) or one example program;
- **FlashAttention:** one instantiation file (one head dimension, dtype and variant).

`tools/corpus/inventory_sm80.py` reads the source files as text. It imports, builds and runs nothing.

## 3. What "written for sm_80" means here

A unit is class `sm80-native` when its own source names the architecture. Each corpus unit records which of these applied (`sm80_evidence`):

| Evidence | Units in the corpus |
|---|---|
| `cutlass::arch::Sm80` is a template argument of the kernel the test or example instantiates | 870 |
| The FlashAttention instantiation file is named `*_sm80.cu` | 97 |
| `sm80` in the CUTLASS file name | 26 |
| Other mentions of Sm80 or Ampere in the unit's source or path | 7 |

The other classes of the inventory, none of which enters the corpus:

| Class | CUTLASS units | Meaning on an A100 |
|---|---|---|
| portable: CUDA cores or generic | 1,044 | Runs, but written for no GPU in particular |
| portable: older tensor-core path (sm_70/75) | 761 | Runs, written for Volta or Turing |
| blocked: sm_89 (FP8 tensor cores) | 123 | Does not run: FP8 MMA needs sm_89 |
| blocked: sm_90a | 746 | Does not run: WGMMA (Hopper) |
| blocked: sm_100 family, sm_12x | 1,716 | Does not run: Blackwell instructions |

FlashAttention: 310 units are Hopper-only and 1 is Blackwell-only.

## 4. From 1,896 units to 1,000

`tools/corpus/build_corpus.py`, seed 20261124, deterministic:

1. **Whole kernels only.** CUTLASS device kernels and example programs, and FlashAttention instantiations: 1,656 units. Warp-level, threadblock-level and CuTe component tests (240 units) stay in the inventory but are not kernels.
2. **Families.** One operator semantics plus one input-precision class, as in the IREE study: 67 families.
3. **Selection.** Every example program is kept (48). Each family contributes at most 32 units, taken so that distinct configurations (element types, tile shapes, stages) come first; the remainder up to 1,000 is filled one unit per family, largest families first.
4. **Batches.** Ten batches, a family never split across two, filled by rotating over operator categories so that each batch mixes them.

| Category | Families | Pool | Corpus |
|---|---|---|---|
| GEMM (16-bit float, f32, TF32, f64, integer, mixed precision) | 9 | 515 | 202 |
| BLAS-3 beyond GEMM (rank-k, rank-2k, triangular, symmetric) | 19 | 492 | 411 |
| Convolution (2-D and 3-D; forward, data gradient, weight gradient; grouped, depthwise) | 18 | 138 | 138 |
| Attention (forward, backward, split-KV decode) | 3 | 236 | 97 |
| Structured-sparse GEMM | 3 | 197 | 97 |
| Complex GEMM | 1 | 55 | 32 |
| Fusion examples (two-operator fusion, GEMM with softmax, GEMM-layernorm-GEMM, fused multi-head attention, operand-reduction fusion, …) | 14 | 23 | 23 |

## 5. Read this before using the corpus

- **1,000 units are not 1,000 optimization ideas.** Most units of a family differ only in tile shape, stage count or layout. They are the configurations NVIDIA's own tests exercise on Ampere. The distinct mechanisms number in the tens: multistage `cp.async` pipelines, `mma.sync` tile shapes per data type, split-K and stream-K, epilogue fusion, implicit-GEMM convolution iterators, online-softmax attention.
- **Relevance to ML workloads is uneven.** GEMM, convolution, attention and the fusion examples (460 units) are what PyTorch models produce. The 411 BLAS-3 units (rank-k updates, triangular and symmetric products) and the complex and sparse GEMMs are real Ampere kernels, but few models reach them through XLA. Expect the first group to carry the experiment.
- **"Written for sm_80" is not "fastest on an A100".** That is a measurement: gate G5 of the pairing (`references/EXPERT_EVIDENCE.md`). XLA v1 already sends many GEMMs to cuBLAS and convolutions to cuDNN, which are tuned for the A100 too; where it does, an open-source kernel may show no gap.
- **Labels are from file names and a text scan.** `operator` and `precision` are reliable for CUTLASS's systematic test names (`gemm_f16n_f16t_f32t_tensor_op_f32_sm80.cu`) and can be wrong for example programs. Confirm them when a contract is written.
- **Only 9 contract families exist so far** (179 units): fp16 GEMM, f32 GEMM, grouped GEMM, GEMM with softmax, conv2d forward, transposed conv2d, attention prefill, decode and backward. The other 56 corpus families need a workload contract before they can be paired (`inputs/pairing_table.json` → `contracts_to_write`).
- **Two sources only.** No other public source the IREE part collected has more than a handful of kernels written for sm_80 (`third_party/kernel_refs/README.md`).
- **Not done here:** CUTLASS's own library generator would list a second, larger set of sm_80 kernel instantiations that `cutlass_profiler` can run at any shape. Enumerating it means executing CUTLASS's Python, which was not done; the corpus rests on the text inventory alone.

## 6. Runnability sampling on the A100 (step 4 of the corpus document)

Run on a Lonestar6 `gpu-a100-small` node (A100-PCIE-40GB, driver 570.195.03, CUDA 12.8 `nvcc`). See `docs/XLA_PORT_NOTES.md` §5 for the list of samples, the negative controls and the job that produced them.

## 7. Regenerating

```bash
python3 -I tools/corpus/inventory_sm80.py third_party/kernel_refs inputs/expert_corpus_a100/inventory
python3 tools/corpus/build_corpus.py            # corpus.json, families.json, batches.json
python3 tools/corpus/make_round_inputs.py       # inputs/pairing_table.json (unpaired), inputs/batches.json
```

Regenerate only before round 1. After that the inputs are frozen (`references/PROTOCOL.md` §1).

## 8. Still to do before round 1

1. **Draw the hidden held-out families** (the user, outside this repository), then rerun `make_round_inputs.py` without them (`references/PROTOCOL.md` §2).
2. **Pair the round's families on the A100** (`tools/pair.py`), starting with the nine that have contracts.
3. **Write contracts for more corpus families**, most usefully integer GEMM, conv2d data and weight gradients and the fusion examples, following §6 of the corpus document.
