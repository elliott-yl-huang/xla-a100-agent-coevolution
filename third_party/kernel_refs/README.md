# Expert kernel sources for the A100

The clones in this folder are pinned to the commits in `../SOURCES.lock.json`, the same commits the IREE part of the project uses. They are shallow clones of upstream, unmodified.

| Directory | Upstream | Pinned commit | Licence | What is in it for the A100 |
|---|---|---|---|---|
| `cutlass` | NVIDIA/cutlass | `e13f5cd4142c` | BSD-3-Clause | 1,660 kernel units written for sm_80: unit-test configurations that instantiate a kernel with `cutlass::arch::Sm80` (`test/unit/**/*sm80*`), and the Ampere example programs (`examples/*ampere*` and others that use `Sm80`) |
| `flash-attention` | Dao-AILab/flash-attention | `cc7b69d4b671` | BSD-3-Clause | 236 instantiation files named `*_sm80.cu`: FlashAttention-2 forward, backward and split-KV (`csrc/flash_attn/src`), and the sm80 instantiations of `hopper/instantiations` |
| `KernelBench` | ScalingIntelligence/KernelBench | `423217d9fda9` | MIT | Problem definitions, not kernels: the model suite uses level 3 problems 1–50 (ResNet18 is problem 9) |

`../../inputs/expert_corpus_a100/` holds the inventory of these sources and the 1,000-unit corpus drawn from it; `../../docs/A100_EXPERT_CORPUS.md` explains both.

## Sources the IREE part considered that are not here

The IREE part pinned eight more repositories. None contributes to the A100 corpus, for these reasons (from its inventory at the same commits, `results/sm120_cuda_corpus/` on its `archive/1117-snapshot` branch):

| Source | Why not |
|---|---|
| FlashInfer | Its library kernels are generic CUDA, not written for sm_80. Of its 2,348 CAKE-generated JIT modules, 4 list an sm_80 target (experimental NVFP4 modules); the rest target sm_90a, sm_100 and later |
| TensorRT-LLM | Kernel sources are generic or written for sm_100; its prebuilt binaries are for other GPUs (one of 10,698 is for sm_80) |
| DeepGEMM, Alpha-MoE | Hopper and Blackwell (WGMMA, tcgen05): they do not run on sm_80 |
| TileLang, Helion, cuTile | DSLs: allowed as experts only by a written amendment in the IREE part; not tuned for sm_80 |
| FlashKDA | Never used by the IREE part either |

A generic kernel can still be fast on an A100. The rule that excludes it is the group's decision of 2026-11-24: an expert must be written or tuned for the target GPU. If that rule is relaxed, rescan with `tools/corpus/inventory_sm80.py` after adding the clone.

## Rules

- **Read-only and untrusted:** never edit inside these trees; keep scripts and builds outside them; run any Python that reads them with `python -I`.
- **The inventory executes nothing:** `tools/corpus/inventory_sm80.py` reads the sources as text.
- **Record the commit in every contract and note.** Cite file and line at that commit.
- **Licences:** check each repository's licence file before redistributing its source.
- On the cluster the clones live at `expert_sources_readonly` of `config/environment.json` (`tacc/setup_env.sh` fetches them there); this folder is the local copy for reading.
