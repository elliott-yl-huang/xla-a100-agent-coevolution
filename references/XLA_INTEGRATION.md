# XLA integration map and verified entry points

XLA v1 is `openxla/xla@97b8433b3ed82b78b742f751d2c7f510e5d78d25` (2026-11-17), the commit that jax and jaxlib 0.12.1 pin. Everything below marked **(source)** was read in that commit's tree; **(A100)** was observed on a Lonestar6 A100 node; anything else must be checked on the built binary before it is relied on. Trust the pinned source and the pinned binary's `--help` more than tutorials.

## 1. Mental model

XLA compiles one StableHLO module per program (source: `docs/gpu_architecture.md`):

| Phase | What happens | Where in the source | How to see it |
|---|---|---|---|
| P0 Frontend | PyTorch module → torchax → jax → **StableHLO**. Fixed for the whole experiment; never patched | `tools/harness/export.py`, `tools/models.py` | `artifacts/mlir/<family>/<shape>/w.mlir` |
| P1 HLO import | StableHLO → HLO | `xla/hlo/translate` | dump `*.before_optimizations.txt` |
| P2 HLO optimization | Simplification, canonicalization of dot and convolution, layout assignment, rewrites of scan, sort, top-k, softmax | `xla/service/gpu/gpu_compiler.cc`, `xla/backends/gpu/transforms/` | `xla_dump_hlo_pass_re=.*` writes the module after every pass |
| P3 Fusion | Which instructions become one kernel: `priority_fusion`, `gemm_fusion`, `multi_output_fusion`, `copy_fusion`; the cost models that decide | `xla/backends/gpu/transforms/priority_fusion.cc`, `gemm_fusion.cc`; `xla/service/gpu/model/` | fusion instructions and their `kind=` in the optimized HLO |
| P4 Backend and configuration | For each GEMM, convolution and tunable fusion: library call (cuBLAS, cuBLASLt, cuDNN) or generated kernel (Triton, native emitter), and its tile configuration. Decided by **compile-time autotuning** | `xla/backends/autotuner/`, `xla/backends/gpu/autotuner/` (`triton/default_configs/a100.txtpb`, `triton/dot_search_space.cc`), `xla/backends/gpu/transforms/config_assigner_pass.cc` | `backend_config={...}` and `custom_call_target=` in the optimized HLO; `xla_dump_autotune_logs_to` |
| P5 Code generation | Native emitters and the Triton emitter → LLVM IR → PTX | `xla/backends/gpu/codegen/` (`emitters/`, `triton/`, `fusion_emitter.cc`), `xla/service/gpu/nvptx_compiler.cc` | dump `*.ptx`; `xla_gpu_dump_llvmir` |
| P6 Runtime | Thunk sequence, buffer assignment, command buffers (CUDA graphs), kernel launches | `xla/backends/gpu/runtime/` | dump `*thunk_sequence*`, `*buffer-assignment*` |

Two invariants from the source documentation:
- **A fusion is always compiled to exactly one GPU kernel.** A workload's kernel count is its number of fusions plus the kernels its library calls launch.
- **Library calls preclude fusion.** A `dot` that goes to cuBLAS is one black-box kernel; the same `dot` inside a Triton fusion can absorb its neighbours.

So an XLA gap is usually one of: a missed fusion (P3), a library call where a fused kernel would win or the reverse (P4), a tile configuration the search space lacks (P4), a missing rewrite (P2: for example top-k, scan, attention), or weak generated code for a fusion kind (P5).

## 2. The frontend (fixed)

- torchax decides how each torch op becomes jax ops. XLA has **no attention op**: attention reaches XLA as dots, softmax pieces and elementwise ops. Whether XLA re-fuses them is a compiler question (P3), not a frontend setting.
- **One import rule** (`tools/harness/export.py`, `SDPAReference`): the fp16 attention families that the workload table marks `keep_sdpa` (fam11, fam09) are exported as the contract's own reference composition: `(q / sqrt(D)) @ k^T` in fp16, softmax in f32, weights rounded to fp16, `@ v` in fp16.
  - Why: torchax lowers `F.scaled_dot_product_attention` as `(q @ k^T) * scale`, which rounds the fp16 logits twice. The contract's bound is 2 × the error of the reference composition, so the twice-rounded form has little room left, and whether it passes hangs on rounding order, not on the compiler. Measured on `fam11/3x8x233x233x128`: 1.117 × the bound with XLA v1 on the A100 (2026-11-24), 0.45 × with the same module on XLA's CPU backend, and 1.117 × again on the CPU backend when the twice-rounded logits are followed by an f32 softmax. The reference composition gives 0.41 to 0.70 × on five shapes of fam11 and fam09 on the CPU backend.
  - That the A100's value equals the CPU's f32-softmax value suggests that XLA's GPU code keeps f32 intermediates inside the fused fp16 softmax. This is a guess from two numbers, not something read in the generated code.
  - The IREE part has the matching rule for its own frontend (the contract's `import_rule`), and the contract's fam16 and fam20 modules are written out op by op in the same way.
  - A difference that already exists in the StableHLO comes from the frontend. Record it; do not propose a compiler change for it.
- **Precision:** the export sets `jax_default_matmul_precision` to `highest`, so every dot and convolution in the module carries precision `HIGHEST`. With jax's default (`DEFAULT`), XLA runs f32 GEMMs on TF32 tensor cores on Ampere: on the A100 an f32 GEMM then missed its f32-accuracy contract (relative error 2.9e-4 against a tolerance of 1e-4, 2026-11-24). `torch.matmul` does not use TF32 unless asked to, and the contracts say f32 accuracy, so `HIGHEST` is the faithful translation. It is part of the fixed frontend (`tools/harness/common.py` → `FRONTEND`). The tag `FRONTEND_TAG` names the whole frontend definition, these settings and the import rule, and is in the path of every exported module. Confirmed for the experiment on 2026-11-25 (`config/experiment.json` → `frontend.status`). Not yet checked: whether `HIGHEST` changes XLA's choices for 16-bit-float dots.
- `jax_enable_x64` is on in export and at run time, so 64-bit contract types survive. jax's `top_k` returns int32 indices; the runner widens integer outputs to the contract's integer type and records that it did.
- Module weights become function arguments (jax pytree order), then the inputs.
- Pinned versions are in `config/experiment.json` → `frontend`. torchax 0.0.13 does not import with torch 2.14.1; the pinned dev build does. All 22 workload families of the IREE part and KernelBench level-3 ResNet18, ResNet101 and DeepNarrowMLP were exported and passed their float64 oracle through XLA's CPU backend on 2026-11-24.

## 3. Sides: how one XLA build is selected

The compiler and the runtime both live in the **PJRT GPU plugin**, `//xla/pjrt/c:pjrt_c_api_gpu_plugin.so` (source: `xla/pjrt/c/BUILD`). The jax wheel `jax-cuda12-pjrt` ships that library as `jax_plugins/xla_cuda12/xla_cuda_plugin.so`.

- A **side** is a snapshot directory with `lib/xla_cuda_plugin.so` (`tools/snapshot_build.py`).
- `tools/harness/xla_side.py` replaces the library path that the installed `jax_plugins.xla_cuda12` would load (`_get_library_path`, checked to exist) before any backend starts. jax's own plugin setup then runs unchanged: it loads the NVIDIA libraries from the venv's `nvidia-*-cu12` wheels and registers the plugin as `cuda`.
- jax reports the backend's platform as `gpu` and its version as `cuda 12090` (A100); the runner checks both.
- XLA looks for CUDA's `libdevice` and `ptxas` relative to the plugin file. A snapshot is not inside the venv, so the runner sets `xla_gpu_cuda_data_dir` to the venv's `nvidia/cuda_nvcc` for every side; without it, any module that needs libdevice fails to compile with `libdevice not found` (A100).
- The stock jax, jaxlib and Python stay the same for every side; only the plugin changes. The PJRT C API must match, which holds for patches on the pinned commit.
- Per-compile options go through `CompileOptions.env_option_overrides`, a list of `(DebugOptions field, value)`. `XLA_FLAGS` is cleared by the harness so that nothing reaches XLA unrecorded.
- A program is compiled once and serialized (`client.serialize_executable` → `m.xla`); checks and timings load it with `deserialize_executable`. That is XLA's ahead-of-time path (source: `docs/gpu_aot.md`): the artifact embeds the thunk sequence with each kernel's compiled binary.

## 4. Building XLA from source (needed for any patch)

```bash
# on a compute node, inside XLA's build container; never on a login node
export USE_BAZEL_VERSION=$(cat .bazelversion)              # 8.8.2
bazelisk build <xla_v1.bazel_flags of config/experiment.json> \
    //xla/pjrt/c:pjrt_c_api_gpu_plugin.so \
    //xla/tools:hlo-opt //xla/tools/multihost_hlo_runner:hlo_runner_main //xla/tools:run_hlo_module
```

- **The flags** are `--config=pjrt_x86_release --config=cuda_clang --config=cuda_libraries_from_stubs`, hermetic CUDA 12.9.1, cuDNN 9.10.2, NVSHMEM 3.3.9, NCCL 2.30.7, compute capability `sm_80` and `--copt=--no-cuda-version-check`. They live in one place, `config/experiment.json` → `xla_v1.bazel_flags`; every version and every candidate is built with exactly these.
- **Why not XLA's own `--config=pjrt_x86_cuda12_release`:** it compiles XLA's CUDA sources (sort, top-k and checking kernels) with nvcc 12.9, which cannot parse the hermetic toolchain's libc++ 22 headers. The build fails there after everything else has compiled (Lonestar6 job 3613009). The jax 0.12.1 release builds its cuda12 plugin with clang for the same reason (its `.bazelrc`: "Use Clang for CUDA 12 builds since CUDA 12 nvcc does not support libc++"), with the versions above. The flags here are those choices written with XLA's config names.
- The host compiler, the sysroot (glibc 2.27) and CUDA are hermetic (`USE_HERMETIC_CC_TOOLCHAIN=1`): Bazel downloads them, and no system compiler or CUDA is used. The hermetic clang 22 itself needs glibc ≥ 2.34 to run, which is why the build runs in XLA's build container on Lonestar6 (`references/TACC.md`).
- `tacc/build_xla.slurm` runs this on a CPU node and snapshots the result. No GPU is needed to build.
- **v1 for gate comparisons is this source build at the v1 commit**, so that v1 and every candidate share one toolchain. The stock wheel's plugin is the same commit built by the jax release process; use it to validate the environment and to cross-check that the source build generates the same kernels.
- Tests: `bazel test <the same flags> <target>`; GPU tests need a GPU node. Useful targets (source): `//xla/backends/gpu/transforms:priority_fusion_test`, `:gemm_fusion_test`, `//xla/backends/gpu/autotuner/triton:dot_search_space_test`, `:triton_configs_test`. New pass tests embed HLO as `R"hlo(...)hlo"` strings (source: `xla/AGENTS.md`).
- **Follow `xla/AGENTS.md` in the XLA tree when writing a patch**: C++17 only, `absl::Status` and `TF_RET_CHECK`, `xla::Decision` instead of bool decisions, deterministic iteration, `xla_cc_test` / `xla_test` targets, the Apache header, and the GPU AOT compatibility rules for anything that changes `GpuExecutableProto`, thunks or runtime-read `DebugOptions`.

## 5. Tools of a snapshot (source: `docs/tools.md`)

| Tool | Use |
|---|---|
| `bin/hlo-opt` | Compile an HLO or StableHLO file up to a stage, or run named passes. `--list-stages`, `--list-passes`, `--stage=hlo\|hlo-backend\|llvm-before-optimizations\|llvm\|ptx\|buffer-assignment`, `--passes=a,b` |
| `bin/hlo_runner_main` | Replay a dumped HLO module on the GPU (`--compile_only`, `--num_repeats`) |
| `bin/run_hlo_module` | Run an HLO module and compare with the interpreter (`--platform=CUDA --reference_platform=Interpreter`) |

**Deviceless compilation for the A100** needs no GPU: `hlo-opt --platform=CUDA --stage=ptx --xla_gpu_target_config_filename=xla/backends/gpu/target_config/specs/a100_pcie_80.txtpb <file>` (specs for `a100_sxm_40` and `a100_pcie_80` exist; pick the node's variant). Autotuning cannot run without a device: add `--xla_gpu_autotune_level=0` or load a cache. This is for inspection; every measured program comes from the live device.

## 6. Dump and inspection options (source: `xla/xla.proto`)

Pass them as `NAME=VALUE` in `--exp-flags`, or directly to `xla_side.py compile --flag`.

| Option | Effect |
|---|---|
| `xla_dump_to=DIR`, `xla_dump_hlo_as_text=true` | Always set by the harness: the module before optimization, before configuration assignment and after optimization (`*.sm_8.0_gpu_after_optimizations.txt`), buffer assignment, the thunk sequence, the device description XLA saw (`gpu_target_config.pbtxt`) and this compile's autotune results (A100) |
| `xla_dump_emitter_re=ptx` | Always set by the harness: the PTX of every generated kernel. XLA dumps an emitter's output only when this expression matches its name (source: `gpu_compiler.cc`); `llvm` adds the LLVM IR |
| `xla_dump_hlo_pass_re=.*` | The module after every pass: use it to find the **first pass where XLA's decision diverges** |
| `xla_gpu_dump_llvmir=true` | LLVM IR before and after optimization |
| `xla_dump_autotune_logs_to=FILE` | What the autotuner tried and measured |
| `xla_dump_isolated_hlos_pre_and_post_config_assignment=true` | Each tunable instruction as its own module |
| `xla_gpu_dump_cost_model_top_k_candidates_to=FILE` | The cost model's ranking of Triton configurations |

## 7. Existing knobs (try these before proposing a patch)

A gap that one of these closes is a **tuning opportunity**, not a compiler change.

| Knob | What it changes |
|---|---|
| `xla_gpu_autotune_level=0..4` | 0 turns compile-time autotuning off (first valid configuration); default 4 |
| `xla_gpu_enable_triton_gemm`, `xla_gpu_cublas_fallback`, `xla_gpu_triton_gemm_any` | Whether GEMMs may become Triton fusions, and whether cuBLAS may win |
| `xla_autotuner_preferred_backend` | Prefer one autotuner backend |
| `xla_gpu_override_triton_config`, `xla_gpu_override_triton_configs_file` | One Triton configuration, or a list replacing the default search space (`block_m`, `block_n`, `block_k`, `split_k`, `num_stages`, `num_warps`, `num_ctas`) |
| `xla_gpu_exhaustive_tiling_search` | Search the whole tiling space |
| `xla_gpu_gemm_rewrite_size_threshold` | Size below which a dot is not rewritten |
| `xla_gpu_experimental_all_fusions_with_triton`, `xla_gpu_experimental_enable_fusion_autotuner` | Triton for non-GEMM fusions; autotune native against Triton |
| `xla_disable_hlo_passes=a,b`, `xla_enable_hlo_passes_only=a,b` | Switch individual HLO passes |
| `xla_gpu_exclude_nondeterministic_ops` | Deterministic lowerings only |

## 8. Autotuning and reproducibility (source: `docs/determinism.md`, `docs/persisted_autotuning.md`)

- XLA times candidate kernels on the GPU while compiling (3 timed runs each, L2 flushed, by default), so two compiles of one module can choose different kernels.
- `xla_autotune_cache_dir=DIR` keeps one file per tuned instruction, `DIR/<device fingerprint>/<HLO fingerprint>.pb` (source: `xla/backends/autotuner/directory_store.cc`). `xla_autotune_cache_mode` selects update, read-only or write-only; `xla_fail_on_autotune_cache_miss` forbids live tuning. (The older `xla_gpu_per_fusion_autotune_cache_dir`, `xla_gpu_load_autotune_results_from` and `xla_gpu_dump_autotune_results_to` are deprecated aliases in this commit.)
- What decides a cache hit (source: `tiered_cache.cc`, `autotuner_cache_interface.cc` at the pinned commit):
  - the device fingerprint (compute capability, core count, clock rate, memory bandwidth, L2 size) and the HLO fingerprint of the instruction must match;
  - the entry's chosen backend must still report the version stored with it: the Triton version constant for the Triton backends, the CUDA runtime version for cuBLASLt, the cuDNN version for cuDNN (`xla_autotune_cache_require_strict_codegen_match`, default false, would require all backends to match);
  - **compile flags are not part of the key** (the source says so in a TODO), so a compile with other flags accepts the same entries. The harness never seeds an experiment side for this reason.
- XLA does not check the cache against its own code version: "XLA version checks must be done by the user" (`docs/persisted_autotuning.md`). A patched compiler therefore accepts v_r's entries for every instruction it fingerprints the same. The harness keeps one cache per compile and passes a copy only from one side to the next (`MEASUREMENT.md` §9).

## 9. Places where a reusable rule can live (smallest first)

| Rung | Mechanism in XLA | Example location |
|---|---|---|
| L0 per-workload tuning (not evolution) | A flag or an override file for one module | §7 |
| L1 target-gated policy or table | Default Triton configurations per GPU; search-space bounds; fusion and rewrite thresholds; cost-model constants | `autotuner/triton/default_configs/a100.txtpb`, `dot_search_space.cc`, `service/gpu/model/` |
| L2 analysis or verifier | Fusibility predicates, Triton support checks, autotuner correctness checks | `service/gpu/gpu_fusible.cc`, `codegen/triton/support.cc` |
| L3 pass or pipeline change | A new or changed HLO rewrite, or its place in the pipeline | `backends/gpu/transforms/`, `service/gpu/gpu_compiler.cc` |
| L4 emitter or fusion-kind extension | Support for another op in the Triton or native emitter; a new tunable backend | `backends/gpu/codegen/`, `backends/gpu/autotuner/` |
| L5 new HLO opcode or custom-call kernel | Needs `/xla-ir-review` and evidence of reuse; changes serialized protos, so the AOT compatibility rules apply | `xla/hlo/ir/`, `gpu_executable.proto` |

**Warning:** a row added to a GPU's configuration table that only helps the shapes it was found on is per-workload tuning. A rule must say why the configuration is chosen and must hold on shapes it never saw.

## 10. Attribution rules

- Record the **first pass** whose output diverges from what the expert mechanism needs, not the last place the difference is visible. A difference in PTX was usually decided in P3 or P4.
- If the kernel count differs from the expert's, inspect fusion (P3) before code generation.
- If the fusions match but a library call was chosen, inspect the autotuner's log (P4) before blaming the emitter.
- If the optimized HLO and the PTX match but the time differs, suspect measurement noise, launch configuration or input layout.
- The stock wheel cannot validate a C++ patch; only a rebuilt plugin can.
