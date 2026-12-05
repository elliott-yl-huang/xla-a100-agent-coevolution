# From downloaded kernels to target-specific workload contracts

*A case study on the RTX 5060 Ti (sm_120), written so the Triton and XLA parts of the project can repeat it on their own GPUs.*

The 1117 framework needs, for every operator family, **an expert kernel and the compiler's own output for the same workload, both running correctly on one target GPU, and both timed by one method**. This document explains how we built that from code found online:
- CUDA libraries such as CUTLASS, FlashInfer, FlashAttention, TensorRT-LLM and DeepGEMM;
- the CAKE-generated kernels inside FlashInfer;
- KernelBench's problem definitions.

**Where the details live.** The steps below summarize two studies:
- the sm_120 runnability check (`results/sm120_cuda_corpus/`, 2026-11-22);
- the expert pairing study (`results/expert_pairing_sm120/`, 2026-11-23, Phases 0–2).

Their plans, ledgers, scripts and raw logs will be pushed to a separate archive branch after Phase 2 ends. They are **not on `main`**, because `main` is what agent sessions clone, and the full family list would reveal which families are held out (§11).

---

## 0. The end product

For each operator family you produce a **pairing**:

```
family ──> workload contract (semantics, dtypes, shapes, inputs, oracle, tolerance)
             ├── expert side:   an inspectable expert kernel, built for YOUR GPU, passing the oracle
             ├── compiler side: the same workload compiled by YOUR compiler at v1, passing the oracle
             ├── references:    vendor library / generic framework kernels (timing only)
             └── timings:       both sides + references, one protocol, per shape
```

**A family is paired when all five gates G1–G5 (§7) pass on at least 3 shapes.** The table of pairings is what the agent later reads as expert evidence. The agent never searches for kernels itself.

## 1. The pipeline at a glance

| Step | Question | Output |
|---|---|---|
| 1. Collect sources | Which code and problem definitions exist? | Pinned, read-only clones |
| 2. Static inventory | Which kernels *could* run on my GPU? | Per-kernel class: native / portable / blocked, with reason |
| 3. Runnability sampling | Do the predicted-runnable classes really build and run correctly? | Pass or fail per sample, plus negative controls |
| 4. Families and experts | Which operator families do we pair, and with which kernel? | A desk list of families and expert candidates, written before any run |
| 5. Contracts | What exactly is the workload? | One contract per family, frozen before its first run |
| 6. Shapes | Which sizes, and are they unseen? | 3–5 shapes per family, with exclusion and memory checks |
| 7. Gates | Does each side build, run and pass the oracle? | G1–G5 results per family and shape |
| 8. Timing and labels | How fast is each side, and where is the headroom? | Ratios and outcome labels per family |
| 9. Hand-over | What does the agent get? | A training-only pairing table, with the held-out split kept outside |

Steps 1–3 are about the **GPU**. Steps 4–9 are about **pairing with your compiler**.

---

## 2. Step 1: collect sources

We cloned these at pinned commits, depth 1, and treated them as read-only, untrusted code: (all are Git submodules under `third_party/kernel_refs/`, pinned to those commits; its `README.md` lists the commits and how to fetch them)

| Source | Role |
|---|---|
| KernelBench | Problem definitions: PyTorch reference modules and size ranges (level 1: 100 single operators, level 2: 100 fusions, level 3: 50 networks) |
| CUTLASS | Template GEMM, conv and attention examples; unit-test configurations |
| FlashInfer | Attention, norms, activations, GEMM, top-k, plus about 7,600 CAKE-generated `.cu`/`.cuh` files (CAKE's PRs are merged there) |
| FlashAttention | FA2 forward, backward and split-KV (CUDA C++); FA3 (Hopper) |
| TensorRT-LLM | `cpp/tensorrt_llm/kernels`, sparse checkout. Its prebuilt cubins are Git LFS pointers and were not used |
| DeepGEMM, Alpha-MoE | GEMM and MoE kernels, mostly Hopper and Blackwell datacenter parts |
| TileLang, Helion, cuTile | DSL kernels. Allowed as experts only through a written amendment (§5) |

**Lessons:**
- **Two different things come from these repos:**
  - *problem definitions*: semantics, shapes and dtypes, mainly from KernelBench and the libraries' own tests;
  - *expert implementations*.
  You need both.
- **Record the commit of every clone.** Every contract cites file and line at that commit.
- **Licences differ** (MIT, Apache-2.0, BSD-style). Check them before redistributing any source.

## 3. Step 2: static inventory for the target architecture

**Classify every kernel unit by the instructions and build settings it needs,** before building anything:

| Class | Meaning on sm_120 |
|---|---|
| `sm120-native` | Written for sm_12x, for example FP4/FP8 block-scaled MMA (`OMMA`/`QMMA`) or TMA |
| `portable: warp MMA` | Ampere-style `mma.sync`, `ldmatrix`, `cp.async`, which runs on sm_120 |
| `portable: CUDA cores` | No tensor-core instructions |
| `blocked: sm90a` | WGMMA or other Hopper-only features |
| `blocked: sm100` | tcgen05, TMEM, UMMA (datacenter Blackwell) |
| Host or build rejects the arch | For example a library that sends arch ≥ 90 to its Hopper path, or builds `code=sm_80` only |
| Prebuilt binary for another GPU | Cannot load |

**What we found on sm_120.** These are upper bounds; units differ by source, so do not add them up:

| Source | Predicted runnable / total units | Of which sm120-native |
|---|---|---|
| CUTLASS | 3,507 / 5,959 | 113 |
| FlashInfer | 2,117 / 5,187 | 221 |
| FlashAttention | 152 / 603 | 0 |
| TensorRT-LLM | 305 / 425 kernel defs (+ 10,698 cubins, all unusable) | 13 |
| DeepGEMM | 3 / 27 | 0 |
| Alpha-MoE | 0 / 1 | 0 |

**Corrections that only building revealed:**
- **FlashInfer's CAKE kernels.** Only 72 of 2,348 CAKE JIT modules list an sm_12x target; the rest list sm_100a/103a/107a/110a or sm_90a. Source that *could* run is not built for this GPU by the shipped package.
- **FlashInfer library kernels.** The JIT builds them for the GPU present (`compute_120f`). The count stays an upper bound, because Python-side capability gates are invisible to a source scan.
- **TensorRT-LLM.** A whole file was classed as blocked only because of a host constant's name; it compiles for sm_120 with the project's own flags.

**Lesson:** static counts are a map, not a result. Most of the runnable code is *generic or tuned for another GPU*, not written for yours.

**On your GPU:**

| GPU | What changes |
|---|---|
| H100 (sm_90a) | WGMMA kernels (FA3, DeepGEMM sm90, CUTLASS Hopper) become eligible. tcgen05/TMEM stays blocked |
| A100 (sm_80) | WGMMA and FP8 tensor-core paths are blocked; FP8 MMA needs sm_89 or newer |

Redo the classification against your exact target.

## 4. Step 3: runnability sampling, with negative controls

**Sampling rule:** samples are chosen for coverage of every predicted-runnable class and every source, not at random.

**A sample passes when all of these hold:**
- it compiles for the exact target **without any source change**;
- it runs;
- it matches a reference that is not the kernel itself: the library's own test, or a float64 PyTorch computation.

**Negative controls.** Add kernels predicted to be blocked; they must fail as predicted. That checks your classifier.

**Result on sm_120:**
- 19 of 19 samples passed, across 5 sources:
  - CUTLASS FP4 and FP8 block-scaled GEMMs (sm120-native);
  - CUTLASS Ampere GEMMs;
  - FA2 forward, backward and split-KV decode;
  - FlashInfer RMSNorm, decode and prefill;
  - two CAKE kernels;
  - several TensorRT-LLM kernels;
  - a DeepGEMM layout kernel.
- 3 of 3 negative controls failed as predicted: CUTLASS Hopper, DeepGEMM sm90 GEMM, Alpha-MoE, all because of WGMMA.

**Read it correctly:**
- 19/19 shows that every predicted-runnable class contains kernels that work. It is not a pass rate for the whole population.
- "Runs correctly" is not "runs well". Kernels tuned for other GPUs ran correctly, but their speed on this GPU is a separate question (§9).

## 5. Step 4: operator families and expert candidates

### 5.1 What counts as a family

**Definition:** a family is one operator semantics plus one input-precision class (16-bit float, f32, FP8, integer).

**Not separate families:** f16 vs bf16, layouts and transposes, shapes, epilogue variants such as bias or activation.

**Separate families:**
- attention prefill, decode and backward: different contracts and different schedules;
- per-tensor vs block-scaled FP8 GEMM: different scale semantics.

**Three lists, never pooled into one headline:**

| List | Content |
|---|---|
| **B (base)** | Single operators. The headline count is paired B families |
| **F (fusion)** | A composition of B operators that a library ships as one kernel |
| **G (capability gap)** | The hardware path exists on the GPU, but the compiler's target has no matching intrinsic, for example FP4 block-scaled MMA on IREE's sm_120 target. Only the compiler's compile result is recorded |

**Excluded on purpose:** multi-GPU communication, KV-cache paging, speculative-decoding bookkeeping, MoE routing bookkeeping, random sampling, and debug kernels. These are serving or runtime operators with no meaningful compiler workload.

**Our desk list:**
- 23 B, 4 F and 5 G candidates, written before any run;
- each row has the PyTorch workload (usually a KernelBench level 1 problem), the expert candidates with their static class, and the main risk.

### 5.2 Choosing the expert

**Order of preference:**
1. the kernel the library itself dispatches on the target;
2. a kernel that uses **the instruction surface your compiler's target uses**. For IREE's sm_120 target that is `mma.sync`, `ldmatrix`, `cp.async`, plus F16/BF16/FP8 MMA and WMMA;
3. anything else that passes G1 and G2.

**Rules:**
- **Never a paired reference:** a kernel classed as blocked on your GPU. It may be read as a structure note only.
- **Record `tuned_for` before the first run:** `sm_120 family`, `other: <arch>` or `generic`. Most experts were tuned for sm_80, sm_90/100 or nothing in particular. They show what is *possible*, not what is optimal on sm_120.
- **Provenance labels:**
  - `library`;
  - `CAKE-generated`, which counts as an expert;
  - `harness-instantiated`: a template configuration we instantiated through public template parameters, as the library's own tests do.
- **DSL kernels** (TileLang, Triton, Helion, cuTile) are allowed only through a written amendment, labeled by provenance.
- **Stop at the first candidate that passes G1 and G2.** Build a second candidate only when the first fails G1 or G2, and only after recording an amendment. Do not build every candidate just to pick the fastest.

### 5.3 Fast references (timing only, never inspected)

The expert you can read is often not the fastest code on the GPU. So every family also gets black-box references, each of which must pass the oracle:
- **Vendor libraries:**
  - cuBLAS/cuBLASLt (`torch.matmul`, `torch.bmm`);
  - cuDNN convolution;
  - every PyTorch SDPA backend that runs on the GPU;
  - `torch._scaled_mm` for FP8.

  Record the library versions and the torch backend flags. For f32 contracts, turn off TF32 for both matmul and cuDNN; torch enables cuDNN TF32 by default.
- **torch-generic:** torch's own CUDA kernel, labeled as not tuned for the GPU.
- **A bandwidth bound:** t_bw = minimal bytes / measured DRAM bandwidth. Reported only. It is *not* a floor at L2-sized working sets, and never used as the fastest reference.

## 6. Step 5: one contract per family

**Every contract is written and frozen before that family's first run.** The ledger gets a `contract_frozen` record with its sha256. Both sides get the same contract and the same input files.

### 6.1 Contract fields, using the RMSNorm family as the example

```json
{
  "name": "RMSNorm",
  "workload": "LLM RMSNorm over the last dim, with weight (size range from KernelBench level 1 #36)",
  "experts": [
    {"source": "FlashInfer@94666bab", "path": "include/flashinfer/norm.cuh (CUDA C++ path: FLASHINFER_USE_CUDA_NORM=1)",
     "static_class": "portable: CUDA cores", "tuned_for": "generic", "provenance": "library"},
    {"source": "TensorRT-LLM@b86c541b", "path": "cpp/tensorrt_llm/kernels/rmsnormKernels.cu (generalRmsNorm)",
     "static_class": "portable: CUDA cores", "tuned_for": "generic", "provenance": "library"}
  ],
  "fast_reference": {"kind": "torch-generic", "call": "torch.nn.functional.rms_norm", "bandwidth_bound": true},
  "contract": {
    "semantics": "y = (x.float() * rsqrt(mean(x.float()**2, -1) + eps) * w.float()).to(bf16)  (FlashInfer tests/utils/test_norm.py:47)",
    "dtype": "bf16 inputs and output, fp32 compute", "eps": 1e-06,
    "inputs": {"x": "[T, H] bf16", "w": "[H] bf16"}, "outputs": {"y": "[T, H] bf16"},
    "oracle": "the same formula in float64 from the bf16 inputs, no final rounding",
    "tolerance": {"rule": "library", "source": "FlashInfer test_norm.py: rtol = atol = 1e-2 for bf16",
                  "check": "|out - ref| <= atol + rtol*|ref| elementwise; all finite"},
    "size_range": {"H": "log-uniform integer in [128, 16384]", "T": "log-uniform integer in [1, floor(2**26 / H)]"},
    "shapes": {"library": "from FlashInfer test_norm.py batch x hidden lists, largest pair the exclusion check keeps",
               "random": "2 draws from size_range, seed 20261123",
               "boundary": "1 draw with H odd (not a multiple of 8, the bf16 vector width)"},
    "kinds": {"normal": "x, w ~ N(0, 1)", "scaled": "x ~ N(0, 1) * 300, on the library shape"},
    "bytes_min": "(2*T*H + H) * 2"
  }
}
```

### 6.2 Rules behind the fields

- **Semantics** cite the library's own reference, by file and line.
- **The oracle is float64 PyTorch** of the same formula on the same inputs. It is never either side's output.
- **Tolerance, in this order:**
  1. the library's own test tolerance for this operator;
  2. otherwise, for 16-bit outputs, max abs error ≤ 2 × (torch same-dtype error vs float64) + 1e-5;
  3. f32 outputs: relative Frobenius error ≤ 1e-4;
  4. integer outputs: exact, or within 1 unit of round-to-nearest.

  Outputs must also be finite.
- **Input kinds:** `normal(0, 1)`, plus one **scaled** kind (×100 or more) to stress numerics.
- **Shape restrictions of the expert.** A shape that the expert refuses, for example through CUTLASS `can_implement` alignment rules, fails G2 for the expert at that shape. If the contract says so, shapes are generated inside the restriction.
- **Template libraries are instantiated at the contract's precision.** A CUTLASS example that accumulates in f16 is re-instantiated with an f32 accumulator to match an "f32 accumulate" contract. Its tile configuration stays the example's. This is a configuration through public template parameters, not a source edit.

## 7. Step 6: shapes, with data hygiene

**Per family, 3 to 5 shapes:**
- one from the expert library's own tests or benchmarks;
- one or more drawn with a fixed seed from the size range of the matching KernelBench level 1 problem. The KernelBench default shapes are not used;
- one **boundary** shape, not a multiple of the expert's tile or vector width, when the expert allows one.

**Exclusion:**
- No shape may equal any shape found in earlier project results, sealed or not.
- The generator scans those files and prints **only the number** of shapes excluded, never which.
- If all library shapes are excluded, a random draw replaces them, and that is recorded.

**Memory estimates, made before any run:**
- the host peak of the float64 oracle;
- the device bytes.

On our machine the limits are 8 GiB each (48 GB host, 16 GB card). A case over a limit is dropped at generation time, with the reason recorded. Attention oracles run one (batch, head) at a time, in query blocks of ≤ 1024 rows, and attention sizes are capped (B·H·Sq·Sk ≤ 2³⁰; 2²⁸ for backward).

**Dry run.** Run one family end to end with a separate seed, to find harness bugs. It is labeled `dry` and does not count. Ours found four harness bugs.

**Every measured shape counts as seen.** Later rounds may train on these shapes, but held-out and evaluation sets need new ones.

## 8. Step 7: the gates

A family stops at its first failed gate.

| Gate | Pass condition |
|---|---|
| G1 | The expert builds for the exact target, with no source change. At most 2 build attempts that are not harness mistakes |
| G2 | The expert passes the oracle on every contract shape it accepts, and accepts at least 3 shapes |
| G3 | The compiler at v1 imports and compiles the same workload for the target |
| G4 | The compiler's output passes the same oracle on the same shapes |
| G5 | Both sides are timed under one protocol (§9) |

**Outcome types:**
- An observed failure, such as a wrong result, is `REJECT`.
- An unverified gate, such as a timeout, is `NEEDS_EVIDENCE`.
- **A mistake in your own harness is not a gate failure.** Record it (`harness_fix` in the ledger), keep the first attempt's files, and redo the step.

**The compiler side for IREE, which you replace with your stack's path:**
- **Import:** PyTorch module → `torch.export` → `run_decompositions` → IREE's `FxImporter`. Then `iree-compile --iree-hal-target-device=cuda --iree-cuda-target=sm_120`. Any extra flag is checked with `--help` and recorded.
- **Keep fused ops intact when the compiler has them.** By default `torch.export` decomposes SDPA into a float32 math graph, and IREE then compiles 4 dispatches and never sees an attention op. Removing SDPA from the decomposition table lets IREE use its own fused attention (1 dispatch).
- **Backward passes cannot be exported through autograd.** The attention backward was written as an explicit op-by-op composition, with its formula in the contract.
- **Hand-written IR as a fallback.** A hand-written `linalg` module is allowed where export cannot express the contract, for example FP8 matmul. It is labeled `handwritten-linalg` and checked by the same oracle.
- **Native layouts.** Each side receives inputs in its native layout (for example FA2 takes [B, S, H, D], while SDPA and IREE take [B, H, S, D]). Conversion happens outside the timed range.

**Capability gaps show up at G3 and G4.**
- FP8 block-scaled GEMM does not compile on IREE v1: a `builtin.unrealized_conversion_cast vector<4xi8> → vector<4xf8E4M3FN>` remains at LLVM translation.
- Such families are recorded as **capability-gap evidence**, in their own column, not as pairings. For the compiler-evolution project they are valuable: a patch that makes them work is a legitimate improvement (the capability path of the merge gate).

**Resource limits for pathological compiler output.**
- IREE lowered `torch.topk` to a full row sort, and one call ran for many minutes.
- The plan gained a wall-time limit for one compiler run (1800 s, otherwise `NEEDS_EVIDENCE`) and a rule that a shape is timed only if one compiler call takes ≤ 60 s.
- Such rules must be **outcome-independent:** written before any result under them, applied to every family, and only able to turn a gate into `NEEDS_EVIDENCE`, never into a pass.

## 9. Step 8: timing and outcome labels

**Tool:** `ncu --metrics gpu__time_duration.sum`. Workload time = the sum of the GPU kernels launched by one call.

**Cold (primary):** `--cache-control all --clock-control none` flushes all caches before every kernel.

**Warm (secondary):** `--cache-control none`. Measured when either side launches more than one kernel per call, or when the data is ≤ 32 MiB (our L2 size). Cold penalizes multi-kernel workloads; warm can overstate performance.

**Reference sides:**
- 3 warm-up calls outside, then 10 calls inside, an NVTX range named `timed`;
- ncu profiles only that range (`--nvtx --nvtx-include "timed/"`);
- references that launch kernels from another thread (torch SDPA backward uses autograd's thread) need `--profile-from-start off` plus `cudaProfilerStart/Stop`.

**Compiler side:**
- `iree-benchmark-module`, with ncu `--launch-skip (setup + 3k) --launch-count 10k`;
- **k, the kernels per call,** comes from two runs with 1 and 2 iterations: k = L2 − L1, setup = L1 − k.

**ABBA over several sides:**
- half A = compiler, expert configs, vendor, torch; half B = the reverse;
- each half is its own process;
- the median over both halves is the point estimate;
- a gap must hold in **both** halves.

**GPU idle check** before each timing step: utilization ≤ 10%, otherwise wait and recheck.

**Expert configuration sweep:**
- configurations the library exposes (API options such as FA2 `num_splits`, or CUTLASS template configurations) are run as separate sides;
- at most 16 per family, each passing the oracle;
- record both the shipped default and the best.

**Ratios, per shape:**
- **t_fast** = the fastest reference that passed the oracle: the best expert configuration, the vendor reference, or torch-generic;
- **r_fast** = t_compiler / t_fast, the headroom;
- **r_expert** = t_compiler / t_expert_best.

**The expert is weak at a shape** when t_expert_best > 1.25 × t_fast. In a family with no vendor reference, at ≥ 64 MiB of data, it is also weak when t_bw / t_expert_best < 0.5.

**Outcome per family**, from cold times:

| Outcome | Condition | Meaning for the agent |
|---|---|---|
| `gap, readable` | r_fast ≥ 1.25 at a shape, both halves agree, expert not weak there | Training material: the gap is real and the expert's source shows a way to close it |
| `gap, unreadable` | The gap exists, but only a black-box reference is fast there | No mechanism claim possible; CAKE's "frontier" case |
| `parity` | 0.8 < r_fast < 1.25 | Regression check |
| `IREE fastest` | r_fast ≤ 0.8 | Regression check |
| `IREE beats expert` (flag) | r_expert ≤ 0.8 | This expert gives no performance evidence here |

If a label would change under warm times, the family is marked `label depends on cache state`.

**Labels rank where to look next. They are hypotheses, not diagnoses, and not merge evidence.** A label rests on a few shapes and one run per side; read the per-shape ratios, not only geomeans.

## 10. Step 9: hand-over to the agent

**Outputs of the pairing study:**
- `contracts.json`;
- the append-only `ledger.jsonl`;
- raw logs per family;
- per-family summaries;
- `PAIRING_TABLE.md` and `pairing_table.json`.

**Held-out split, drawn before the results are read:**
- stratified by coarse operator category;
- one family per category;
- about 15–20% of the B and F families;
- fixed seed;
- a replacement rule for drawn families that fail on compiler v1.

The split file lives outside every repository the agent can read.

**The agent's input** is `inputs/pairing_table.json` with **training families only**. The agent session uses it directly and does not redo the pairing.

## 11. Pitfalls we hit, and what to do

| # | Pitfall | Fix |
|---|---|---|
| 1 | nvcc 13's `-arch=sm_120a` also embeds generic `compute_120` PTX; arch-specific PTX then fails in ptxas | Use explicit `-gencode` (TensorRT-LLM's own `arch=compute_120f,code=sm_120f`) |
| 2 | FlashInfer's `FLASHINFER_JIT_VERBOSE=1` also turns on debug builds (`-O0 --device-debug`): registers doubled and 1,024-thread launches failed | Never use it for measurement builds |
| 3 | FlashInfer's default RMSNorm is a CuTe DSL kernel when `nvidia-cutlass-dsl` is installed | `FLASHINFER_USE_CUDA_NORM=1` for the CUDA C++ path |
| 4 | Most FlashInfer CAKE modules are not built for consumer GPUs | Check each module's build list before planning on it |
| 5 | DeepGEMM headers fail in a host compile | Compile device-only (`--cubin`), as its JIT does |
| 6 | TensorRT-LLM's prebuilt cubins are LFS pointers, built for other GPUs | Build from source with the project's own arch flags |
| 7 | torch SDPA backward launches on the autograd thread, so the NVTX range captured 0 kernels | `cudaProfilerStart/Stop` with `--profile-from-start off`; redo every affected side |
| 8 | `torch.export` decomposes fused ops (SDPA) by default | Remove them from the decomposition table when the compiler has a fused path |
| 9 | torch enables cuDNN TF32 by default | Disable it for f32 contracts |
| 10 | A library example's numerics may not match the contract (f16 accumulation) | Instantiate the template at the contract's precision |
| 11 | Library alignment preconditions refuse some shapes | Record the refusal as G2 at that shape; generate inside the precondition when the contract says so |
| 12 | Generic framework references may launch more kernels than expected (`F.rms_norm` launches 2) | Count kernels per call on every side |
| 13 | A kernel tuned for another GPU may embed its occupancy assumptions (`__launch_bounds__(512, 4)` assumes 2,048 threads/SM; sm_120 has 1,536) | Record `tuned_for`; correctness can hold while the tuning does not |
| 14 | Two parallel CUDA builds (18 `cicc` processes at 3–4 GB each) exhausted a 48 GB host and crashed WSL twice | One build at a time in a memory-capped scope, `MAX_JOBS` ≤ 4, `NVCC_THREADS=1`, no `setsid` or `nohup` |
| 15 | The cap wrapper's busy check (`pgrep -f`) matched its own command line | `pgrep -x` on exact process names |
| 16 | The bandwidth bound was beaten by up to 1.5× on L2-sized data | Never treat t_bw as a floor |

## 12. Infrastructure rules we kept

- **One heavy step at a time, in a capped scope:**
  - `systemd-run --user --scope -p MemoryMax=<cap> -p MemorySwapMax=2G`;
  - 28G for builds and JITs, 16G for compile, oracle and timing;
  - check MemAvailable, swap, and that no compiler processes are running before each scope.
- **Downloaded code is untrusted:**
  - build in copies, never edit the clones;
  - run any Python that reads them with `-I`;
  - keep your scripts outside their trees.
- **Append-only ledger:**
  - every step is a record with command, exit code, memory cap and peak;
  - never replace a measurement;
  - a harness mistake gets a record, and the old files are moved aside, not deleted.
- **Plan first, amend in writing.** The plan was written before any run. Every later change is a numbered amendment that says why, and states that it does not depend on any outcome.

## 13. Checklist for the Triton and XLA parts

1. **Pin the target:** GPU, driver, CUDA, profiler version, and your compiler's v1 commit and build.
2. **Collect sources** at pinned commits. Treat them as read-only and untrusted.
3. **Make a static inventory for your arch** (§3). On H100, Hopper kernels become eligible; on A100, Hopper and FP8 paths are blocked. Correct the counts with build evidence.
4. **Run runnability sampling** with negative controls (§4).
5. **Write the desk list:** B, F and G families, expert candidates with `tuned_for`, and fast references. Write it before running anything.
6. **Freeze one contract per family:** semantics with source citations, oracle, tolerance, size range, shapes rule, input kinds (§6).
7. **Build the shape generator** with exclusion and memory estimates; do a dry run (§7).
8. **Define your compiler side.** Decide what v1 means for your stack and how a PyTorch workload reaches it:
   - XLA: for example through JAX or PyTorch/XLA to HLO;
   - Triton: decide what plays the role of "compiler output" versus "expert kernel", since Triton is both a DSL and a compiler.

   Then run G1–G5 per family, with the ledger (§8).
9. **Time everything under one protocol:** cold and warm rules, ABBA over all sides, kernel counts (§9). Re-derive the 32 MiB warm threshold from your GPU's L2 size: A100 40 MB, H100 50 MB.
10. **Label the outcomes, draw the held-out split before reading results,** and hand the agent a training-only pairing table (§10).

## 14. Status of the sm_120 study (2026-11-23)

- **Phase 0, harness and dry run:** done.
- **Phase 1, the families whose expert was already sampled:** done.
- **Phase 2, the remaining B and F families:** running.
- **Phase 3, compile-only check of the G families:** not started.

The full desk list, contracts, per-family results and attrition tables will be published on the pairing-study archive branch, not on `main` (§0).
