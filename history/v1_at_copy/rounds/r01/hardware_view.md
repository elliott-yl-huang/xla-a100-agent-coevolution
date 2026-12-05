# Round r01: the hardware view of the attention gap

The gate's timing says how long each kernel takes. This record says why, in terms of the A100: how many bytes cross the device memory (DRAM), how full each multiprocessor is, and what the warps wait for. It was made after the gate of candidate c1, at the user's request for strategies that name a hardware reason (ledger, `user_instruction` of 2026-11-26).

- **Source:** job 3615565 (`gpu-a100-small`, 44 minutes), `tacc/ncu_profile.py`. One call of 15 compiled programs under ncu's hardware sections, base clock, caches flushed before each kernel.
- **Files:** `inspect/hardware_profile/` holds ncu's raw and details pages per program as CSV, `profile.json`, and two tables read from the raw pages (`table.json`, `table_compute.json`). ncu's binary reports stay on the cluster.
- **These are not gate times.** The sections change how ncu runs a kernel. Speed-ups are quoted from the gate and from the cohort evaluation, never from this record.
- **Training shapes only:** S = 139, 571 and 2048 of the attention family (fam20). No evaluation shape was profiled.

Terms: the A100 has 108 streaming multiprocessors (SM). Each SM has 65,536 registers and room for 64 warps (a warp is 32 threads). A kernel runs as thread blocks; a Triton kernel maps one tile of its output to one block. Occupancy is how many warps an SM holds at once, and the registers a block needs decide how many blocks fit.

## 1. One call at S = 2048: where the time and the memory traffic go

| program | kernels | time of one call (µs) | DRAM traffic (GB) |
|---|---|---|---|
| XLA v1 | 7 | 2594.1 | 2.08 |
| v1 + measured tiles (B) | 7 | 2078.3 | 2.08 |
| candidate c1 (A) | 6 | 1985.5 | 1.89 |
| c1 + measured tiles (A+B) | 6 | 1894.8 | 1.89 |
| FlashAttention-2 (expert) | 4 | 1919.7 | 0.23 |

- **XLA moves 8.9 times the expert's bytes through DRAM** (2.08 GB against 0.23 GB). At the A100's peak bandwidth of 1.555 TB/s, 2.08 GB alone takes 1,339 µs: half of v1's call, and 70% of the expert's whole call.
- **Where XLA's 2.08 GB come from:** 0.99 GB in the two softmax kernels and 1.10 GB in the five GEMMs. Each S x S tensor (scores, probabilities and their two gradients) is 0.2 GB, is written once by one kernel and read again by the next.
- **The expert never writes an S x S tensor.** FlashAttention-2 keeps each tile of scores in registers and shared memory between the two matrix products that use it. Its two large kernels run at 6% of peak DRAM throughput with the tensor-core pipe at 16 to 17%; their time is arithmetic.
- **FlashAttention-2's four setup kernels** (`at::elementwise`, about 51 µs each) prepare inputs and are left out of its row.

## 2. The softmax kernels: what the choice of tile does on the hardware

The forward kernel computes the probabilities p from the scores; the backward kernel computes the gradient of the scores (ds) from p and the gradient of p. Candidate c1 merges the two. A tile is a number of whole rows of the S x S matrix; XLA gives a block 2 warps for up to 1,024 elements, 4 for up to 4,096 and 8 above.

| S | program | kernel | rows per block | threads per block | registers per thread | blocks per SM (limit) | active warps of 64 | instructions per element | instructions per cycle and SM | DRAM throughput (% of peak) | time (µs) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2048 | v1 | backward (ds) | 8 | 256 | 164 | 1 | 7.8 | 28.3 | 1.52 | 52 | 736.1 |
| 2048 | B | backward (ds) | 2 | 128 | 92 | 5 | 19.2 | 25.4 | 2.20 | 85 | 447.6 |
| 2048 | v1 | forward (p) | 1 | 128 | 64 | 8 | 30.8 | 30.4 | 2.13 | 45 | 551.6 |
| 2048 | B | forward (p) | 2 | 128 | 80 | 6 | 22.8 | 19.1 | 2.30 | 77 | 322.8 |
| 2048 | A (c1) | merged | 1 | 128 | 71 | 7 | 27.0 | 42.6 | 2.45 | 76 | 667.2 |
| 2048 | A+B | merged | 2 | 128 | 90 | 5 | 19.3 | 26.4 | 1.75 | 87 | 585.5 |
| 571 | v1 | backward (ds) | 16 | 256 | 141 | 1 | 7.9 | 60.7 | 1.53 | 17 | 93.0 |
| 571 | B | backward (ds) | 1 | 64 | 37 | 24 | 39.0 | 34.4 | 2.37 | 45 | 33.7 |
| 571 | v1 | forward (p) | 8 | 256 | 60 | 4 | 27.9 | 46.0 | 2.59 | 18 | 39.6 |
| 571 | B | forward (p) | 1 | 64 | 32 | 32 | 48.6 | 25.8 | 2.24 | 26 | 26.7 |
| 571 | A (c1) | merged | 8 | 256 | 79 | 3 | 21.6 | 67.5 | 2.18 | 28 | 66.8 |

"Instructions per element" is thread instructions executed divided by the elements of the S x S matrix. "Blocks per SM" is the smallest of ncu's four occupancy limits; in every row above it is the register limit, except the 32 of the last B row (the block-count limit).

Two effects pull in opposite directions.

**Effect 1: a large tile leaves the SM nearly empty.** A thread holds its share of the tile in registers.
- v1's backward kernel at S = 2048 takes 8 rows per block: 164 registers per thread in a block of 256 threads, about 42,000 registers per block. One block fits an SM, so 8 of 64 warp slots are in use.
- With so few warps, most of them are waiting for memory at any moment and the SM has nothing else to run: 1.52 instructions per cycle, DRAM at 52% of peak.
- The 2-row tile needs 92 registers per thread in a block of 128. Five blocks fit, 19 warps are active, the SM issues 2.20 instructions per cycle and DRAM reaches 85% of peak.
- The two tilings execute almost the same number of instructions (ratio 1.12), and the time ratio is 1.64. The gain is throughput, not less work.

**Effect 2: a small tile spends its instructions on overhead.** Every thread pays a fixed number of instructions for index arithmetic, masks and the steps of the row reduction, whatever its share of the tile.
- v1's forward kernel at S = 2048 takes 1 row per block, 16 elements per thread. It executes 1.59 times the instructions of the 2-row tile (30.4 against 19.1 per element) and takes 1.71 times as long.
- Its occupancy is high (31 warps), yet DRAM runs at 45% of peak: the warps are busy or waiting for the arithmetic pipes (stall reasons "not selected" and "math pipe throttle"), not for memory.

**Between the two** lies the tile that the measurement finds at S = 2048: 2 rows per block, 80 to 92 registers per thread, 5 or 6 blocks per SM, about 20 active warps, DRAM at 77 to 87% of peak.

**At S = 571 the S x S tensors are 10 MB and fit the 40 MB L2 cache**, so DRAM throughput is low for every tiling. The same two effects show in the instruction counts (60.7 against 34.4 per element, 46.0 against 25.8) and in the occupancy (1 block per SM against 24).

## 3. What each strategy changes on the hardware

- **A (candidate c1, one kernel for both softmax passes).**
  - It removes one pass over an S x S tensor: the backward kernel no longer reads p back from memory. DRAM traffic falls by 0.195 GB, from 2.08 to 1.89 GB.
  - It also removes work. At the same tile, the merged kernel executes 59% of the instructions of the two separate kernels (26.4 against 44.5 per element) and takes 76% of their time (585.5 against 770.4 µs).
  - c1 itself keeps the tile that XLA's cost model picks (1 row). Its measured gain comes from both changes.
- **B (measure the tile, option `xla_gpu_fusion_autotune_top_k_configs=8`).** XLA's cost model has no term for either effect of section 2 (see section 4), so it cannot rank the tiles. The option times the first eight on the device and keeps the fastest. The gain is the move from 8 or 31 active warps to about 20, and from 45 to 52% of peak DRAM throughput to 77 to 85%.
- **C (exhaustive tiling search for the GEMMs).** Nothing to gain on the hardware.
  - The two GEMMs that produce an S x S tensor run with 234 registers per thread, 2 blocks per SM, 8 active warps, DRAM at 39% of peak and the tensor-core pipe at 11%.
  - The smaller tile that the search sometimes picks (32 x 64, 96 registers per thread, 18 active warps) executes twice the instructions and runs slower in the program (505 against 346 µs), stalled on memory input and output.
- **D (one kernel for the whole attention, not attempted).** It is the only strategy that removes the S x S traffic: 2.08 GB towards the expert's 0.23 GB. A, B and C leave all four S x S tensors going through memory.

## 4. Where XLA's cost model has no term for this

Source of the pinned commit `97b8433b`, directory `xla/service/gpu/model/`.

- **Softmax fusions are costed as bytes at peak bandwidth.** `gpu_indexing_performance_model.cc`, the branch for fusions without a dot (lines 985 to 990): read time plus write time at the device's bandwidth, combined with a compute time. The dump of the candidates shows the same estimate for all eight tilings of a kernel, to the last digit (264.3295 µs for the forward kernel, 397.6565 µs for the backward kernel at S = 2048), and `registers_per_thread: 0`.
- **The compute time assumes one block per SM.** `gpu_performance_model_base.cc`, `CalculateEffectiveFlopsPerNs` (lines 349 to 361): active units per SM are `min(threads per block, units per SM)`. A block of 32 threads counts as an SM running 32 threads, although an SM holds many such blocks.
- **The register check is a spill guard, not an occupancy model.** `DoesTileFitInRegisters` (lines 245 to 287) asks whether one tile fits 40% of a block's register limit. The 16,384-element tile of v1's backward kernel passes; three such tiles are live at once and fill the SM with one block.
- **The number of warps is a fixed table.** `GetNumWarps` (lines 471 to 482): "empirically determined in November 2024", with a note to make it smarter.
- **XLA already has an occupancy model, for GEMM fusions only.** `gpu_dot_fusion_cost_model.cc`, `CalculateSmOccupancy` (lines 479 to 513) computes blocks and warps per SM from registers per thread, shared memory and threads per block.
- **Ties are broken towards larger reduction tiles**, then by the order in which tilings are listed (`FilterAndSortCandidates`, lines 1208 to 1250).

## 5. What is not established

- **Why v1 ends with different tiles for the two kernels** (8 rows for the backward kernel, 1 row for the forward kernel at S = 2048) when the dump shows equal estimates. In a default compile a fusion keeps the tile it was given when it was formed (`xla/backends/gpu/autotuner/block_level_emitter.cc`, lines 146 to 153: a pre-existing configuration is the only candidate when one configuration is requested). The model chose that tile for the fusion as it was at that moment; its estimates at that moment were not dumped.
- **The fixed per-thread cost was not separated into its parts.** The instruction counts show that it exists and how large it is; which instructions it consists of (masks, reduction steps, barriers) was not read from the generated code.
- **Occupancy as the cause for the backward kernel** rests on one pair of tilings per shape that also differ in warps per block (8 against 4). The instruction count is nearly equal and the issue rate rises with the active warps, which fits; a pair that differs in occupancy alone was not run.
- **Whether a rule can pick the tile without measuring.** A job that times up to 64 tilings per kernel at the four training shapes (3615672) was submitted to answer that. Its result and the decision are recorded in `strategies.md`.
