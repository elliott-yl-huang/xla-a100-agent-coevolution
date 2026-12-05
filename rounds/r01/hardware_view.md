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
  - It removes one pass over an S x S tensor. In v1 both softmax kernels read the scores and the backward kernel recomputes p from them; the merged kernel reads the scores once and computes the softmax once (`diagnosis.md`, r01-g1). DRAM traffic falls by 0.195 GB, from 2.08 to 1.89 GB. (Corrected 2026-11-26: this line said the backward kernel no longer reads p back from memory; ledger record `correction`.)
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
- **How far the autotuner's timing of one kernel can be trusted.** It times the backward kernel's 8-row tile at S = 2048 at 1.13 times the best tile; in the program that tile takes 1.64 times as long (736 against 448 µs). The forward kernel's tiles agree between the two. The cause was not found (the same was seen for a GEMM tile, `tuning_opportunities.md`).

## 6. Can a rule pick the tile without measuring?

Added 2026-11-26. Source: job 3615672 (6 minutes), files in `inspect/experiments/topk64_logs/`: the cost model's estimate of each of 64 candidate tilings per softmax kernel, and the autotuner's measured time of the same 64, at the four training shapes.

**How XLA's model orders the candidates.** Tilings that cover a whole row get the same estimate, or estimates within 2% of each other. What separates them are small terms: bytes of padding, the coalescing of a small operand, and a compute credit for more threads per block.
- At S = 2048 twelve whole-row tilings tie to the last digit; the first one listed wins (1 row).
- At S = 571 nineteen tilings lie within about 0.5%; the 8-row, 8-warp tile wins, for the forward kernel by 0.07 µs of 14 µs. Measured, it is 1.27 (forward) and 1.54 (backward) times slower than the best.

**The rule tested.** Among the candidates whose estimate is within 5% of the best, prefer, in this order:
1. a tile whose share per thread fits a thread's share of the register file. An SM has 65,536 registers for 2,048 threads, 32 each; a tile of more than 32 elements per thread cannot run at full occupancy.
2. just enough warps to fill the device. The A100 holds 108 x 64 = 6,912 warps. A tiling whose blocks add up to fewer leaves SMs idle; among tilings that reach it, the one with the fewest threads pays the least per-thread overhead.
3. fewer warps per block.

Each term answers one effect of section 2: term 1 the register-limited occupancy, term 2 the per-thread overhead, with the device's size as the limit for small problems.

| shape | kernel | tilings | XLA's first candidate | x best | best of first 8 (B) | x best | rule | x best |
|---|---|---|---|---|---|---|---|---|
| 1x8x139x139x128 | forward | 64 | 1x8x256, 4 warps | 1.10 | 2x1x256, 2 warps | 1.00 | 1x2x256, 2 warps | 1.03 |
| 1x8x139x139x128 | backward | 64 | 1x8x256, 4 warps | 1.17 | 2x1x256, 2 warps | 1.02 | 1x2x256, 2 warps | 1.05 |
| 2x8x571x571x128 | forward | 64 | 1x1x8x1024, 8 warps | 1.27 | 1x1x1x1024, 2 warps | 1.00 | 1x4x1x1024, 4 warps | 1.06 |
| 2x8x571x571x128 | backward | 64 | 1x1x8x1024, 8 warps | 1.54 | 1x1x1x1024, 2 warps | 1.00 | 1x4x1x1024, 4 warps | 1.11 |
| 3x16x199x199x128 | forward | 64 | 1x1x4x256, 2 warps | 1.07 | 1x1x4x256, 2 warps | 1.07 | 1x1x2x256, 2 warps | 1.00 |
| 3x16x199x199x128 | backward | 64 | 1x1x4x256, 2 warps | 1.00 | 1x1x4x256, 2 warps | 1.00 | 1x1x2x256, 2 warps | 1.01 |
| 4x6x2048x2048x128 | forward | 64 | 1x1x1x2048, 4 warps | 1.68 | 2x1x1x2048, 4 warps | 1.00 | 1x1x2x2048, 4 warps | 1.03 |
| 4x6x2048x2048x128 | backward | 64 | 1x1x1x2048, 4 warps | 1.03 | 1x2x1x2048, 4 warps | 1.00 | 1x1x2x2048, 4 warps | 1.00 |

"x best" is the measured time of the tile divided by the fastest of the 64. Over the eight rows, as a geometric mean and at worst:

| who picks | distance from the measured best | worst case |
|---|---|---|
| XLA's first candidate | 21% | 68% |
| the rule, window 5% | 3.4% | 11% |
| measuring the first eight (B) | 1.2% | 7% |

- **Sensitivity to the window:** 1% gives 6.6% (the smallest shape is not reached, its estimates are 2.1% apart); 2% gives 5.2%; 3% gives 4.2%; 5% and 10% give 3.4%.
- **Without term 1** the result is 6.5% at a 5% window: terms 2 and 3 carry most of it.
- **A variant that was rejected:** preferring fewer warps per block before term 2 looks better on these four shapes (1.5%). It picks the 1-row, 2-warp tile at S = 1024, and that tile is 1.42 to 1.47 times slower in the program than the 4-row, 4-warp tile (129 to 131 µs against 89 to 91 µs; records of the evaluation shapes that the gate of c1 opened, `cohort_eval/v1/topk8`). Those shapes are therefore development evidence for this rule; a candidate built on it needs a new evaluation set.
- **These are the autotuner's times of single kernels,** with the limit named in section 5. In the program, the tiles the rule picks at S = 2048, 1381, 1024 and 1023 are of the kind B kept there (4,096 elements, 4 warps), and B was timed in the program on those shapes.
- **Not established:** how the rule behaves on reduction fusions of other workloads (the model suite has some); only a build can show it.


## 7. Why strategy A is faster, and why its gain is not luck

Added 2026-11-26, after the user chose strategy A (candidate c1) for v2 and asked for the reasons to be kept. Sources: sections 1 to 4 of this record, `diagnosis.md` (r01-g1, sections 6 and 9) and the gate (`candidates/c1/decision.md`).

### 7.1 What v1 repeats, and what c1 removes

| | reads | computes | writes |
|---|---|---|---|
| v1, kernel 1 | s | softmax → p | p (read later by the dV GEMM) |
| v1, kernel 2 | s again, dP | softmax again → p, then ds | ds (read by the dQ and dK GEMMs) |
| c1, one kernel | s, dP | softmax once → p, then ds | p and ds |

- s is the S x S matrix of scores and dP the gradient of p.
- XLA's priority fusion copies the softmax into both of its users, because that is cheaper than storing p as an f32 S x S tensor.
- XLA's multi-output fusion merges such siblings for loop and input fusions, but it skipped custom (Triton) fusions; c1 removes that exclusion.
- The merged kernel does the two kernels' work minus what they repeat: the same outputs, one read of s fewer, one softmax computation fewer, one kernel fewer.

### 7.2 Why that saves time

- **Bytes, which dominate at large shapes.**
  - At S = 2048 each S x S tensor is 201 MB. The two kernels move 1,007 MB through DRAM, the merged kernel 805 MB: 20% fewer. The counters show 0.195 GB less per call.
  - These kernels are limited by memory bandwidth. With a reasonable tile they execute 3 to 5 thread instructions per byte they move. At the measurement clock the A100 can issue at most about 7 per byte that DRAM delivers (108 SMs x 128 thread instructions per clock x 765 MHz, against 1,555 GB/s). They run at 77% to 87% of DRAM's peak.
  - Their time is therefore about bytes / bandwidth, and 20% fewer bytes take about 20% less time.
- **Instructions.** The merged kernel computes the softmax once: 41% fewer instructions at the same tile (26.4 against 44.5 per element). At 3.3 instructions per byte it needs the fewest of the softmax kernels measured here, and it gets closest to DRAM's peak (87%).
- **A fixed cost per kernel, which dominates at small shapes.**
  - At S = 139 an S x S tensor is 0.3 MB, which DRAM delivers in about 0.2 µs, yet each kernel takes about 8 µs.
  - The blocks are scheduled, each works through a chain of dependent steps (load, row maximum, row sum, store), and the kernel ends with its last block.
  - One kernel instead of two pays that cost once.

### 7.3 Why it is not luck

1. **Predicted before it was measured.** `diagnosis.md` section 6, written before c1 was timed, estimated about 7 µs saved at S = 139 (measured 6.4 to 6.9 µs) and about 150 µs saved from bytes at S = 2048 (measured 186 µs; the rest is the single softmax computation).
2. **Controlled: the tile held fixed.** With measured tiles on both sides the merged kernel is faster at all four training shapes, and the whole program is 1.08 to 1.10 times faster.
3. **The trend over shapes follows the two costs.** The saved share of the softmax time should approach one half where the fixed cost dominates and one fifth where bytes dominate. Measured with measured tiles on both sides (`diagnosis.md` section 9; the v1 column is from another job on another node, where the same program can differ by up to 1.8%):

   | S | v1, two kernels (µs) | c1, one kernel (µs) | saved |
   |---|---|---|---|
   | 139 | 15.0 | 8.1 | 46% |
   | 199 | 36.8 | 22.6 | 39% |
   | 571 | 61.3 | 41.3 | 33% |
   | 2048 | 768.0 | 581.6 | 24% |

4. **The counters show the mechanism directly:** 0.195 GB less DRAM traffic per call at S = 2048, about one S x S tensor (0.201 GB), and 41% fewer instructions at the same tile.
5. **It holds on shapes the design never saw.** The gate's five timed evaluation shapes are all faster (1.035 to 1.296): geometric mean 1.127, 95% interval 1.064 to 1.213.

### 7.4 Where luck enters, and how large A's own effect is

- **The luck is in the tile, not in the fusion.** The merged kernel is a new fusion. XLA's cost model gives it a tile without being able to rank tiles (section 4; gaps r01-g2 and r01-g4), so each per-shape gate number is A's own effect times that draw:
  - S = 1024 shows 1.296, mostly from v1's bad tile there: v1's first softmax kernel takes 205 µs at Sq = 1024 against 120 µs at Sq = 1023, while c1's kernel takes 172 µs at both.
  - S = 1381 shows 1.035, from c1's bad tile (8 warps): the softmax saves 12% instead of about 24%.
- **Over the five evaluation shapes the draws nearly cancel,** about 1.02 times net, and the fusion with tiles fixed is about 1.11 times. Both figures are indicative: they divide results of separate runs.
- **A's own gain is about 1.1 times on the whole program.** The softmax is about 37% of a call at S = 2048 with good tiles, and 24% of 37% is about 9%.

### 7.5 What it costs, and where it can go wrong

- One more S x S buffer is alive during the merged kernel: +10% to +29% buffer memory on these programs. That cost grows with S squared; the gain does not grow with S.
- Like v1's kernels, the merged kernel depends on the tile it is given (S = 1381 above).
