# Round r01 (v2 run): diagnosis

Batch B1 (transformer forward; `inputs/expert_corpus_a100/top250/batches_v2.json`), training workloads of
`rounds/r01/manifest.json` (67: 55 normal, 12 scaled). XLA side: v1 (`snapshots/v1`, `openxla/xla@97b8433b`).
Pairing: `rounds/r01/pairing/` (tools/pair.py, ncu with `--clock-control base`: every time here is a time at the
A100's 765 MHz base clock; ratios only inside one ABBA run). Expert notes: `rounds/r01/inspect/<family>/expert.md`.
The round evaluation set is sealed; nothing here reads it. This file grows family by family as the pairing steps
finish (prefill first); a gap found later is appended, never edited in place.

## g1. Prefill attention materializes the score and probability matrices

### Symptom and reproduction

Every timed prefill training workload is a readable gap (`rounds/r01/pairing/pairing_table.json`, families
`v2a_prefill_f16`, `v2a_prefill_bf16`: status `paired`, outcome `gap, readable`; XLA v1 passes the oracle on all).

| workload [B,Hq,Hkv,S,D,causal,softcap] | XLA v1 (us) | best expert (us) | XLA / expert |
|---|---|---|---|
| f16 4,32,8,2048,64,1,0 | 4414.2 | 718.4 (FA3) | 6.14 |
| f16 4,32,32,2048,64,1,0 | 4422.4 | 786.7 | 5.62 |
| f16 4,32,8,2048,96,1,50 | 5743.6 | 1108.7 (FA3) | 5.18 |
| f16 4,32,8,2048,96,0,0 | 5976.1 | 1716.2 (FA2) | 3.48 |
| f16 16,12,12,1024,64,0,0 | 1852.8 | 558.0 (FA2) | 3.32 |
| f16 2,16,4,2048,192,1,50 | 1820.5 | 651.2 | 2.80 |
| f16 2,16,8,2048,256,1,50 | 1956.1 | 746.7 | 2.62 |
| f16 2,16,16,2048,256,1,0 | 1845.8 | 729.6 | 2.53 |
| f16 2,16,16,2048,192,0,0 | 1869.9 | 936.8 (FA3) | 2.00 |
| bf16 4,32,32,2048,32,1,0 | 4148.7 | 536.7 | 7.73 |
| bf16 2,32,8,2048,128,1,0 | 2967.9 | 620.8 | 4.78 |
| bf16 2,16,4,2048,192,1,0 | 1766.6 | 612.7 | 2.88 |
| bf16 2,16,4,2048,256,0,0 | 1991.7 | 1265.2 | 1.57 |

(cold mode, from `rounds/r01/pairing/records/v2a_prefill_*.json`, `ratios_cold`). Reproduce one:
`python tools/pair.py run v2a_prefill_f16/4x32x8x2048x64x1x0/normal --xla snapshots/v1 --out <dir>`.

### Training workloads and expert evidence

All 15 prefill training workloads (13 normal, 2 scaled). Corpus units: K0287 (CUTLASS example 41, fixed length),
K0314, K0323, K0328 (FlashAttention-2), K0308, K0311, K0312, K0316, K0327 (FlashAttention-3, sm80 path),
bf16 K0333 (FA2), K0331, K0325, K0322 (FA3).

### Expert mechanism vs XLA mechanism

Expert (FlashAttention-2 forward; `rounds/r01/inspect/v2a_prefill_f16/expert.md`, citations at cc7b69d4): one kernel;
a CTA owns a block of 128 query rows of one (batch, head) (`flash_fwd_launch_template.h:63-64`), keeps the q tile and
an f32 output accumulator in registers, streams K/V tiles through shared memory with `cp.async`, computes the score
tile with `mma.sync`, keeps it in registers, updates a running row max and row sum (online softmax: the accumulator
is rescaled when the max grows), rounds the probabilities to the input type in registers and feeds them to the second
`mma.sync`; the score matrix never reaches DRAM. Causal programs stop at the diagonal tile and mask only the tiles that
cross it (`flash_fwd_kernel.h:307-309`). FlashAttention-3's sm80 path is the same algorithm with GQA packing (PackGQA
forced on sm8x: `hopper/flash_api_stable.cpp:442,494`) and a persistent scheduler for causal work.

XLA v1 (`artifacts/compile/67f59dc4ade4eb4c09c3ec31573ed945/program/optimized_hlo.txt`, the A100 compile of
`v2a_prefill_f16/4x32x8x2048x64x1x0`): three kernels:
- `gemm_fusion_dot.2` (kind `__triton_nested_gemm_fusion`): q (scaled in f16) times k (the GQA broadcast is inside the
  fusion: no copy of K) -> `f16[128,2048,2048]` scores, 1.07 GB written;
- `fusion.8` (kind `__triton`, the softmax with the causal mask): reads the scores, writes `f16[4,32,2048,2048]`
  probabilities, 1.07 GB read + 1.07 GB written;
- `gemm_fusion_dot.3` (`__triton_nested_gemm_fusion`): probabilities times v, 1.07 GB read.

Per-kernel times (ncu, `rounds/r01/pairing/runs/v2a_prefill_f16__4x32x8x2048x64x1x0__normal/cold_a_xla.csv`, medians of
10 calls): `gemm_fusion_dot_2` 1369 us, `fusion_8` 2191 us, `gemm_fusion_dot_3` 854 us (sum 4414 us = the per-call
time). The softmax kernel moves 2.15 GB in 2.19 ms (0.98 TB/s, 63% of the 1.555 TB/s the device description gives);
the first GEMM is bounded by its 1.07 GB write (0.78 TB/s); the second by its read. About 4.3 GB of the program's
traffic is the score and probability matrices, which the expert never writes; for causal workloads half of those
entries are masked and still computed, written and read.

### First divergent phase and pass

P3 fusion. The canonical form before fusion (`rounds/r01/inspect/xla_passes/dump_pf_causal_gqa/*0034*`, deviceless
hlo-opt of v1, job 3615983) is the whole attention: `dot` -> `convert` -> `select` (iota mask) -> reduce-max ->
subtract -> exp -> reduce-sum -> divide -> `convert` -> `dot`. `triton-gemm-rewriter` (pass 35) wraps each dot in its own
GEMM fusion and `triton-softmax-rewriter` (pass 36) makes the softmax a block-level fusion; no pass can form one fusion
holding two dots with a reduction over the second dot's contracting dimension between them, and no emitter can
generate it: the generic Triton emitter tiles every output independently (SymbolicTileAnalysis) and has no
representation of the online-softmax recurrence (P5). The StableHLO from the frontend is the plain composition (P0):
the difference is not the frontend's.

### Three explanations

1. **DRAM traffic of the S x S intermediates** (chosen). Predicts: removing them recovers most of the gap, more for
   causal and small head sizes (the matrices are the same size for any D, while the useful work grows with D).
   Consistent with the table: D=32..64 causal 5.6-7.7x, D=192..256 2.0-2.9x. Tested by X1b below (4.5x).
2. **Poor tile choices in XLA's GEMMs and softmax.** Would predict a gap that a tile override closes at equal
   traffic. The softmax kernel already runs at 63% of DRAM bandwidth and the GEMMs at their write/read bound, so tiles
   can give at most a fraction (v1's run, a different attention family: `xla_gpu_fusion_autotune_top_k_configs=8`
   measured 1.034 to 1.273x on its four training shapes; `history/v1_at_copy/rounds/r01/`). Not chosen; a possible
   tuning opportunity, to be measured on this batch before it is cited.
3. **Causal waste** (computing the masked half). Real and part of (1) for causal workloads; non-causal workloads still
   show 2.0-3.5x, so it is not the main cause alone.

### Counterexample (checkable)

- Must not fire: a softmax along another axis than the second dot's contracting one; probabilities that have another
  user (for example returned as attention weights); a mask that is a tensor operand rather than a function of the row
  and column indices; head size above 256; f32 inputs. Checked by negative pass tests.
- Fires but the benefit is predicted to vanish: short sequences, where the three unfused kernels are launch-bound
  (smoke test `v2a_prefill_f16/1x8x2x256x64x1x50`: XLA v1 28.6 us vs FA2 26.0 us, parity; not a round workload).
- Fires but could regress: decode-like attention (1-8 query rows) with few (batch, head) pairs: a fused kernel with
  one program per (query tile, batch, head) has too few programs for 108 SMs, while v1 spreads the decode reductions.
  The rule must hold a predicate for that, set on the training workloads of the decode families before the freeze.

### Rung, rule and reach

Rung 5 of CLAUDE.md's order (`references/XLA_INTEGRATION.md` section 9): an emitter / fusion-kind extension, formed by a
pass. Rule (an HLO property, no shapes): "a dot whose result, after an elementwise chain of supported ops (convert,
multiply or divide by a scalar constant, tanh, select with a mask computed from row and column iotas), feeds only a
softmax (reduce-max, subtract, exp, reduce-sum, divide) along its key dimension, whose result, converted to the input
type, is only the left operand of a dot contracting that key dimension, with q/k/v of 16-bit float type, head size
<= 256 and enough (query tile, batch, head) programs to fill the device" -> one fusion of kind
`__triton_fused_attention`, emitted as one Triton kernel (online softmax, diagonal-bounded causal loop, grouped-query
heads read in place). Predicted to change: all 13 timed prefill training workloads and their scaled kinds; the paged
and variable-length families if their programs hold the same form (their pairing is pending); decode workloads only
where the parallelism predicate admits them. Predicted unchanged: the fusion families (no softmax between two dots;
fam16 has one dot and a softmax). M3 reach: 2 families with the prefill ones alone (6 evaluation shapes each).

### Discriminating experiment

X1b (`rounds/r01/inspect/experiments/inputs/x1_fused_attention/gen_x1b.py`, node step 081z of job 3615866): the fused
form stated as one hand-written Triton kernel (the template a candidate emitter would instantiate) in a
`__gpu$xla.gpu.triton` custom call, compiled and run by XLA v1 (`tools/run_workload.py --exp-input`), oracle check, then
ABBA timing against v1's own program. First result (`rounds/r01/inspect/experiments/x1b_template/`):
`v2a_prefill_f16/4x32x8x2048x64x1x0`: v1 4413 us, fused 989 us, v1/fused 4.48 cold (halves 4.46, 4.51), 4.51 warm;
oracle 0.499 of the bound (1 kernel instead of 3). The other shapes of the step: see the step's results (appended
when complete). X1 (the same algorithm written in Pallas): rerun queued (the first attempt failed in the script, round
ledger `experiment_error`).

Hardware safety of the experiment kernel (thread mapping): one program per (query tile, batch, head); each thread holds
its share of the [BM, Dp] accumulator and [BM, BN] score tile in registers (Triton's MMA layout); K/V tiles are loaded
by all threads of the program; there is no shared-memory write by the kernel text itself (Triton's pipeliner allocates
and synchronizes the staging buffers); loads and stores are masked by row < S and column < D; rows have at least one
valid key (causal with S_q = S_k). To be repeated on the candidate's generated PTX (G6 plan).

### Risks

- Numerics: online softmax changes the order of the normalization (as FlashAttention and cuDNN do); the kernel keeps
  the program's other roundings (q * scale and the score tile in the input type, the softcap chain op by op).
- Decode regressions (above); compile time (one Triton kernel per attention instead of three tuned fusions: no
  autotuning of the new kind, so less compile time); shared-memory limits at head size 256 (the tiling chooser
  checks the A100's 166912-byte opt-in limit).
- Changes autotuning: no for the new kind (heuristic tiles), but it removes three autotuned fusions from the module.

### g1 addendum (2026-11-26 13:55Z): the experiments behind the candidate's tiling table

All runs: `tools/run_workload.py --exp-input` with XLA v1 on both sides (the fused form as a `__gpu$xla.gpu.triton`
custom call holding the template's kernel text), oracle check, then ABBA timing (cold mode below; warm agrees within
1%). Ratios are v1 / fused, per half, then geometric mean.

X1b (`rounds/r01/inspect/experiments/x1b_template/`, tiling table of `gen_x1b.config`): oracle passes on all 9 runs
(7 normal, 2 scaled), max ratio to the bound 0.706.

| workload | fused (us) | v1 (us) | v1 / fused | oracle |
|---|---|---|---|---|
| bf16 4,32,32,2048,32,causal | 767.9 | 4144.4 | 5.41 | 0.353 |
| f16 4,32,8,2048,64,causal | 989.2 | 4413.4 | 4.48 | 0.499 |
| f16 16,12,12,1024,64 | 626.1 | 1852.2 | 2.96 | 0.497 |
| bf16 2,32,8,2048,128,causal | 997.3 | 2967.6 | 2.96 | 0.361 |
| f16 4,32,8,2048,96,causal,softcap 50 | 2712.0 | 5747.4 | 2.12 | 0.433 |
| f16 2,16,8,2048,256,causal,softcap 50 | 1944.5 | 1956.8 | 1.006 | 0.584 |
| f16 2,16,16,2048,192 | 3311.0 | 1868.4 | 0.565 | 0.706 |

X1c (`x1c_sweep/<variant>/`): head size 192/256 with 6 tilings (query rows, key rows, warps, stages). Best: 64,32,4,2:
0.861 (192, non-causal) and 1.338 (256, causal softcap); 8 warps 0.44-0.81; 32,64,4,2: 0.644 / 1.029; 64,64,8,1:
0.562 / 0.928; 128,64,8,1: 0.539 / 0.809. No tiling beats v1 at head size 192 without a mask: the candidate is limited
to head size <= 128. The hardware tanh approximation (`tanh.approx.f32`) for a 16-bit softcap: 4,32,8,2048,96,causal,
softcap 50: 3.061 (libdevice tanhf: 2.118), oracle 0.433 in both.

X1d (`x1d_sweep/<variant>/`): the untested entries of the head size <= 128 table. 4,32,8,2048,96 non-causal (padded
to 128): 128,64,4,2: 1.943; 128,64,8,2: 1.793; 64,64,4,2: 1.615. 4,32,8,2048,64,causal: 128-row key tiles 128,128,4,2:
3.199 and 128,128,8,2: 3.647, both below X1b's 128,64,4,3 (4.483).

Table chosen: 128 query rows x 64 key rows, 4 warps, 3 stages up to head size 64, 2 stages at 128; not fused above 128;
softcap tanh by the hardware approximation when the tanh's type is 16-bit, libdevice when it is f32.

## g2. Decode attention is strength-reduced into reductions that read the KV cache across its layout (triage 2026-11-26 ~19:30Z, training data only; c1 frozen, its evaluation set not used)

### Symptom and reproduction
Pairing (rounds/r01/pairing/pairing_table.json, cold, XLA v1 / best sm80 expert): v2a_dec_bf16 geomean 5.74, v2a_dec_f16 2.11
(the f16 family holds 9 batch-1 shapes without grouped queries near parity, 0.95-1.18), paged decode (q_len 1) 1.78-2.84.
The gap is largest where batch x heads is large or queries are grouped: dec_f16 2x32x8x1x16384x96 17.65, dec_bf16
2x32x8x1x16384x64 softcap 15.38, dec_f16 16x32x32x1x4096x64 6.08, dec_f16 8x32x32x1x4096x128 5.38. Reproduce:
`tools/pair.py run <wid> --xla snapshots/v1` (records under rounds/r01/pairing/records/).

### Training workloads and expert evidence
31 decode and paged training workloads (normal kind), units K0301-K0643 (manifest roles). Experts: E_fa2_kvcache
(FlashAttention-2 `fwd_kvcache`, split-KV, cache_batch_idx) and E_fa3_kvcache (FlashAttention-3 sm80 build), both
static class sm80-native, tuned for the sm_80 family; paged: E_fa3_paged. Expert notes: rounds/r01/inspect/<family>/expert.md.

### Expert mechanism vs XLA mechanism
- Expert: one attention kernel per call (plus a combine kernel when it splits): the long KV sequence is split across
  CTAs (split-KV), the cache rows are read in place through cache_batch_idx / the page table, a KV head's group of
  query heads is processed together (each K/V tile read once per group), loads are coalesced along head_dim.
- XLA v1 (optimized HLO and per-kernel ncu times of the pairing runs; 2x32x8x1x16384x96): both dots of the decode
  attention (q_len 1, so the query is a vector operand) become multiply + reduce fusions. The p.V reduce takes 1885 of
  2176 us: it sums over kv_len while the fused gather of the cache rows is laid out kv_len-minor ({3,4,2,1,0}), so V is
  read with a stride of head_dim elements, unsplit, by the native reduction emitter, once per query head (grouped heads
  re-read their KV head); q.K (rows of head_dim) takes 267 us. 16x32x32x1x4096x64: 2519 of 2834 us in the p.V reduce.
- At batch 1 without grouped queries (1x16x16x1x16384x128) the same reduces are Triton fusions split in two stages
  ([16,128,128] then [16,128]) and XLA matches the expert (141 vs 146 us).

### First divergent phase and pass
Simplification pipeline, pass `dot-strength-reduction` (gpu_compiler.cc:1021 at 97b8433b): DotStrengthReduction rewrites a
dot with a vector operand when IsMatrixMultiplicationTooSmallForRewriting(dot, 1e7) holds
(xla/service/gpu/matmul_utils.cc:1137: (lhs_non_contracting + rhs_non_contracting) x contracting < threshold, batch
dimensions excluded). Decode p.V of 2x32x8 d96: (1 + 96) x 16384 = 1.6e6 per batch, but 64 batches; q.K: (1 + 16384) x 96.

### Three explanations
1. The strength-reduced form: the reduction's order and layout (kv_len minor, unsplit) and the per-head re-reads.
2. The cache gather (cache_batch_idx, pages) and the grouped-query broadcast materialized or recomputed per head.
3. Separate kernels: scores and probabilities written between the dots.
X2 (below) isolates 1: without the pass the same programs are 1.06-5.94x faster; 2 and 3 remain (1.4-3.0x to the expert).

### Counterexample (checkable)
The batch-1 shapes without grouped queries are strength-reduced too and are at parity: the form is not slow by itself
when the reduction can be split (Triton reduce fusions); X2 still makes them 1.06-1.11x faster.

### Rung, rule and reach
- Rung 1 (tuning, recorded, not a patch): `xla_disable_hlo_passes=dot-strength-reduction` (X2). Global: it also keeps
  every other vector-operand dot, so it is a knob, not a compiler change.
- Rung 2 (target-gated policy of the existing pass, the candidate for this gap): count the batch in the size test, so
  that a batched vector-matrix dot of decode size reaches GemmFusion (Triton, with split-K) instead of the reduction
  emitter: keep the dot when batch x (lhs_nc + rhs_nc) x contracting >= 1e7 (the existing threshold).
- Predicted reach: the q_len-1 decode and paged workloads with batch x heads >= 16 (X2: every one measured got faster);
  unchanged: q_len 4 and paged prefill (no vector operand), prefill and the fusion families; models to be checked
  (batched vector-matrix dots, e.g. RNN cells).
- Autotuning: the dots it keeps become GEMM fusions that the autotuner tunes (split-K and tiles), so the change alters
  what the autotuner considers: a candidate would run its gate with --fresh-autotune.

### Discriminating experiment
X2 / X2b (rounds/r01/inspect/experiments/x2_no_dot_strength_reduction/, ABBA in one session, oracle on every program):
v1 / without the pass, cold: dec_f16 2x32x8x1x16384x96 5.94, dec_bf16 2x32x8x1x16384x64 softcap 5.43, dec_bf16
1x32x8x1x16384x128 softcap 3.96, dec_f16 8x32x32x1x4096x128 2.52, dec_f16 16x32x32x1x4096x64 2.35, dec_bf16
8x32x32x1x2048x192 2.01, paged_f16 2x32x8x1x16384x96 1.47, paged_f16 2x32x8x1x16384x64 softcap 1.29, dec_f16
1x16x16x1x16384x128 1.11, dec_f16 1x16x16x1x16384x256 1.06; dec_f16 16x32x32x4x4096x64 unchanged (q_len 4). All pass.
The program without the pass: the gathered K and V materialized (loop_gather_fusion), Triton nested GEMM fusion for
q.K with the grouped broadcast inside, Triton softmax, split-K Triton GEMM for p.V, reduce of the split partials.

### Risks
A batched vector-matrix product where the reduction emitter beats GemmFusion at M = 1 (below the threshold the pass
still applies); autotune variance of the new GEMM fusions (fresh-autotune gate, confirmation compiles); the remaining
1.4-3.0x (materialized gather, separate kernels) needs a fused decode kernel (split-KV, in-place cache reads), a larger
change for a later candidate.
