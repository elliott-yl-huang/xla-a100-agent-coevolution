# Round r01 report (run v2)

- **Round:** r01 of run v2. Corpus batch v2-B1, transformer forward: 50 expert units, 12 families. The manifest holds 67 training workloads: 55 unit workloads plus their scaled kinds.
- **v_r:** v1 = openxla/xla@97b8433b3ed82b78b742f751d2c7f510e5d78d25.
- **Outcome:** candidate c1, fused prefill attention, is merged as **v2**.
  - The user approved it at M7 on 2026-11-27T05:22Z and chose strategy A only.
  - v2 is commit c385181 on `evolve/main`, tag `v2` (local refs). It is a squash of the frozen commit e8d7996, with the same tree.
  - Strategy B (decode) is deferred.
- **Dates:** the round's first node job started 2026-11-26T08:53Z. The round closed (S10) on 2026-11-28 at about 02:10Z.
- **Details:**
  - `strategies.md`: the strategies, numbers and hardware notes;
  - `candidates/c1/decision.md`: the gate record;
  - `diagnosis.md`, `gaps.json`: the triage.

## 1. Pairing outcome per family

From `pairing/pairing_table.json`, cold caches, geometric mean over the family's shapes. "XLA ÷ fastest" is XLA v1's time divided by the fastest other side in the same session. "XLA ÷ expert" divides by the fastest expert. Above 1, XLA is slower.

| Family | Status | Experts passing G1 and G2 (shapes) | XLA ÷ fastest | XLA ÷ expert |
|---|---|---|---|---|
| v2a_prefill_f16 | paired: gap, readable | FA2 9, FA3 9, CUTLASS 41 fixed 4 | 3.50 | 3.49 |
| v2a_prefill_bf16 | paired: gap, readable | FA2 4, FA3 3 | 3.60 | 3.60 |
| v2a_dec_f16 | paired: gap, readable | FA2 kv-cache 17, FA3 kv-cache 15 | 2.11 | 2.11 |
| v2a_dec_bf16 | paired: gap, readable | FA2 kv-cache 6, FA3 kv-cache 6 | 5.74 | 5.74 |
| v2a_paged_f16 | paired: gap, readable | FA3 paged 4 | 2.22 | 2.22 |
| v2a_paged_bf16 | paired: gap, readable | FA3 paged 4 | 2.00 | 2.00 |
| v2a_varlen_f16 | incomplete | CUTLASS 41 varlen 1, FA2 1, FA3 1 | 4.28 | 4.28 |
| v2_gather_gemm_f16 | incomplete | CUTLASS 36 1 | 3.67 | 10.36 |
| v2_swiglu_bf16 | incomplete | CUTLASS 45 2 | 1.06 | 1.06 |
| v2_bmm_merge_f16 | incomplete | CUTLASS 39 2 | 1.03 | 1.03 |
| v2_ln_gemm_f16 | incomplete | CUTLASS 37 2 | 1.00 | 1.00 |
| fam16 (v1 contract) | incomplete | CUTLASS 35 2 | 0.93 | 0.23 |

- **What "incomplete" means:** fewer than 3 shapes had an expert that passed G1 and G2. These families have 2 or 3 shapes in all, because each comes from one or two units.
- **Expert-kernel workloads (the user's measure for run v2):** XLA v1 takes 2.23× its unit's own expert, over the 54 unit workloads with an expert time (`candidates/c1/expert_report.json`).

## 2. Gaps found

| Gap | Families | Evidence class | Layer and rung | Taken up |
|---|---|---|---|---|
| **r01-g1**: XLA v1 compiles attention as three kernels (QKᵀ GEMM, softmax, PV GEMM) with the S × S scores in device memory; the experts keep them on chip (online softmax) | prefill f16 and bf16, paged prefill | graph/fusion, readable | fusion-kind extension formed by a pass (rung 5) | **c1, merged as v2** |
| **r01-g2**: `dot-strength-reduction` turns both decode dots (q_len 1) into multiply + reduce; its size test leaves out the batch dimensions, and the p·V reduce then reads V across the cache layout | dec f16 and bf16, paged f16 | graph/policy, readable | target-gated policy of an existing pass (rung 2); rung 1 option below | deferred by the user |

Not addressed this round:
- gather-GEMM-scatter (10.4× to its one expert unit);
- variable-length prefill (a padded batch, which c1's matcher does not take).

## 3. Tuning opportunities

`xla_disable_hlo_passes=dot-strength-reduction` is strategy B1, measured on training workloads only (`inspect/experiments/x2_no_dot_strength_reduction/`):
- it changes 48 programs;
- 20 of them gain from the removed rewrite: all the q_len-1 decode and paged programs, at 1.06× to 5.94×;
- the other 28 differ only in the autotuner's choices.

It also raises the oracle error on 19 of those 20, up to 0.970 of the bound.

It is recorded, not applied: a global option is a tuning knob, not a compiler change. This round wrote no separate `tuning_opportunities.md`; the entry is in `diagnosis.md` (g2) and `strategies.md` (B1).

## 4. Candidate c1

- **Mechanism:**
  - The attention that v1 compiles into three kernels becomes one Triton kernel of a new fusion kind, `__triton_fused_attention`. It uses 128-row query tiles and an online softmax over 64-key blocks.
  - It applies to f16/bf16 prefill and paged-prefill attention with head size ≤ 128, q_len ≥ 64 and at least as many programs as SMs.
- **Diff:**
  - 19 files, +2143 / −2 lines (frozen patch sha256 c76c7e2a…).
  - Rung 5, formed by a new rewriter pass.
  - It does not change autotuning, and the option is on by default.
- **Effort:** 3 build-fix attempts, 1 design revision. One candidate of the round's 3 was used.

| Gate | Result |
|---|---|
| M1 build and tests | PASS: 17 gate steps (dev phase: 25 steps, 2 failures fixed by build-fix attempts) |
| M2 correctness | PASS: 151 workloads (67 training, 72 evaluation, 12 models), 0 new failures. 2 workloads fail at v_r with programs c1 does not change, and are excluded and reported |
| M3 reach | PASS: 4 families, 10 evaluation shapes, 19 changed workloads |
| M4 gain | PASS on speed: G = 1.713 (95% CI 1.530 to 1.949, n = 10). Capability 0 of 2: FAIL |
| M5 hard limit | PASS: 18 timed, 0 flags, 0 reproduced |
| M6 review | PASS: no model program changed, 0 known regressions worsened |
| Design re-score | S = 3.25, REVISE_DESIGN (below the 3.3 bar; all hard gates G0 to G8 PASS); the user weighed it at M7 |
| Decision | ELIGIBLE_FOR_HUMAN_REVIEW → **approved (M7) → v2** |

**On the expert-kernel workloads** (training shapes, `candidates/c1/expert_report.json`):
- over all 55 unit workloads: 1.193× (1.073 to 1.355);
- on the 8 whose program changed: 3.374×;
- the 8 workloads' gap to their own expert drops from 4.41 to 1.31. This is indicative only, because the pairing and the gate are different sessions;
- unit K0287 now beats its CUTLASS 41 expert.

## 5. Worst per-workload ratio

- **Against v_r and v1** (the same version this round): the worst timed workload is `v2a_paged_bf16/7x16x4x128x12224x64x1x50x64/normal`, at a time ratio of 0.766, i.e. 1.31× faster.
- **No timed workload got slower.** The other 132 of the 151 gate workloads have programs identical to v1's.
- **Models:** the S9 rerun found identical programs under v1 and v2 for all 12 models, so the tool timed them once and aliased the two sides.

## 6. Integration (S9) and close (S10)

- **Build:** job 3617415 (development, 2 min 4 s). Its `SHA256SUMS` are identical to the gated snapshot r01-c1-gate's.
- **Registration:** `versions/v2/manifest.json`.
- **Rerun** (node step 094a on job 3617034, node c316-002, 2026-11-27T23:45Z to 2026-11-28T00:32Z):
  - the cumulative suite was empty before S10, so the rerun covered the 12 models;
  - all 12 pass the oracle on v1 and on v2;
  - v2 has 0 known failures;
  - `known_regressions.json` keeps no entries.
- **S10:** `suite/cumulative.json` gained 139 workloads: r01's 67 training workloads and the 72 of the opened evaluation set (seed 20262226).
- **Usage checkpoints:** S8, S9 v2 and S10 r01 (`versions/usage/usage_ledger.jsonl`). At S9, since 2026-11-26T07:50Z:
  - evolution work: 452.1 million tokens (7.34 million uncached);
  - 39.27 active hours, as `tools/usage.py` counts them.
- **Order change:** round r02's intake (S1) and pairing setup began before this report, on the user's request of 2026-11-27 to keep iterating. Nothing in r02 reads S9's or S10's outputs (both ledgers, `decision`).

## 7. Jobs, queue waits and service units

| Job | Queue | Purpose | Queue wait | Run time | SU |
|---|---|---|---|---|---|
| 3615866 | gpu-a100 | S0 node setup (FlashAttention-3 sm80 build, smoke tests, timing noise), pairing, triage experiments, c1 development checks, gate, B experiments | 1 min 52 s | 16:00:14 (time limit) | 48.0 |
| 3617034 | gpu-a100 | S9 rerun (47 min); then r02's smoke tests | 22 h 45 min | running at the time of writing (limit 2:30) | ≤ 7.5 (r01's part about 2.4) |
| 3615983, 3616071, 3616101, 3616327, 3616501, 3616539, 3616563, 3617415 | development | 1 hlo-opt job, the c1 build and test jobs (3616071 was the failed first build), the v2 build | 0 to 8 min 30 s | 1.03 node-hours in all | at that queue's rate |
| 3616420 | development | hlo-opt run, moved onto the node's CPUs | cancelled while pending | none | none |

gpu-a100 is charged 3 SU per node-hour. The breakdown of 3615866 by stage is in `strategies.md` §5.

## 8. Not established

- **Strategy B** (deferred):
  - It has no evaluation-shape numbers.
  - Three runs are still open: whether the 28 other programs differ only by the autotuner (X2e); the 7 training workloads X2 has not reached (X2c rest); and c1 with the option (X2d). These are queued as one node step (900) behind r02's pairing.
  - Also open: the cause of B's larger error, and the repeatability of its tuning.
- **c1:**
  - GPUs other than the A100;
  - head sizes 192 and 256, which its rule excludes;
  - short queries near the 108-program threshold;
  - any effect on whole models (no model in the suite has an attention of the rule's form);
  - the exclusion paths in horizontal fusion and the cost-model statistics, which no test asserts;
  - element-wise closeness to v_r's outputs;
  - the cause of v1's two oracle failures;
  - times at a free-running clock;
  - expert comparison on the evaluation shapes.
- **Transfer:** run v2's batches cover all 9 contract families of the v1 run. The v1 run's held-out split is therefore not an untouched test for run v2 (reported 2026-11-26).
