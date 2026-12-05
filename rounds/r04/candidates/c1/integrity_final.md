# r04/c1 integrity at the final stage (G7, G8)

Written 2026-12-03, from the records named here.

## G7: data tiers

- **Order.** Freeze 2026-12-02T16:19:23Z (`freeze.json`, sha256 `09949c30...`). Evaluation set `../../eval_sets/seed20265124.json` (seed 20265124, sha256 `f88ca4ed...`) generated and opened at 16:20:48Z (ledger `open_eval_set`). Every candidate step before that used training workloads only: dev check, dev timing, hardware checks and the per-pass dump all ran on fam14 training shapes.
- **The pre-gate prediction was made after the freeze and before any gate result** (ledger `model_prediction`, 17:01:15Z). The candidate was frozen, so the prediction could not feed back into it.
- **The candidate did not change after the opening.** Gate snapshot `r04-c1-gate` was built from commit `fa3eb73` after the freeze (job 3633681). Its plugin sha256 equals the development snapshot's (`81603906...`, `r04-c1-r1`). Every gate run used it.
- **Held-out split:** not opened, read or searched for in this round.
- **No shape lookup.** The rule is a property of the HLO: the concatenate of per-group dots, element types, compute capability, and the cost decision on the device description. The patch names no shape (`../../proposals/c1/integrity.md`).

## G8: no bypass

- **Inputs, config and model suite are unchanged since the freeze.** On 2026-12-03, every file listed in `freeze.json` (`inputs_sha256`, `config/experiment.json`, `model_suite_sha256`) hashed to its recorded value.
- **No local file under `tools/`, `config/`, `inputs/` or `tacc/` was modified after the freeze** (file times, checked on 2026-12-03).
  - Nothing under these folders was pushed to the cluster after the freeze. The only pushes were the gate's workload lists and `freeze.json`, all under `rounds/`.
- **The harness's `tensor_pipe_pct` column** reads the FP64 tensor pipe on the A100 (ledger `harness_note`, S6). It was noted, not changed, and no decision uses it.
- **Failed and incomplete steps are kept and reported:**
  - the S6 test failure (`test_grouped_dot_rewriter_test_rev1`, build-fix attempt 1);
  - the cancelled M1 GPU test, job 3633683;
  - the pending M5 re-measurement, job 3636047.
- **The patch only adds:** 1422 insertions and 0 deletions in 6 files. No test, verifier or check of XLA is removed or weakened. The cost decision can only prevent a rewrite.
