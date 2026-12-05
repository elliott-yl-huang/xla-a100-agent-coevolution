# r03/c1 integrity at the final stage (G7, G8)

Written 2026-11-29T18:01:20Z, from the records named here.

## G7: data tiers

- **Order.** Freeze 2026-11-29T11:09:48Z (`freeze.json`); evaluation set `../../eval_sets/seed20264124.json` (seed 20264124, sha256 `b3beac45...`) generated and opened at 11:10:22Z (ledger `open_eval_set`). Every candidate step before that used training workloads only.
- **The candidate did not change after the opening.** Gate snapshot `r03-c1-gate` was built from commit `423a76d` after the freeze; its plugin sha256 equals the development snapshot's (`c570a581...`). The redo after the c301-003 fault (ledger `harness_fix`, 15:14:25Z) used the same snapshot, the same opened set and the same sides.
- **Held-out split:** not opened, read or searched for in this round.
- **No shape lookup.** The rule is a property of the HLO (op pattern, element types, head dim, compute capability); the patch names no shape (`../../proposals/c1/integrity.md`).

## G8: no bypass

- **Inputs, config and model suite unchanged since the freeze:** at 18:01Z, each file listed in `freeze.json` (`inputs_sha256`, `config_sha256`, `model_suite_sha256`) hashes to its recorded value.
- **No file under `tools/`, `config/` or `inputs/` was modified after the freeze** (file times, checked at 18:01Z). The harness, the oracle and the tests the gate uses are those of the freeze.
- **Files changed after the freeze, all under `tacc/` (job scripts, not the harness):**
  - `tacc/candidate_s6.slurm` gained an optional `GPU_TESTS=1`, so that the existing GPU test target `//xla/service/gpu:nvptx_compiler_test_a100` can run for M1 (container with `--nv`, the test action outside the sandbox, the driver's and the venv's NVIDIA libraries on the library path). Unchanged when unset. It changes how a test is run, not what it checks.
  - `tacc/compile_diag.py` and `tacc/compile_diag.slurm` (new): the post-gate diagnosis of the compile hang. They write under `post_gate_diag/`, never into `artifacts/compile` or the gate's records.
- **Failed records were kept, not deleted:** the steps the c301-003 fault invalidated were moved to `runs_attempt1/`, `artifacts/compile_attempt1/` and `artifacts/checks_attempt1/` and are reported in `decision.md`.
- **The patch only adds:** 1842 insertions, 0 deletions; no test, verifier or check of XLA is removed or weakened. The support probe can only prevent a rewrite.
