# Candidate r02/c1: held-out integrity and no bypass at the final stage (gates G7 and G8)

Written at S7 for the final design re-score. It continues `../../proposals/c1/integrity.md` (design stage) with what happened between the design review and the gate. Times are UTC on 2026-11-28; record numbers are lines of `rounds/r02/ledger.jsonl`.

## G7. Held-out integrity

- **Hidden held-out split:** not opened. No file of it was read, printed or searched for in this round. Cluster results were pulled with a targeted rsync of `rounds/r02` only, because `tacc/sync.sh pull` also carries a held-out records directory.
- **Inputs:** only round r02's entries of `inputs/batches.json` and `inputs/pairing_table.json` were read (record 2).
- **Round evaluation set:** sealed until after the freeze, in this order:
  1. freeze of the candidate, 08:36:53 (record 33, `freeze.json`: commit `b2ac9ff5`, patch sha256 `be431b28...`);
  2. `tools/suite.py make-eval r02 --candidate c1`, 08:37:51 (record 35): 6 fam17 shapes, seed 20263124, file sha256 `30b4db5c...`;
  3. gate build of the frozen commit into snapshot `r02-c1-gate`, job 3619775 (record 36); its plugin has the sha256 of the development snapshot `r02-c1` (`841663f8...`), so what the gate measured is what S6 built and checked;
  4. the first gate jobs that read an evaluation shape, submitted at 08:39:00 (record 37).
- **The candidate did not change after the freeze.** No source edit, no rebuild from another commit, no option added to its gate runs other than the protocol's own (`--fresh-autotune`, and `--compile-repeat 2` for the rule-5 repeat, which only changes the compile key).
- **Nothing learned at the gate went back into the candidate.** The jobs after the freeze that are not gate steps (rule-5 repeat compiles, the timing of changed non-fam17 workloads, the three-run repeatability check) only measure the frozen snapshot.
- **Consequence for the rest of the round:** this evaluation set is now seen. A further candidate in round r02 would get a new set from the next seed offset.
- **Model suite:** used only as the gate uses it (M2, M5, M6) and for the conv-safety check (all 187 model convolutions keep HIGHEST). No model kernel or timing is cited in the diagnosis or the proposal.
- **IREE part:** nothing from it was read in this round (PROTOCOL §2).

## G8. No check weakened, no test changed, harness not fitted to the candidate

- **Tests:** the patch changes no existing test and adds 13 (10 for the pass, 3 for the layout condition). The 4 test targets of the test plan ran after the freeze with `--nocache_test_results` (jobs 3619776, 3619777, 3619782, 3619786; record 38), all executed and passing. Logs: `build_and_tests/`.
- **Oracle, tolerance rule, inputs, thresholds:** unchanged since S0 (`freeze.json` → inputs hashes). `tools/evaluate_gate.py` and `config/experiment.json` were not edited.
- **Harness changes made during the round**, both recorded, neither changes what passes or how anything is timed:
  1. 08:25:34, record 25, before the freeze: `tacc/candidate_s6.slurm` drops from the page cache every Bazel file over 1 MiB before each later step, not only files of the last 240 min. Cause: test steps were refused by the memory precheck of the 200G cap at 206.5 GiB available against 208 GiB. The cap was not changed.
  2. 10:37:29, record 41, after the freeze, while no job using `tools/` was running: `tools/run_workload.py` gains `--compile-repeat N` (only with `--fresh-autotune`). The repeat number enters the compile key, so a second compile is truly independent; for N = 1 the key text is unchanged, so every earlier record and cached compile keeps its key. Why: rule 5 of MEASUREMENT §9 needs a second pair of fresh compiles, and the tool silently reused the first ones (the invalid confirmation run `runs_confirm1`, record 42 and the corrections 44–45). It applies to every side alike and does not touch the oracle, the comparison or the timing.
- **Helper script outside `tools/`:** `$WORK/xla_a100/scripts_tmp/r02c1_repeat_runs.py` (test T4) runs the candidate's gate program three times with the check run's command and environment and compares the output bytes. It writes `repeat_runs.json` only; `evaluate_gate.py` does not read it.
- **Collection:** `gate_collect.py` reads one runs directory. The gate's checks and identities come from the first fresh pair (`runs/`); the timing of the changed non-fam17 workloads was taken in later jobs (`runs_t/`, `runs_t2/`) that reuse the same compiles by key. Program sha256 of every side was compared between `runs/` and the timing directories before they were combined (0 mismatches), so the timed programs are the gate's.
- **Mistakes recorded, not hidden:** the invalid confirmation run (reused compiles), a wrong hypothesis that the GEMM choice follows the plugin binary, a sloppy count in the first correction, and a timing job (3619867) whose time limit was too short for the models (record 48; its partial L3_29 files are kept and not used).
- **A failure was not hidden.** `fam20/2x8x417x417x128/normal` fails the oracle with v1, v2 and the candidate; it is v2's registered known failure and is excluded from M2 only by the gate's written rule.
