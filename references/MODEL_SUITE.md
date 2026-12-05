# Model suite

The model suite is a fixed set of whole networks. Every gate checks it for regressions (MERGE_GATE M2, M5 and M6), and Experiment 1 reports G(v) on it. The rule is the IREE part's (decided there on 2026-11-23), including the seeded group order, so both stacks walk the same list; which models are eligible is decided here, by XLA v1 on the A100. Parameters are in `config/experiment.json` → `model_suite`.

## 1. Source

KernelBench level 3, problems 1 to 50, at commit `423217d9fda9`. No problem is excluded because of the operators it contains.

## 2. Eligibility

Run once in S0, on v1 only, before any candidate exists. Each step runs in a capped scope and is recorded in the ledger.

| Check | Condition |
|---|---|
| E1 import | The fixed pipeline imports it (`tools/models.py prepare`): eval mode, inputs from the problem's `get_inputs()`, weights after `torch.manual_seed(0)`, torchax → jax → StableHLO with the weights as function arguments |
| E2 compile | XLA v1 compiles it on the A100 within 1800 s (compile-time autotuning included) |
| E3 correctness | v1 output passes the float64 oracle (PROTOCOL §3) |
| E4 memory | Host oracle ≤ 8 GiB and device ≤ 8 GiB at the problem's batch size. Otherwise halve the batch, at most 3 times; if it still does not fit, the problem is ineligible. The batch used is recorded. Device memory is `device_peak_mib` of v1's check run: `nvidia-smi` memory in use above its value before the run, with the XLA client's preallocation off for that run (`tools/run_workload.py` `check_env`; by default jax reserves 75% of the device's memory at start, which is what this value showed before the fix of 2026-11-25). The allocator grows in steps, so the value is an upper bound of the need |
| E5 cost | v1 launches ≤ 2000 kernels per forward pass |

- **Failing E2 or E3 at v1:** the model goes to `versions/v1/known_failures.json`. It is not timed and never blocks a merge. Every new version rechecks it; a version that makes it pass is reported as a capability gain.
- **Failing E1, E4 or E5:** the problem is ineligible and is recorded with the reason.

## 3. Selection

1. The problems are in 7 fixed architecture groups, each in a fixed seeded order (`config/experiment.json` → `model_suite.order`, drawn by `tools/draw_model_suite_order.py` before any check).
2. Walk each group's order and take the first 2 models that are eligible and pass E2 and E3. That gives at most 14 models.
3. A group with fewer than 2 such models contributes what it has. There is no backfill from other groups.
4. Write `inputs/model_suite.json` with the selected models, their batch sizes, and the known failures met along the way.
5. Never change the suite during the experiment.

Only needed problems are checked: walk each group's order, and stop the group once it has 2 models.

## 4. How the suite may be used

- **Allowed:**
  - blocking a merge (M2, M5, M6);
  - explaining a regression in the kernel review;
  - reporting G(v) in Experiment 1.
- **Not allowed:**
  - model-suite data is **not training evidence**;
  - triage, gap clustering and proposals may not cite model-suite timings or kernels as motivation for a change;
  - a proposal's `motivating_train_workloads` may list only pairing-table workloads of the current or earlier rounds.
- **Reports shown during rounds:** only cand/v_r and cand/v1 ratios per model, and the flagged kernels. Models have no expert reference, so the suite can show a change's effect, never a gap.
- **Final audit:** after the user releases the held-out set, `/xla-generalization-eval` lists, for every accepted patch, its motivating workloads and its changed model kernels. The user audits that list against the held-out set, and the result goes into the Experiment 3 report.
