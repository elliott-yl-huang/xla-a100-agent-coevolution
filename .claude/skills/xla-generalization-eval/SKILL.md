---
name: xla-generalization-eval
description: Final evaluation after the last XLA version is frozen. Computes progressive gains G(v) for every accepted version against v1, retention and regression statistics, and, once the user releases the hidden held-out set, the generalization result of every version against v1, with token and active-time axes. Use only at the end of the experiment.
---

# Generalization evaluation (final only)

**Refuse to run unless both hold:**
- `STATE.json` says `stage: FINAL`;
- the last version is registered with `frozen: true` in `versions/`.

Nothing in this skill may change a compiler version, a gate or a threshold.

## Experiment 1: progressive gains

- Suite V: the fixed suite named in `config/experiment.json` (default: `suite/cumulative.json` plus the model suite, as of the final round).
- Re-measure v1, v2, …, v_N in one session with the same harness: cold primary, warm where the rule requires it. Every version is compiled fresh for this session with `--fresh-autotune`, so that no version inherits another's autotuning decisions.
- Compute:
  - S_i(v) = t_i(v1) / t_i(v);
  - G(v) = geomean over i of S_i(v), with a bootstrap 95% CI resampled over workloads.
- Also measure every retained candidate snapshot, rejected ones included, in the same session. Accepted candidates coincide with their versions.
- Plot G(v) against version, with the baseline at 1.0.
- Plot G(v) against cumulative evolution tokens (`all`; a second plot uses `uncached`) and against active evolve hours (`references/USAGE_ACCOUNTING.md` §6):
  - x for a version is its `registered_utc`, and for a candidate its `frozen_utc`, from `python3 tools/usage.py report --json final/usage.json`;
  - draw a step line through the accepted versions and the candidates as dots;
  - draw the `mixed` uncertainty band where it is not empty.
- Write the active-time table (the Table 2 analogue) to `final/active_time.md`. Per version and in total:
  - active evolve hours, with the `mixed` band;
  - evolution tokens (`all` and `uncached`);
  - elapsed wall-clock time, with Slurm queue waits listed separately;
  - accepted and rejected candidate counts.
- Plot worst slowdowns and regression counts separately.
- Report the autotune-noise floor: v1 compiled and measured twice in this session. A G(v) inside that floor is not a gain.

## Experiment 2: retention and regressions

For previously seen workloads at each version, report:
- the correctness pass rate;
- the fraction improved;
- the worst per-workload slowdown, against v1 and against the best accepted version;
- the rejected-patch count;
- the known-regression list;
- compile time per version (XLA compiles at run time; a version that compiles much slower is a cost).

## Experiment 3: generalization (hidden held-out)

1. Ask the user to release the held-out package. It holds families, contracts, shapes and seeds, and is stored outside this repository.
2. Copy it into `heldout/` only after the user confirms. Record its sha256.
3. Compile and run each held-out workload on **every version v1, v2, …, v_N** in this one session. Check against the oracle, then time with ABBA. Measuring every version is still one use of the held-out set: nothing is decided after it.
4. Report:
   - correctness on each version;
   - per-workload S_i(v_N);
   - G_heldout(v) for every version, plotted against cumulative evolution tokens and active hours, with the same x values as Experiment 1 (the Figure 6 analogue);
   - geomean with a bootstrap CI;
   - the worst slowdown;
   - results split into held-out shapes of training families and held-out families.
5. Workloads that fail at v1 but pass at v_N are reported as capability gains, not as speed ratios.
6. Exposure audit (`references/MODEL_SUITE.md` §4). For every accepted patch, list:
   - its motivating workloads;
   - the model-suite kernels it changed, each with its operator summary from the optimized HLO.

   Write the list to `final/exposure_audit.md`. Ask the user to mark which entries touch held-out families. Report the marked entries next to the held-out results; do not drop them.

The held-out results may not change anything. If anything is revised after this point, call this set validation and require a new untouched held-out set before any generalization claim.

## Output

Write `final/report.md`, `final/g_of_v.json`, `final/retention.json`, `final/heldout.json`, `final/usage.json`, `final/active_time.md`, plus the plots. Every number traces to raw files.
