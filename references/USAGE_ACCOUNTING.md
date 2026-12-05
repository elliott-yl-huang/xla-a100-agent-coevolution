# Token and time accounting

This file defines how tokens and time are recorded. They feed three outputs:
- a tokens-versus-performance plot like CAKE's Figure 5;
- an active-evolve-time summary, the time column of CAKE's Table 2;
- a held-out trajectory plot like CAKE's Figure 6.

These rules are the IREE part's (decided there on 2026-11-25, before any of its plots was drawn), so the two stacks' cost axes are comparable.

## 1. Source: the transcripts, never self-report

- **Where the numbers come from.** Tokens and time come only from the Claude Code session transcripts (JSONL): the `usage` of every assistant message, and the timestamps.
  - `tools/usage.py` reads them and prints aggregates only, never content.
  - No agent estimates or writes token counts or durations by hand.
- **Which transcripts:**
  - every session that works on the experiment, with its `subagents/` files;
  - for a coordinator session that runs the stages through subagents, that session's project directory.

  List them in `config/environment.json` as `transcripts_dirs`, or pass them with `--transcripts`.
- **Retention.** Claude Code deletes transcripts after `cleanupPeriodDays` (default 30 days without activity). So:
  - every checkpoint (§4) copies them to `transcripts_archive`, a local directory outside every repository;
  - the archive is never committed or pushed: transcripts hold the whole conversation;
  - `versions/usage/usage_ledger.jsonl` keeps the totals in case the archive is lost.

## 2. Tokens

Every call's four components are recorded separately:
- `input`: fresh input;
- `cache_create`: cache writes;
- `cache_read`: cache reads;
- `output`.

| Name | Definition | Use |
|---|---|---|
| `all` | input + cache_create + cache_read + output | **Primary axis**: CAKE's "input + output" |
| `uncached` | input + cache_create + output | Secondary plot. Most of `all` is cache reads, re-sent context |

## 3. What counts as evolution

Each call gets one category:

| Category | Contents | Counted in the evolution totals |
|---|---|---|
| `evolution` | All of S0–S10 and FINAL. Every run agent counts here completely. Coordinator work counts when it belongs to a stage: triage and addenda, launching and checking candidates, S9 integration, S10 | **Yes** |
| `framework` | Fixing or extending the skills, tools and rules (for example a harness-problem fix) | No; reported separately |
| `review_qa` | Explaining results or candidates to the user, answering questions | No; reported separately |
| `admin` | Publishing, pushing, repository chores, meeting preparation | No; reported separately |
| `mixed` | Backfilled periods that cannot be split | No. Reported as an uncertainty band: evolution alone is the lower bound, evolution + mixed the upper |
| `pre_run` | Before S0 | No |

**How a call gets its category:**
- **Labels.** `python3 tools/usage.py label <category> [--note …]` appends a label with the current UTC time to `versions/usage/labels.jsonl` (append-only).
- **Main session.** A call there belongs to the most recent label at or before its timestamp. With no label at all, it is `evolution`.
- **Subagents.** A subagent's transcript takes, as a whole, the label in force when it started.
- **When to label.** Whoever works in the main session labels each switch: to `review_qa`, `admin` or `framework` before such work, and back to `evolution` before stage work resumes.

## 4. Checkpoints

Run `python3 tools/usage.py checkpoint --event "<name>"` at each of these points:
- after each S8 decision;
- after each S9 registration;
- after each S10;
- after FINAL.

Each checkpoint:
- archives the transcripts;
- appends the cumulative evolution totals up to now to `versions/usage/usage_ledger.jsonl`.

Event times for the plots also come from the records themselves: every version's `registered_utc` and every candidate's `frozen_utc`.

## 5. Active evolve time

**Rule.** Per transcript, sort the entries by time. Sum the gaps between consecutive entries, **except a gap that ends with a human prompt or an automatic continuation after a usage-limit pause.** Those are waits for a person, such as an M7 decision, or for quota.
- A gap that ends with a tool result, a task notification or a subagent hand-back counts. A tool, a build or a run agent was working.
- **Slurm queue waits (XLA part).** A gap spent waiting for a queued job to start is not agent or compiler work. Record every job's submit, start and end time in the ledger (`sacct -j <id> --format=Submit,Start,End`), and report queue wait separately from run time. `tools/usage.py` cannot tell the two apart: until it can, active time on this cluster is an upper bound that includes queue waits.
- Intervals are merged across transcripts before they are measured, so concurrent agents are not counted twice.

**Reported per version, per round and in total:**
- active evolve hours (evolution), plus the band with `mixed`;
- elapsed wall-clock time, including the waits, for comparison.

## 6. The plots and the table

- **Figure 5 analogue**, `/xla-generalization-eval` Experiment 1:
  - x: cumulative `all` evolution tokens at each version's registration; a second panel uses active hours;
  - y: G(v) on suite V against v1;
  - a step line through the accepted versions, with each retained candidate snapshot as a dot at its freeze time;
  - a band where `mixed` periods exist.
- **Table 2 analogue:** per version and in total:
  - active evolve hours;
  - evolution tokens (`all` and `uncached`);
  - elapsed time;
  - accepted and rejected candidate counts.
- **Figure 6 analogue**, Experiment 3:
  - the held-out G(v) of every version v1…v_N against the same x axes;
  - every version is measured in the single held-out session.

## 7. Backfill

Label from the first stage on. If a period was not labelled as it happened, reconstruct its labels from the times of the user's prompts, mark them `"backfill": true` in `labels.jsonl`, and label turns that mixed stage work with other work `mixed`.
