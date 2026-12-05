# v1's records as they were when v2 was copied (2026-11-26, about 01:55 CST)

v2 is a copy of `26_fall_mlsys_final_project_xla/` (v1). These are v1's round-1 records, its STATE.json
and its round inputs, moved here so that v2's own rounds start clean. They are v1's, not v2's.

- `inputs/batches.json`, `inputs/pairing_table.json`: v1's round inputs, regenerated in v1 WITHOUT the
  hidden held-out families. Moved here unopened. **Do not open them**: comparing them with the corpus
  would show which families v1 holds out (references/PROTOCOL.md section 2). v2 builds its own round
  inputs from the 250-unit selection (`inputs/expert_corpus_a100/top250/`).
- `rounds/r01/`, `STATE.json`: v1's round 1 up to its S8 stop, at copy time. v1 kept going after the copy.
