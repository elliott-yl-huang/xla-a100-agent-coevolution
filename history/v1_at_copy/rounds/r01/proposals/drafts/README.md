# Drafts

Patch text written while the triage experiments of round r01 waited in the GPU queue (2026-11-25). A draft is
not a candidate: it has not been applied to the XLA clone, built or run, and it is not evidence of anything.
A candidate starts in S6, after the diagnosis (S4) and the design review (S5), in a branch `r01/cK-<slug>`,
and its patch is then recorded under `rounds/r01/candidates/cK/`.

- `c1-triton-sibling-mof.draft.patch`: sibling multi-output fusion of generic Triton fusions with outputs of
  one shape (paths relative to the XLA tree at v1, `git apply -p1`).
