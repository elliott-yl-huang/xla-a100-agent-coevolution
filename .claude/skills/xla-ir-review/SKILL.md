---
name: xla-ir-review
description: Review a proposed XLA HLO, emitter or compiler-policy change before implementation, using CAKE Appendix B's eight design principles, hard semantic gates, layer placement and evidence of reuse across the expert-paired corpus. Use for new or changed opcodes, fusion kinds, backend_config fields, verifiers, lowerings, capability additions, and policy changes beyond a local heuristic.
---

# IR and policy design review: speed never excuses unsoundness

Read `references/IR_MODIFICATION_RUBRIC.md`, `references/CAKE_TO_XLA_MAPPING.md`, `references/XLA_INTEGRATION.md` §9, the gap entry in `rounds/rNN/gaps.json` together with the record its `source` field names (`diagnosis.md` or a triage addendum), and the proposal (`templates/change_proposal.json` shape). The purpose is to reject weak abstractions **before** implementation.

## Review sequence

1. **Necessity.**
   - Show the minimal motivating HLO and the expert mechanism it should enable.
   - Give a serious alternative using an existing XLA construct: an existing HLO op or fusion kind, an existing pass with a changed predicate, a configuration table entry, an autotuner backend, or a debug option.
   - If existing constructs preserve the semantics and the analysis cheaply, recommend **no new opcode and no new fusion kind**.
2. **Semantic contract.** Cover:
   - types and layouts (`minor_to_major`), including sub-byte and 16-bit float types;
   - effects and aliasing;
   - numerical semantics, including accumulation precision and order, and whether the result is deterministic;
   - shape constraints, zero-element arrays and dynamic dimensions;
   - failure behavior;
   - target-dependent semantics and fallback.
   Name what information is lost, or committed early, at this point of the pipeline (for example: after layout assignment a pass must preserve physical layouts).
3. **Architecture and lowering.**
   - Give the feature requirements and the explicit gate: the device's compute capability and limits come from `se::DeviceDescription` (the A100 is compute capability 8.0: `mma.sync` and `cp.async`, no WGMMA, no FP8 tensor cores). Never gate on a GPU's name.
   - Cover every consumer of the construct: the HLO verifier, the fusibility predicates, the Triton support checks, the cost models, buffer assignment, the autotuner's fingerprint, and the hlo-opt pass registry.
   - **Serialized artifacts:** say whether the change touches `GpuExecutableProto`, `ThunkProto`, a custom-call target or a runtime-read `DebugOptions` field. If it does, XLA's GPU AOT compatibility rules apply (`docs/gpu_aot_compatibility.md` in the XLA tree), and the review must state how they are met.
4. **Capability additions** (for example, a missing lowering or an op the Triton emitter rejects):
   - show the minimized reproducer at v_r and the exact failing pass or check;
   - show that the fix is general for the type or op class, not tied to one workload;
   - show unsupported-target behavior: an explicit reject or the previous path, never a silent change of results.
5. **Autotuning.** State whether the change alters what the autotuner considers or how it ranks (`changes_autotuning`). If it does, the proposal must say how its effect will be separated from autotune noise (`references/MEASUREMENT.md` §9), and its gate runs with `--fresh-autotune`.
6. **P1–P8 scoring.**
   - Score each principle 0–4, with a linked artifact and a counterexample.
   - P4–P8 must each be ≥ 3 for a viable design.
   - Do not give a 4 for elegance.
7. **Hard gates G0–G8.**
   - Mark each `PASS`, `FAIL`, `UNKNOWN` or, for the execution-time gates G2, G3, G5 and G6 only, `PLANNED`, with an artifact.
   - `PLANNED` needs a specific, executable test plan in the gate's `plan` field: which tests, which shapes, what result counts as a failure.
   - Separate design-time evidence from execution-time evidence. A test that has not run is never `PASS`.
   - **G6 (hardware safety)** is never `PASS` at this stage on the strength of a triage experiment alone. A triage kernel can give right answers by luck and still race. Mark it `PLANNED`, with the thread-mapping and adverse-shape checks of the plan.
8. **Reuse and blast radius.**
   - Which families in the batch and the cumulative suite does the change touch?
   - What M3 reach do you predict?
   - Cover added LOC, extra passes, compile-time cost (autotuning time included), portability to other GPUs that XLA supports, and maintenance.
   - A one-workload win is L0 tuning.
9. **Decide** one of:
   - `REJECT_DESIGN`;
   - `REVISE_DESIGN`;
   - `READY_FOR_IMPLEMENTATION`.

   Never `MERGE`. A hard `FAIL` rejects. A gate still `UNKNOWN` means revise. A `PLANNED` gate with a specific plan does not block implementation; the validation gate re-scores the proposal at the final stage once the plan has run.

## Machine-readable support

```bash
python3 tools/score_ir_change.py rounds/rNN/proposals/<id>.json --stage design \
  --evidence-root rounds/rNN --json rounds/rNN/proposals/<id>.review.json
```

The scorer checks fields and computes the weighted summary: at the design stage, `READY_FOR_IMPLEMENTATION` needs S ≥ 3.0, every P4–P8 ≥ 3, G1 `PASS` or not applicable, and no gate `UNKNOWN`. Follow its decision; it is consistent with the rubric's design-stage scoring cap, so there is nothing to override. It does not prove that the reasons are true. Inspect each linked artifact yourself. A novel opcode's semantics need a human review before any merge.

## Never accept

- a construct whose main purpose is to bypass existing legality checks or hide target-specific assumptions;
- a rule keyed to exact shapes, or a configuration table row that only matches the shapes it was tuned on;
- a change that weakens a verifier, a numerics check of the autotuner, or a test.
