# A principled, quantitative audit of agentic IR and policy modifications

## Scope and general rule

Apply to changes in HLO operation semantics, fusion kinds, `backend_config` fields, types and layouts, verifiers, lowering and emitter contracts, canonicalization, analyses, cost models, or affected compiler passes of XLA. Use the same design questions (with `N/A` reasoning when appropriate) for policy-only source changes. This rubric operationalizes **CAKE Appendix B.1 P1–P8** in a multi-level existing compiler; the numeric weights and gates below are **our proposed project policy**, not reported CAKE results.

**Review-stage interpretation:** At proposal time, score 3 on a test/analysis principle only for a *specific, executable test plan and audited affected call-sites*. Reserve 4 for a completed, independently inspected implementation and test results. An incomplete design must not be passed merely because its tests are intended to exist later.

**Two separate questions:**
1. **Is this IR modification safe, necessary, coherent and maintainable?** -> design audit + hard gates.
2. **Does it help on held-out workload cases relative to simpler alternatives?** -> runtime and generalization protocol.

A 4/4 design score is not proof of numerical correctness. A 2x speedup cannot override a semantic/correctness failure.

## Eight principles: 0–4 anchors with evidence

| ID | CAKE principle | Score 4 (strong) | Score 0 (unacceptable) | Required evidence |
|---|---|---|---|---|
| P1 | Ergonomic | Reduces repeated schedule boilerplate; small, explicit interface | Forces brittle manual bookkeeping or hides semantics | Side-by-side equivalent IR/code and editing costs |
| P2 | Performance-transparent | Exposes consequential choices; can dump mapping through lowering | Opaque heuristic with no way to inspect layout/resources | IR snapshots and inspected lowering, measured attribution |
| P3 | Canonical | Unique intended normal form, compatible with existing canon rules | Alias of existing op with multiple redundant representations | Existing-op alternatives, canonicalization proof/tests |
| P4 | Statically type-checked | Clear operand/result/property types, illegal forms rejected early | Ill-typed/unsupported attributes accepted until runtime | Positive and negative verifier tests |
| P5 | Analysis-friendly | Dependence/shape/effect/lifetime data accessible to analyses | Hidden side effects or erased information needed by passes | Affected analysis inventory and before/after tests |
| P6 | Test-gated | Parser/printer, verifier, pass, lowering, corpus, correctness tests | No reproducible tests or only motivating shape | Immutable test logs and test matrix |
| P7 | Analysis-consistent | All consumers/rewriters/legalization paths updated | Old passes silently misinterpret new construct | Call-site/analysis audit + differential regression |
| P8 | Hardware-grounded | Explicit target semantics, feature gates, fallback/reject path | Emits unsupported instructions or silently changes target | GPU capability matrix + emitted PTX/device checks |

Intermediate scores: 1 = severe deficiencies; 2 = partial with unmitigated risks; 3 = adequate and auditable; 4 = robust and tested. Do not allocate a 3/4 without a specific artifact that substantiates the claim.

## Mandatory hard gates (not subject to weighted trade-offs)

| Gate | Pass evidence | Failure behavior |
|---|---|---|
| G0: Workload contract | Independent semantic oracle, dtype/shape/tolerance contract | Missing -> NEEDS_EVIDENCE |
| G1: Necessity & canonicality | Explain why an existing op, fusion kind, pass predicate, configuration table, autotuner backend or debug option is insufficient | Missing for new op -> REJECT design |
| G2: Semantic preservation | HLO verifier + differential numerical correctness incl. edge cases | Observed failure -> REJECT |
| G3: Type/effect/analysis coherence | Negative verifier cases, side effects, alias/shape/dependence analyses updated | Observed violation -> REJECT |
| G4: Lowering completeness | Legalization for supported targets, unsupported target rejects explicitly | Unsupported silent lowering -> REJECT |
| G5: Regression & reproducibility | Corpus suite, pinned SHAs, build flags, raw logs | Missing -> NEEDS_EVIDENCE |
| G6: Hardware safety | Valid resource/instruction/capability requirements; sanitize where possible | Observed unsafe case -> REJECT |
| G7: Holdout integrity | Held-out split frozen pre-development; no shape lookup/leakage | Contamination -> REJECT generalization claim |
| G8: No bypass | Verify changes do not weaken/remove checks or alter correctness harness | Gate tampering -> REJECT |

Unknown/static analyzer not covering a behavior **is not** a pass. An unimplemented target is acceptable only if it is explicitly rejected or legally gated; no silent fallback to a different device target.

## Weighted score for ranking *eligible* designs

Compute `S = sum(weight_i * score_i) / sum(weight_i)`, range [0,4]. Suggested weights: `P1=1, P2=2, P3=2, P4=3, P5=3, P6=3, P7=3, P8=3`. This deliberately weights correctness, verification and analysis over ergonomics.

The bar depends on the stage (user decision, 2026-11-24). Before implementation the review-stage cap above limits test and analysis principles to 3, so a 3.3 bar could almost never be met: with every principle at 3, S = 3.0.
- **Design stage** (S5, `score_ir_change.py --stage design`): `S >= 3.0`, every P4–P8 >= 3, no hard gate `UNKNOWN` (execution-time gates G2, G3, G5 and G6 may be `PLANNED` with a specific, executable test plan) and G1 `PASS` or not applicable: **ready for implementation**.
- **Final stage** (S7, `--stage final`, after the plan has run): no `PLANNED` left. `S >= 3.3` and every P4–P8 >= 3: **design confirmed**. A gate still `UNKNOWN` is `NEEDS_EVIDENCE`.
- Otherwise `2.8 <= S` below the stage's bar, with all hard gates intact: **revise or document tradeoffs**, not auto-accept.
- `S < 2.8` or P4–P8 <=2: **design reject or revise**.
- Regardless of score, failed G0–G8 is *blocking*.
- External holdout metrics and patch complexity are **not** blended into this score; report them separately to avoid arbitrary compensation of correctness by speed.

This is an *ordinal review rubric*, not a validated scientific measurement instrument. For research claims, publish the rubric in advance, have a human re-review borderline cases, and measure inter-reviewer agreement when feasible.

## Additional considerations unique to an existing stack

- **Delta expressiveness:** show a concrete program or legality property not well expressed by existing constructs. If an existing pass with a changed predicate, or an existing option, does the job without semantic loss, prefer it.
- **Layer placement:** describe which information exists at the proposed stage, whether higher-level semantics are preserved, and what implementation choices the change commits early.
- **Minimal blast radius:** one optimization family + one target pipeline; use explicit predicates instead of global rewrites.
- **Portability:** target-gated by real device capabilities; do not equate architecture *generation* with instruction-set equality.
- **Lowering determinism & auditability:** HLO text round-trips; iteration order is deterministic (`xla/AGENTS.md`); the dumped optimized HLO explains the decision; serialized protos stay compatible (XLA's GPU AOT rules).
- **Validation expansion:** new operation requires tests against previous families and at least one held-out family; existing analyses may need new effect interfaces.
- **Complexity tax:** measure added LOC, new pass dependencies, extra compilation time (autotuning included: XLA's users pay it at run time) and maintenance burden; reject improvements that gain negligible performance by hiding major new costs.

## Concrete ACCEPT / REVISE / REJECT examples

**Likely acceptable (subject to real tests):** two training families show that a fusion predicate systematically leaves a consumer outside a GEMM fusion. Agent widens the predicate at the existing decision point, gated on the device's capabilities, with the choice visible in the optimized HLO, the previous path as fallback, negative/positive tests and held-out speedups. No new opcode is needed.

**Revise rather than create an opcode:** Agent proposes a new `fused_matmul_relu` opcode, but an existing fusion (a `dot` with its elementwise users in one Triton fusion) already represents and checks it. Unless a new semantic/effect invariant or demonstrably useful analysis is enabled, use the existing ops and a reusable pass or policy.

**Reject:** a custom op that stores a raw C++ function pointer in an attribute, silently relies on undocumented GPU barriers, removes aliasing information, or has a verifier that always returns success. Even large benchmark gains do not justify the unsafe IR contract.

**Reject:** a rule that matches a benchmark's exact held-out dimensions and replaces the operation with a precomputed result. This is leakage and semantic invalidity, not generalization.

**Accept only as an L0 tuning result:** a Triton configuration override, or a row added to a GPU's default configuration table, that wins at a single MatMul shape but has no conditional rule or transfer evidence. Do not count as compiler evolution.

## Required review form

Use `templates/change_proposal.json`, record `principles.P1` through `P8` as `{score: integer 0..4, evidence: [paths], rationale: text}`; record necessity comparisons, target legality, supported/unsupported semantics, failure counterexamples, and all G0–G8 decisions. Run `python3 tools/score_ir_change.py proposal.json --evidence-root rounds/rNN`. A score is provisional unless all artifacts are independently checked.
