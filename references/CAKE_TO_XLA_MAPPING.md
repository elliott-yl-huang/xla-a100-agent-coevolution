# CAKE → XLA: design traceability

Primary source: Ye et al., *CAKE: Compiler–Agent Co-Design for Frontier Kernel Evolution*, arXiv 2608.12629 (v1, Aug 2026). The framework is the one the IREE part of this project built (`docs/SKILL_DESIGN_JOURNEY.md`); this file states what it means on XLA.

## CAKE passages this design relies on

- **Figure 1:** inner kernel evolution, plus outer compiler-harness evolution that closes capability gaps. The workload reference and the target GPU stay authoritative.
- **Figure 2 and Appendix A:** a bottom-up loop: production kernels → identify a recurring abstraction or capability gap → revise the compiler → port and validate → repeat.
- **Section 3.2 and Figure 4:** two evidence paths:
  - production kernels and hardware specs reveal missing primitives, resources and lowerings;
  - failed candidates reveal missing verifiers, static checks or cost-model calibration.
  Compiler changes are corpus- and test-gated and go through **human merge gates**.
- **Section 4:** the workload reference is the stable authority; references are black-box baselines; evidence is routed to the right evolution target.
- **Appendix B.1:** principles P1–P8 (`IR_MODIFICATION_RUBRIC.md`).
- **Appendix C:** static checks are coverage-bounded; finding nothing is not proof of correctness.

## How the framework maps onto XLA

| CAKE | On XLA |
|---|---|
| Production expert kernels as the corpus | The A100 expert corpus (`inputs/expert_corpus_a100/`): 1,000 kernel units written for sm_80, in 10 batches; paired with XLA's output under one contract in `inputs/pairing_table.json` |
| Identify a recurring gap | `/xla-expert-triage`: mechanism difference, first divergent pass, cluster across ≥ 2 workloads |
| Revise the compiler (Cake IR) | Evolve **existing** XLA policies, analyses, passes or emitters (`XLA_INTEGRATION.md` §9); a new opcode only with evidence of reuse |
| Port and validate, human merge gate | `/xla-validation-gate`: merge gate M1–M7 against v_r and v1; the user approves |
| Repeat with the corpus growing | Rounds over corpus batches, with the cumulative regression suite (1117 deck slide 4) |

## Differences, and the research risk each carries

| CAKE | On XLA | Risk |
|---|---|---|
| Builds a specialized IR bottom-up | Evolves a mature compiler with one HLO IR and several decision points | Can degrade into autotuning or ad hoc coding. The M3 reach bar and the tuning-opportunity route guard against it |
| The agent writes the kernel schedule | XLA already **autotunes** tile configurations and chooses between vendor libraries and generated kernels at compile time | Many tile-level gaps are closed by XLA's own search; a patch that only adds configurations for seen shapes is tuning. Look for structural gaps: fusion, missing rewrites, emitter coverage |
| Frontier kernels are the baseline | XLA's own baseline often *is* a vendor kernel (cuBLAS, cuDNN) | Where v1 already calls a tuned library, an open-source expert may show no gap. Such families are regression checks, not training material |
| Kernel-level evaluation | Kernels plus whole models, a cumulative suite and a hidden held-out set | Small corpus. Results are reported per family, with CIs over workloads |

## What is not claimed

- That CAKE co-evolves a hierarchy of IR layers.
- That adding HLO opcodes is required for useful evolution.
- That XLA's defaults are worse than an agent's policy in general.
- That a kernel written for sm_80 is the fastest possible code on an A100: `tuned_for` says what it was written for; only the A100 measurement says how fast it is.
