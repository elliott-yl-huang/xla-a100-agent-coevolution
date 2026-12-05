# r02-c1 test plan

- **T1, unit tests** (`xla_cc_test`, hardware independent).
  - `conv_tf32_exact_precision_test`, 9 cases:
    1. positive: transpose(convert(f16)) operands, HIGHEST → HIGH;
    2. negative: F32 parameters;
    3. negative: convert from F64;
    4. negative: one exact operand and one F32 operand;
    5. negative: BF16 source;
    6. negative: Volta;
    7. no change: precision already DEFAULT (returns false);
    8. positive: pad with a 0 constant;
    9. negative: pad with 0.1.
  - `layout_assignment_test`, 3 new cases on `CudaComputeCapability::Ampere()`:
    - an F32 cuDNN conv of exact operands at HIGH → NHWC `{3,1,2,0}`;
    - the same at HIGHEST → NCHW `{1,2,3,0}`;
    - F32 parameters at HIGH → NCHW.
  - The existing `layout_assignment_test` and the conv rewriter and canonicalizer tests must still pass.
- **T2, development check** (S6): `run_workload.py --steps check` with v_r and the candidate on all 5 fam17 training workloads, normal and scaled. Then a program identity check (`program_diff.py`) that fam01, fam20 and the 12 models compile to v_r's program. Their inputs contain no F16-fed convolution (`diagnosis.md` §7).
- **T3, what the candidate emits** on the largest and smallest fam17 training shapes:
  - optimized HLO shows `operand_precision={high,high}` and NHWC layouts;
  - the cuDNN kernel is a tf32 implicit-GEMM tensor-op kernel, and no TF32 Winograd or FFT kernel appears (design §2, limit); the same check is applied to every changed evaluation shape in the gate;
  - grid and block are read from the ncu record.
- **T4, repeatability:** the oracle check three times on fam17/1x154x154x40x16x5 and fam17/30x11x11x120x168x5; outputs bit-identical within a compile.
- **T5, the merge gate** M1 to M7 on the frozen candidate, with `--fresh-autotune` on every changed workload (the candidate changes autotuning).
