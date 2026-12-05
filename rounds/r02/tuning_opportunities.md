# Round r02 tuning opportunities (fam17)

| Id | Knob | Effect on the 4 timed training shapes (v2 / exp) | Verdict |
|---|---|---|---|
| T1 | `xla_gpu_force_conv_nhwc=true` | 0.80, 0.85, 0.97, 0.93 | **negative:** NHWC alone slows the FP32 SIMT convolutions. Do not try it again without tensor cores. |

No existing option permits TF32 under an explicit `operand_precision=HIGHEST`, and the frontend is fixed. So gap r02-g1 has no tuning route (`diagnosis.md` §8). Experiments X4, X4b and X5 are edited modules, not knobs.
