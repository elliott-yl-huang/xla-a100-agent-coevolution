# Proposal c1: held-out integrity and no bypass (gates G7 and G8)

## G7. Held-out integrity

- The hidden held-out split was drawn before S0, blind, with `tools/corpus/draw_heldout.py` (record: `config/experiment.json` → `heldout`; the split's files are outside this repository). The agent has seen counts only and has not opened the split.
- The round-evaluation set is sealed: `rounds/r01/manifest.json` holds its seed, and `tools/suite.py make-eval` generates the shapes only after the candidate is frozen.
- The rule of c1 is stated on properties of the HLO graph (fusion kind, a common operand, equal output shapes, the cost model's estimate). It contains no shape, no size threshold and no workload name, and the patch adds no table.
- The evidence behind it is training evidence only: the four fam20 training shapes of this round.

## G8. No check is weakened, no test is changed

- The patch changes no existing test; it adds five to `multi_output_fusion_test.cc`.
- `TilingSpace::Create` keeps refusing a fusion with several roots ("TilingSpace does not support fusions with multiple roots") in every case v1 refuses, except one: a generic Triton fusion (backend kind `__triton`) whose roots have the same shape. For that case the code that runs is the same-shape path that upstream already has behind `xla_gpu_experimental_enable_same_shape_multi_output_fusion`; the refusal is a not-implemented gate, not a correctness verifier.
- `GetParallelTileSizes` still requires identical tile sizes for all outputs of such a fusion.
- Existing tests that expect the refusal were read (2026-11-25, v1 tree). Those with same-shape roots use loop fusions (`tiling_space_test.cc` `TwoOutputsEqualShapesParallelDims`, `tiling_from_block_parameters_test.cc` `FailsOnMultiOutputFusions` and `FailsOnSameShapeMultiOutputFusionsByDefault`, `tiled_hlo_test.cc` `SimpleFusion`). The three that use custom fusions have roots of different shapes (`fusion_emitter_device_test.cc` `BitcastReduceWithStride4Tiling`, `scheduling_test.cc` `VariadicAllGatherTileSpanningPeersIsRejected`) or no tuple root. None is affected by the change; T1 of `test_plan.md` runs the suites that hold them.
- Other custom fusions with several same-shape roots exist at v1 (sort, dynamic-slice, tensor-IR and phased-block-cluster fusions). The gate is keyed to the `__triton` kind so that they are treated as before.
- The oracle, the inputs and the harness are not touched by the candidate.
