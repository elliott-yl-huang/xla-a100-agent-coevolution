# r02-c1 integrity

- **Evidence used:** round r02's training workloads (fam17, 5), its pairing (job 3618341), the experiments X1 to X5 and X4b on those workloads, the recorded v2 inputs of the cumulative suite (reach only, read and not timed), and the XLA source at v2.
- **The round evaluation set (seed 20263124) is sealed.** The hidden held-out split was never read. The rule names no shape.
- **No harness, oracle, input or existing test is changed.** The patch lifts no check: it lowers HIGHEST to HIGH only where it proves the operands exact.
- **IREE part:** nothing from it was read in this round.
