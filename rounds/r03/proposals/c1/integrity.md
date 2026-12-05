# r03-c1 integrity

- **Evidence used:**
  - round r03's training workloads (fam11, 5) and its pairing (job 3621436);
  - experiments X1 to X3 on those workloads (job 3621871);
  - the deviceless dump of the same 3 modules at v3 (job 3622195);
  - the recorded v1 and v3 inputs of the cumulative suite and the models, for reach only, read and not timed;
  - the XLA source at v3.
- **Sealed and unread:** the round evaluation set (seed 20264124) is sealed, and the hidden held-out split was never read. The rule names no shape: every condition is a type, a structural property, a dimension's divisibility or bound, or a device capability.
- **No checks touched:** no harness, oracle, input or existing test is changed. The patch lifts no check, and the support probe can only prevent a rewrite.
- **IREE part:** nothing from it was read in this round.
