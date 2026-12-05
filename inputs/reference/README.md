# Reference material from the IREE part

`iree_sm120_pairing_table.json` and `iree_sm120_batches.json` are the IREE part's `inputs/pairing_table.json` and `inputs/batches.json` (its `main` branch at `ee739c23`), unchanged.

They are here for one reason: the **workload contracts**. `tools/corpus/make_round_inputs.py` copies each contract and its training shapes into this part's `inputs/pairing_table.json`, with the same `contract_sha256`, so that XLA and IREE are measured on the same workloads.

Everything else in these files (times, ratios, labels, gate results, expert `tuned_for` notes) describes IREE on an RTX 5060 Ti. It says nothing about XLA on an A100 and must not be read as evidence in this part (`references/PROTOCOL.md` §2).
