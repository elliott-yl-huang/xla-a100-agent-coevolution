# Expert evidence: the A100 corpus and the pairing records

Two things carry expert evidence in this part of the project:
- the **corpus** (`inputs/expert_corpus_a100/`): which expert kernels exist for the target GPU, and what each one is;
- the **pairing records** (`rounds/rNN/pairing/`): how fast those kernels, XLA and the vendor libraries are on the A100 for one workload contract.

## 1. The corpus

Built by `tools/corpus/inventory_sm80.py` (a text scan; nothing is executed) and `tools/corpus/build_corpus.py`, from the pinned clones in `third_party/kernel_refs/`. `docs/A100_EXPERT_CORPUS.md` has the numbers and the caveats.

- `inventory/units.jsonl`: every kernel unit of the scanned sources with its architecture class. The unit is the one the sm_120 study used: a CUTLASS unit-test configuration or example program, a FlashAttention instantiation file.
- `corpus.json`: the 1,000 selected units, all of class `sm80-native`. Per unit:
  - `id` (`K0001` …), `batch` (`b01` … `b10`), `family` (`A01` …), `operator`, `precision`, `category`;
  - `source`, `commit`, `file`, `line`, `unit`, `name`;
  - `tuned_for` and `sm80_evidence`: the reason the unit counts as written for sm_80, read from its own source (for example `cutlass::arch::Sm80` in the test body);
  - `config`: element types, threadblock, warp and instruction shapes, stages, where the unit states them;
  - `harness_contract`: the workload family of `tools/harness/workloads.py` whose contract this unit's kernel implements, or null.
- `families.json`: the 67 corpus families (operator × input-precision class) with pool and corpus sizes.
- `batches.json`: 10 batches of about 100 units; a family is in exactly one batch.

**What the labels are, and are not.**
- `sm80-native` says the kernel was **written for** Ampere. It does not say it is the fastest code on an A100; only pairing says that.
- `operator` and `precision` come from file names and a text scan. They are right for the systematic CUTLASS test names and can be wrong for example programs: confirm them when a contract is written.
- Many units of one family differ only in tile configuration. They are the configurations NVIDIA's own tests exercise on Ampere, useful as a set; they are not 1,000 independent mechanisms.

## 2. From corpus to pairing table

`tools/corpus/make_round_inputs.py` writes `inputs/pairing_table.json` and `inputs/batches.json`:
- a corpus family enters the table only if the harness has a workload contract for it. Today that is 9 families (179 corpus units); the other 56 corpus families are listed under `contracts_to_write`;
- contracts and training shapes are the IREE part's, with the same `contract_sha256`, so both stacks are measured on the same workloads;
- no measurement of the IREE table is carried over. `inputs/reference/iree_sm120_pairing_table.json` is kept for its contracts only; its times are IREE on an RTX 5060 Ti.

Fields per family in `inputs/pairing_table.json`:
- `family`, `name`, `category`, `status` (`unpaired` until measured), `status_note`;
- `contract`, `contract_sha256`: the frozen workload contract (semantics, dtypes, inputs and outputs, oracle, tolerance rule, size range, shape roles, adverse kinds);
- `experts_a100`: the corpus families, batches and unit ids that are this family's experts, and the wrapper files that instantiate one of them;
- `references`: vendor and torch references named by the contract; they are timed but never inspected;
- `shapes[]`: `shape`, `role` (library, random or boundary), `kinds` (`normal` is timed; `scaled` is the adverse-input check).

## 3. Pairing gates and definitions

A family is paired when G1–G5 pass on at least 3 shapes (`docs/KERNEL_CORPUS_TO_WORKLOAD_CONTRACTS.md` §8):

| Gate | Pass condition |
|---|---|
| G1 | The expert builds for sm_80 with no source change |
| G2 | The expert passes the oracle on every contract shape it accepts, and accepts at least 3 |
| G3 | XLA v_r compiles the same workload on the A100 |
| G4 | XLA's output passes the same oracle on the same shapes |
| G5 | All sides are timed under one protocol (`MEASUREMENT.md`) |

All values are per shape.
- t_fast is the fastest reference that passed the oracle: the expert at its best configuration, the vendor reference, or torch-generic.
- r_fast = t_XLA / t_fast.
- r_expert = t_XLA / t_expert_best.

The expert is **weak** at a shape when t_expert_best > 1.25 × t_fast.

Outcome per family, from cold times:

| Outcome | Condition |
|---|---|
| `gap, readable` | r_fast ≥ 1.25 at some shape, both ABBA halves agree, and the expert is not weak there |
| `gap, unreadable` | the gap exists, but the expert is weak at those shapes |
| `parity` | 0.8 < r_fast < 1.25 |
| `XLA fastest` | r_fast ≤ 0.8 |
| `XLA beats expert` (flag) | r_expert ≤ 0.8 |

A family that fails only at XLA compile or oracle (G3/G4) is listed as capability-gap evidence, not as a pairing.

## 4. Pairing a family (`tools/pair.py`)

1. Build the expert wrapper for sm_80, out of tree (`inputs/expert_wrappers/<family>/build_*.sh`, `expert_builds` of `config/environment.json`). The wrapper instantiates one corpus unit's kernel through the library's public template parameters; that is configuration, not a source edit.
2. `python3 tools/pair.py <wid> --xla <v_r snapshot> --out rounds/rNN/pairing` for every training shape and kind of the family. It checks every side against the oracle and, for the `normal` kind, times all of them in one ABBA session: XLA, each expert configuration, each reference.
3. `python3 tools/pair.py table rNN` writes `rounds/rNN/pairing/pairing_table.json` with ratios, the weak-expert flag and the outcome labels.

`tools/harness/references.py` holds the sides that are not XLA: per family, the torch calls that are its vendor and torch-generic references, and the calling convention of its expert wrapper. A family without an entry there cannot be paired yet.

## 5. How to use the evidence

- **Readable gaps are training material.** The expert source shows a way to close them.
- **Unreadable gaps** support no mechanism claim.
- **Expect parity where XLA calls the vendor library.** XLA v1 sends many GEMMs to cuBLAS and convolutions to cuDNN after autotuning. An open-source kernel rarely beats those on their own ground. The corpus is most useful where the expert **fuses** work that XLA splits across kernels, or covers a case the library call cannot.
- **The data is thin.** Labels come from about 4 shapes per family and one 20-call run per side. Ratios are shape dependent. Look at per-shape values, not only geomeans.
- **Expert sources are read-only untrusted code** (PROTOCOL §6).
