#!/usr/bin/env python3
"""Split the 250-unit selection of the v2 run into 5 batches of 50, one batch per round.

  python3 -I tools/corpus/make_v2_batches.py            # writes inputs/expert_corpus_a100/top250/batches_v2.json

Reads   inputs/expert_corpus_a100/top250/selection.json   (tools/corpus/select_top250.py)
Writes  inputs/expert_corpus_a100/top250/batches_v2.json

The rule (the user's request of 2026-11-26: "split these 250 kernels into 5 batches"):
- a batch is a theme, so that one round looks at one kind of kernel and its gaps can be reused
  inside the round; the themes follow how the kernels are used in a model:
    B1 transformer forward: attention prefill and decode, and the fused patterns of a transformer
       block (GEMM + softmax, GEMM + LayerNorm + GEMM, head permute, dual GEMM / SwiGLU, MoE-style
       gather-GEMM-scatter);
    B2 training backward: attention backward, conv data gradient and weight gradient (2-D and 3-D);
    B3 convolution forward: 2-D, 3-D, transposed, depthwise, grouped, small-channel, int8/int4,
       fused bias and fused mainloop, fp16 back-to-back convolutions;
    B4 dense GEMM: every precision (fp16, bf16, tf32, fp32, fp64, int8, int4), tile shapes and
       schedules (split-K, sliced-K, stream-K, grouped), GEMM epilogue and operand reductions;
    B5 beyond dense GEMM: mixed-input (quantized-weight) GEMM, 2:4 and block sparse, complex,
       BLAS-3 (triangular, symmetric, rank-k), back-to-back GEMM fusions, int8 back-to-back fusions,
       gather-scatter convolution;
- a corpus family stays in one batch, with these stated exceptions (each moves a unit to the
  batch whose theme it belongs to, and together they make every batch exactly 50):
    A52 (CUTLASS example 41): the variable-length forward goes to B1, the backward to B2;
    A24 (conv2d data gradient): its three transposed-convolution units (Deconv2d), which a model
        uses as a forward layer, go to B3 with A25 (example 34, transposed conv2d);
    A41 (example 13, fp16 back-to-back): the two two-convolution units go to B3, the three
        two-GEMM units to B5 (A42, the int8 back-to-back units, stays whole in B5);
    A46 (wgrad mainloop fusion) goes to B3 with its mechanism twin A45 (fprop mainloop fusion);
    A44 (GEMM + operand reduction) goes to B4 with the dense GEMM epilogues;
    A48 (gather-GEMM-scatter) goes to B1 (the MoE dispatch pattern), A54 (gather-scatter
        convolution, CuTe) to B5.
- rounds run in batch order: r01 = B1, ..., r05 = B5. B1 goes first because attention is where
  round 1 of v1 measured XLA furthest behind the expert, and its expert libraries are partly
  built already.
Nothing here reads a timing; the split uses only the selection's family, operator and name fields.
"""
import collections
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
SEL = os.path.join(REPO, "inputs", "expert_corpus_a100", "top250", "selection.json")
OUT = os.path.join(REPO, "inputs", "expert_corpus_a100", "top250", "batches_v2.json")

THEMES = {
    "B1": "transformer forward: attention prefill and decode, and the fused patterns of a transformer block",
    "B2": "training backward: attention backward, convolution data and weight gradients",
    "B3": "convolution forward: 2-D, 3-D, transposed, depthwise, grouped, small-channel, int8/int4, fused",
    "B4": "dense GEMM: every precision, tile shape and schedule, GEMM epilogue and operand reductions",
    "B5": "beyond dense GEMM: mixed-input, sparse, complex, BLAS-3, back-to-back GEMM fusions",
}
BY_FAMILY = {
    "B1": ["A02", "A03", "A47", "A48", "A49", "A50", "A51", "A53"],
    "B2": ["A01", "A23", "A24", "A32", "A33", "A34", "A35", "A37"],
    "B3": ["A25", "A26", "A27", "A28", "A29", "A30", "A36", "A38", "A39", "A40", "A43", "A45", "A46"],
    "B4": ["A44", "A55", "A56", "A57", "A58", "A59", "A60"],
    "B5": ["A11", "A12", "A13", "A16", "A18", "A20", "A21", "A22", "A42", "A54", "A62", "A63", "A64", "A65", "A66", "A67"],
}
# unit-level exceptions: (unit name, batch, reason)
BY_UNIT = [
    ("fused_multihead_attention_variable_seqlen", "B1", "A52 split by direction: the forward goes to the forward batch"),
    ("fused_multi_head_attention_backward", "B2", "A52 split by direction: the backward goes to the backward batch"),
    ("fused_two_convs_f16_sm80_rf", "B3", "A41 split by operator: back-to-back convolutions go to the convolution batch"),
    ("fused_two_convs_f16_sm80_shmem", "B3", "A41 split by operator: back-to-back convolutions go to the convolution batch"),
    ("fused_two_gemms_f16_sm80_rf", "B5", "A41 split by operator: back-to-back GEMMs go to the GEMM-fusion batch"),
    ("fused_two_gemms_f16_sm80_shmem", "B5", "A41 split by operator: back-to-back GEMMs go to the GEMM-fusion batch"),
    ("fused_two_gemms_grouped_f16_sm80_rf", "B5", "A41 split by operator: back-to-back GEMMs go to the GEMM-fusion batch"),
]
DECONV = ("B3", "A24 transposed-convolution unit (Deconv2d): a forward layer in a model, so the convolution-forward batch")


def assign(u):
    for name, b, why in BY_UNIT:
        if u["name"] == name:
            return b, why
    if u["family"] == "A24" and "Deconv" in u["name"]:
        return DECONV
    for b, fams in BY_FAMILY.items():
        if u["family"] in fams:
            return b, None
    raise SystemExit(f"unit {u['id']} ({u['family']}) has no batch")


def main():
    raw = open(SEL, "rb").read()
    units = json.loads(raw)["units"]
    if len(units) != 250:
        raise SystemExit(f"expected 250 selected units, found {len(units)}")
    batches = collections.defaultdict(list)
    moved = []
    for u in sorted(units, key=lambda u: (u["family"], u["id"])):
        b, why = assign(u)
        batches[b].append(u)
        if why:
            moved.append({"id": u["id"], "family": u["family"], "name": u["name"], "batch": b, "why": why})
    sizes = {b: len(v) for b, v in sorted(batches.items())}
    if sorted(sizes.values()) != [50] * 5:
        raise SystemExit(f"batch sizes are not 5 x 50: {sizes}")
    out = {
        "written_by": "tools/corpus/make_v2_batches.py",
        "selection_sha256": hashlib.sha256(raw).hexdigest(),
        "rule": __doc__.split("The rule", 1)[1].split("Nothing here reads", 1)[0].strip(),
        "rounds": {f"r{i:02d}": f"B{i}" for i in range(1, 6)},
        "moved_units": moved,
        "batches": [],
    }
    for b in sorted(batches):
        us = batches[b]
        out["batches"].append({
            "batch": b, "round": f"r{int(b[1:]):02d}", "theme": THEMES[b], "n_units": len(us),
            "by_category": dict(collections.Counter(u["category"] for u in us)),
            "by_family": {f: n for f, n in sorted(collections.Counter(u["family"] for u in us).items())},
            "by_unit_kind": dict(collections.Counter(u["unit"] for u in us)),
            "by_source": dict(collections.Counter(u["source"] for u in us)),
            "units": [{"id": u["id"], "family": u["family"], "operator": u["operator"], "unit": u["unit"], "name": u["name"],
                       "file": u["file"], "mechanisms": u["selection"]["mechanisms"],
                       "math_class": u["selection"]["kernel_info"].get("math_class")} for u in us],
        })
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print(json.dumps({"sizes": sizes, "moved": len(moved),
                      "categories": {b["batch"]: b["by_category"] for b in out["batches"]}}, indent=1))


if __name__ == "__main__":
    main()
