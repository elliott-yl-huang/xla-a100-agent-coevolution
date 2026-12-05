#!/usr/bin/env python3
"""Select the A100 expert corpus (1,000 kernel units) and cut it into batches.

  build_corpus.py [--inventory inputs/expert_corpus_a100/inventory/units.jsonl]
                  [--out inputs/expert_corpus_a100] [--total 1000] [--batches 10] [--seed 20261124]

Input: the static inventory written by tools/corpus/inventory_sm80.py. Rules, all deterministic:

1. Pool. Only class "sm80-native" units, and only whole kernels: CUTLASS device kernels and
   example programs, and FlashAttention instantiations. Warp-level, threadblock-level and CuTe
   component tests stay in the inventory but are not kernels.
2. Family. One operator semantics plus one input-precision class
   (docs/KERNEL_CORPUS_TO_WORKLOAD_CONTRACTS.md section 5.1). Layouts, tile shapes and f16 vs
   bf16 do not make a new family.
3. Selection. Every example program is kept. Within a family, units are ordered so that distinct
   kernel configurations (element types, tile shapes, stages) come first, then by a seeded
   shuffle. Each family gets at most CAP units, with CAP the largest value for which the total
   does not exceed --total; the remainder is filled one unit per family, largest families first.
4. Batches. A family belongs to exactly one batch, so its shapes can follow the training and
   evaluation tiers of references/PROTOCOL.md section 2. Families are dealt to the batch with the
   fewest units so far, taken in an order that rotates over operator categories. Families larger
   than a batch are split into consecutive batches (marked "family_continues").

Writes corpus.json (the selected units with ids K0001...), batches.json, families.json and
pool_summary.json. Re-running with the same inputs gives the same files.
"""
import argparse
import collections
import hashlib
import json
import os
import random

CATEGORY = [("attention", "attention"), ("conv3d", "conv"), ("conv2d", "conv"), ("structured-sparse", "sparse_gemm"),
            ("rank-", "blas3"), ("triangular", "blas3"), ("symmetric", "blas3"), ("complex", "gemm_complex"),
            ("mixed-precision", "gemm"), ("gemm", "gemm"), ("fusion", "fusion")]
# harness family (tools/harness/workloads.py) whose contract matches a corpus family, where one exists
CONTRACT = {("gemm", "16-bit float"): "fam01", ("gemm", "f32"): "fam04",
            ("conv2d forward", "16-bit float"): "fam17", ("conv2d data gradient", "16-bit float"): "fam19",
            ("attention forward (prefill)", "16-bit float"): "fam11",
            ("attention forward, split-KV (decode)", "16-bit float"): "fam09",
            ("attention backward", "16-bit float"): "fam20"}
# example programs with their own contract in the harness
EXAMPLE_CONTRACT = {"24_gemm_grouped": "fam14", "35_gemm_softmax": "fam16", "34_transposed_conv2d": "fam19",
                    "16_ampere_tensorop_conv2dfprop": "fam17", "47_ampere_gemm_universal_streamk": "fam01"}
FUSION_EXAMPLES = ("13_two_tensor_op_fusion", "23_ampere_gemm_operand_reduction_fusion", "25_ampere_fprop_mainloop_fusion",
                   "26_ampere_wgrad_mainloop_fusion", "35_gemm_softmax", "36_gather_scatter_fusion",
                   "37_gemm_layernorm_gemm_fusion", "41_fused_multi_head_attention", "45_dual_gemm",
                   "59_ampere_gather_scatter_conv", "17_fprop_per_channel_bias", "39_gemm_permute")


def precision(r):
    els = r.get("file_elements") or r.get("elements") or []
    s = set(els)
    if r["operator"].startswith("complex") or s & {"cf32", "cf64"}:
        return "complex"
    if "quaternion" in r["file"]:
        return "quaternion"
    ints, f16 = s & {"s8", "u8", "s4", "u4", "b1"}, s & {"f16", "bf16"}
    if ints and f16:
        return "mixed integer and 16-bit float"
    if ints:
        return "integer"
    if f16:
        return "16-bit float"
    if "tf32" in s:
        return "f32 on TF32 tensor cores"
    if "f64" in s and "f32" not in s:
        return "f64"
    if "f32" in s:
        return "f32"
    if "f64" in s:
        return "f64"
    return "not stated in the unit"


def family_of(r):
    op = r["operator"]
    if r["unit"] == "example program":
        ex = r["file"].split("/")[1]
        if ex in FUSION_EXAMPLES:
            return (f"fusion example: {ex}", precision(r))
    return (op, precision(r))


def category(fam):
    for key, cat in CATEGORY:
        if key in fam[0]:
            return "fusion" if fam[0].startswith("fusion example") else cat
    return "other"


def config_key(r):
    return json.dumps([r.get("file_elements") or r.get("elements"), r.get("threadblock_shape"), r.get("warp_shape"),
                       r.get("stages"), r.get("head_dim"), r.get("causal"), r.get("variant")])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--inventory", default="inputs/expert_corpus_a100/inventory/units.jsonl")
    ap.add_argument("--out", default="inputs/expert_corpus_a100")
    ap.add_argument("--total", type=int, default=1000)
    ap.add_argument("--batches", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261124)
    a = ap.parse_args()
    rows = [json.loads(ln) for ln in open(a.inventory)]
    pool = [r for r in rows if r["class"] == "sm80-native" and r["layer"] in ("device kernel", "example program")]
    fams = collections.defaultdict(list)
    for r in pool:
        fams[family_of(r)].append(r)
    # order inside a family: examples, then one unit per distinct configuration, then the rest; seeded
    ordered = {}
    for fam, rs in fams.items():
        rng = random.Random(f"{a.seed}:{fam[0]}:{fam[1]}")
        rs = sorted(rs, key=lambda r: (r["file"], r["line"], r["name"]))
        rng.shuffle(rs)
        ex = [r for r in rs if r["unit"] == "example program"]
        seen, first, rest = set(), [], []
        for r in rs:
            if r["unit"] == "example program":
                continue
            k = config_key(r)
            (rest if k in seen else first).append(r)
            seen.add(k)
        ordered[fam] = ex + first + rest
    order = sorted(ordered, key=lambda f: (-len(ordered[f]), f))

    def total_at(cap):
        return sum(max(min(len(ordered[f]), cap), sum(r["unit"] == "example program" for r in ordered[f])) for f in order)

    cap = max(c for c in range(1, max(len(v) for v in ordered.values()) + 1) if total_at(c) <= a.total)
    take = {f: max(min(len(ordered[f]), cap), sum(r["unit"] == "example program" for r in ordered[f])) for f in order}
    left = a.total - sum(take.values())
    while left > 0:
        grew = False
        for f in order:
            if left > 0 and take[f] < len(ordered[f]):
                take[f] += 1
                left -= 1
                grew = True
        if not grew:
            break
    # batches: whole families, least-filled batch first, rotating over categories
    cats = collections.defaultdict(list)
    for f in order:
        cats[category(f)].append(f)
    rot, names = [], sorted(cats, key=lambda c: -sum(take[f] for f in cats[c]))
    while any(cats.values()):
        for c in names:
            if cats[c]:
                rot.append(cats[c].pop(0))
    size = a.total // a.batches
    batches = [{"batch": f"b{i + 1:02d}", "families": [], "n": 0} for i in range(a.batches)]
    assign = []
    for f in rot:
        n, off = take[f], 0
        while n > 0:
            b = min(batches, key=lambda x: (x["n"], x["batch"]))
            k = min(n, max(size - b["n"], 1)) if n > size else n
            if b["n"] + k > size and b["n"] > 0 and n <= size:
                k = n  # a family that fits a batch stays whole, even if the batch runs a little over
            b["families"].append({"operator": f[0], "precision": f[1], "units": k, "family_continues": n - k > 0})
            b["n"] += k
            assign.append((f, off, k, b["batch"]))
            off += k
            n -= k
    units, kid = [], 0
    fam_id = {f: f"A{i + 1:02d}" for i, f in enumerate(sorted(ordered, key=lambda f: (category(f), f)))}
    for b in batches:
        for f, off, k, bn in assign:
            if bn != b["batch"]:
                continue
            for r in ordered[f][off:off + k]:
                kid += 1
                ex = r["file"].split("/")[1] if r["unit"] == "example program" else None
                units.append({"id": f"K{kid:04d}", "batch": bn, "family": fam_id[f], "operator": f[0], "precision": f[1],
                              "category": category(f), "source": r["source"], "commit": r["commit"], "file": r["file"],
                              "line": r["line"], "unit": r["unit"], "name": r["name"],
                              "tuned_for": "sm_80 family (Ampere; A100 is sm_80)", "static_class": "sm80-native",
                              "sm80_evidence": r["sm80_evidence"],
                              "config": {k: r.get(k) for k in ("file_elements", "threadblock_shape", "warp_shape",
                                                               "instruction_shape", "stages", "head_dim", "causal", "variant")
                                         if r.get(k) is not None},
                              "harness_contract": EXAMPLE_CONTRACT.get(ex) or CONTRACT.get(f)})
    os.makedirs(a.out, exist_ok=True)

    def dump(name, obj):
        with open(os.path.join(a.out, name), "w") as fh:
            json.dump(obj, fh, indent=1)
            fh.write("\n")

    inv_sha = hashlib.sha256(open(a.inventory, "rb").read()).hexdigest()
    families = [{"family": fam_id[f], "operator": f[0], "precision": f[1], "category": category(f),
                 "pool_units": len(ordered[f]), "corpus_units": take[f],
                 "distinct_configurations_in_pool": len({config_key(r) for r in ordered[f]}),
                 "harness_contract": CONTRACT.get(f) or next((EXAMPLE_CONTRACT[k] for k in EXAMPLE_CONTRACT if k in f[0]), None),
                 "batches": sorted({bn for g, _, _, bn in assign if g == f})}
                for f in sorted(ordered, key=lambda f: fam_id[f])]
    dump("corpus.json", {"rule": "tools/corpus/build_corpus.py", "seed": a.seed, "target_gpu": "NVIDIA A100 (sm_80)",
                         "inventory_sha256": inv_sha, "per_family_cap": cap, "n_units": len(units), "units": units})
    dump("families.json", {"n_families": len(families), "families": families})
    dump("batches.json", {"rule": "whole families per batch; least-filled batch first; rotating over operator categories",
                          "seed": a.seed, "batch_size_target": size,
                          "batches": [{"batch": b["batch"], "n_units": b["n"], "families": b["families"],
                                       "unit_ids": [u["id"] for u in units if u["batch"] == b["batch"]]} for b in batches]})
    dump("pool_summary.json", {"pool_units": len(pool), "pool_families": len(ordered), "selected": len(units), "per_family_cap": cap,
                               "by_source": dict(collections.Counter(u["source"] for u in units)),
                               "by_unit": dict(collections.Counter(u["unit"] for u in units)),
                               "by_category": dict(collections.Counter(u["category"] for u in units)),
                               "with_harness_contract": sum(1 for u in units if u["harness_contract"]),
                               "batch_sizes": {b["batch"]: b["n"] for b in batches}})
    print(json.dumps(json.load(open(os.path.join(a.out, "pool_summary.json"))), indent=1))


if __name__ == "__main__":
    main()
