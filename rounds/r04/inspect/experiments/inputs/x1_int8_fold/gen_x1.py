#!/usr/bin/env python3
"""Round r04 (run v2) discriminating experiment X1 for the int8 GEMM gap. Training workloads only; no evaluation data.

XLA v3 receives an int8 GEMM as the frontend writes it: both s8 operands widened to s32 by converts, then an s32 x s32
-> s32 dot_general (torchax has no lowering of torch._int_mm; tools/harness/workloads_v2.py gemm_compose). No GPU pass
folds those converts back into the dot, and DotStrengthReduction (xla/backends/gpu/transforms/dot_strength_reduction.cc,
InstructionMatchesPattern: "is_favourable_s32_dot") rewrites the s32 dot into broadcast, multiply and reduce, which runs
on CUDA cores. Question: if the converts were folded (the dot reads the s8 operands and returns s32, which is what the
existing generic pass ConvertOperandFolding, xla/hlo/transforms/simplifiers/convert_operand_folder.cc, produces), does
XLA v3's own pipeline run the dot on int8 tensor cores, correctly, and how fast?

Writes, for each workload given, a hand-edited copy of its exported StableHLO in which every dot_general whose two
operands are stablehlo.convert ops from i8 to i32 reads the i8 values directly; its result type (i32) and every other
op are unchanged, and the converts that become unused are removed. The edit is exact: the s8 x s8 products and their
s32 sums are the same integers as before.

    python3 -I gen_x1.py <repo root> <out dir> <wid> [<wid> ...]

The exported module is read from artifacts/mlir/x64_prec-highest_sdpa-ref/<family>/<shape>/w.mlir (written by
tools/run_workload.py's export step). Output: <out dir>/<wid with / as __>.mlir; existing files are never overwritten.
"""
import os
import re
import sys

CONVERT = re.compile(r"^\s*(%[\w.]+) = stablehlo\.convert (%[\w.]+) : \(tensor<([^>]+)>\) -> tensor<([^>]+)>$")
DOT = re.compile(r"^(\s*)(%[\w.]+) = stablehlo\.dot_general (%[\w.]+), (%[\w.]+), (.*) : "
                 r"\(tensor<([^>]+)>, tensor<([^>]+)>\) -> tensor<([^>]+)>$")


def edit(text):
    lines = text.splitlines()
    conv = {}  # result -> (source, source type, result type)
    for line in lines:
        m = CONVERT.match(line)
        if m:
            conv[m.group(1)] = (m.group(2), m.group(3), m.group(4))
    out, n, dropped = [], 0, set()
    for line in lines:
        m = DOT.match(line)
        if m:
            ind, res, x, y, attrs, tx, ty, tr = m.groups()
            cx, cy = conv.get(x), conv.get(y)
            if (cx and cy and cx[1].endswith("xi8") and cx[2].endswith("xi32") and cy[1].endswith("xi8")
                    and cy[2].endswith("xi32") and tr.endswith("xi32")):
                assert tx == cx[2] and ty == cy[2], (tx, ty, cx, cy)
                line = f"{ind}{res} = stablehlo.dot_general {cx[0]}, {cy[0]}, {attrs} : (tensor<{cx[1]}>, tensor<{cy[1]}>) -> tensor<{tr}>"
                dropped.update([x, y])
                n += 1
        out.append(line)
    body = "\n".join(out)
    final = []
    for line in out:
        m = CONVERT.match(line)
        if m and m.group(1) in dropped:
            uses = len(re.findall(re.escape(m.group(1)) + r"(?![\w.])", body)) - 1
            if uses == 0:
                continue
        final.append(line)
    return "\n".join(final) + "\n", n


def main():
    root, out_dir, wids = sys.argv[1], sys.argv[2], sys.argv[3:]
    os.makedirs(out_dir, exist_ok=True)
    for wid in wids:
        fam, shape, kind = wid.split("/")
        src = os.path.join(root, "artifacts/mlir/x64_prec-highest_sdpa-ref", fam, shape, "w.mlir")
        dst = os.path.join(out_dir, wid.replace("/", "__") + ".mlir")
        if os.path.exists(dst):
            print(f"{wid}: {dst} exists, kept")
            continue
        new, n = edit(open(src).read())
        if n != 1:
            raise SystemExit(f"{wid}: {n} dot_general ops edited, expected 1")
        dots = [DOT.match(ln) for ln in new.splitlines() if "stablehlo.dot_general" in ln]
        if len(dots) != 1 or not dots[0] or not (dots[0].group(6).endswith("xi8") and dots[0].group(7).endswith("xi8")
                                                 and dots[0].group(8).endswith("xi32")):
            raise SystemExit(f"{wid}: the edited dot is not s8 x s8 -> s32")
        with open(dst, "x") as f:
            f.write(new)
        print(f"{wid}: {n} dot edited -> {dst}")


if __name__ == "__main__":
    main()
