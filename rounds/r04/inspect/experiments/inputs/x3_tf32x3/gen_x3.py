#!/usr/bin/env python3
"""Round r04 (run v2) discriminating experiment X3 for the f32 GEMM gap. Training workloads only; no evaluation data.

The f32 families run at precision HIGHEST (the frontend's matmul precision "highest"), which XLA computes in full f32
on CUDA cores (Triton's FMA path or cuBLAS's SGEMM). The CUTLASS 3xTF32 kernels (example 27, OpMultiplyAddFastF32) run
the same GEMMs on tensor cores as three TF32 products with f32 accumulation, pass the f32 rule (relative Frobenius
error <= 1e-4) and are up to 3.3x faster. XLA already implements that arithmetic as the dot algorithm
ALG_DOT_TF32_TF32_F32_X3, which a program can ask for and the frontend's "highest" does not. Question: what would XLA
v3's own TF32x3 path give on these shapes (time, and error against the float64 oracle)?

Writes, for each workload given, a hand-edited copy of its exported StableHLO in which every f32 dot_general with
precision [HIGHEST, HIGHEST] carries the dot algorithm TF32_TF32_F32_X3 instead (the StableHLO form that
xla/hlo/translate/mhlo_to_hlo/attribute_exporter.cc maps to ALG_DOT_TF32_TF32_F32_X3: tf32 x tf32 -> f32, 3 primitive
operations). Every other op is unchanged.

    python3 -I gen_x3.py <repo root> <out dir> <wid> [<wid> ...]

The exported module is read from artifacts/mlir/x64_prec-highest_sdpa-ref/<family>/<shape>/w.mlir. Output:
<out dir>/<wid with / as __>.mlir; existing files are never overwritten.
"""
import os
import re
import sys

DOT = re.compile(r"^(\s*%[\w.]+ = stablehlo\.dot_general %[\w.]+, %[\w.]+, .*)(precision = \[HIGHEST, HIGHEST\])(.*) : "
                 r"\(tensor<([^>]+)>, tensor<([^>]+)>\) -> tensor<([^>]+)>$")
ALG = ("algorithm = <lhs_precision_type = tf32, rhs_precision_type = tf32, accumulation_type = f32, "
       "lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 3, "
       "allow_imprecise_accumulation = false>")


def edit(text):
    out, n = [], 0
    for line in text.splitlines():
        m = DOT.match(line)
        if m and all(t.endswith("xf32") for t in m.groups()[3:]):
            line = f"{m.group(1)}{ALG}{m.group(3)} : (tensor<{m.group(4)}>, tensor<{m.group(5)}>) -> tensor<{m.group(6)}>"
            n += 1
        out.append(line)
    return "\n".join(out) + "\n", n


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
        text = open(src).read()
        new, n = edit(text)
        want = len(re.findall(r"stablehlo\.dot_general", text))
        if n == 0 or n != want:
            raise SystemExit(f"{wid}: {n} of {want} dot_general ops edited")
        with open(dst, "x") as f:
            f.write(new)
        print(f"{wid}: {n} dot(s) edited -> {dst}")


if __name__ == "__main__":
    main()
