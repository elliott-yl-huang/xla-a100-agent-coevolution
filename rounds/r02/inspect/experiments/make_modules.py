#!/usr/bin/env python3
"""Edited StableHLO modules for the r02 triage experiments on fam17 (Conv2d forward).

The frontend's module (artifacts/mlir/x64_prec-highest/fam17/<shape>/w.mlir) is
  transpose(x f16 NHWC -> NCHW), convert f32, transpose(w f16 KRSC -> KCRS), convert f32,
  convolution f32 x f32 -> f32 at precision HIGHEST, transpose(NCHW -> NHWC).
Variants, same parameters and result type:
  f16op  the converts removed: convolution f16 x f16 -> f32 (NCHW), precision HIGHEST.
         fp16 -> f32 is exact and an fp16 x fp16 product is exact in f32, so only the
         summation order can differ from the original.
  nhwc   f16op written in NHWC/KRSC/NHWC dimension numbers, without any transpose.
  tf32   the original module with precision DEFAULT (every fp16 value is exact in TF32).
Usage: make_modules.py OUTDIR SHAPE...   (SHAPE = NxHxWxCxKxR)
"""
import os
import sys

HEAD = 'module @jit_jax_func attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {'


def t(*d):
    return "tensor<" + "x".join(map(str, d[:-1])) + "x" + d[-1] + ">"


def module(shape, variant):
    n, h, w, c, k, r = shape
    p = r // 2
    win = (f"window = {{stride = [1, 1], pad = [[{p}, {p}], [{p}, {p}]], lhs_dilate = [1, 1], "
           f"rhs_dilate = [1, 1], reverse = [false, false]}}")
    prec = "DEFAULT" if variant == "tf32" else "HIGHEST"
    attrs = (f"{{batch_group_count = 1 : i64, feature_group_count = 1 : i64, precision_config = "
             f"[#stablehlo<precision {prec}>, #stablehlo<precision {prec}>]}}")
    x, wt, y = t(n, h, w, c, "f16"), t(k, r, r, c, "f16"), t(n, h, w, k, "f32")
    L = [HEAD, f'  func.func public @main(%arg0: {x}, %arg1: {wt}) -> ({y} {{jax.result_info = "result"}}) {{']
    if variant == "nhwc":
        L.append(f"    %0 = stablehlo.convolution(%arg0, %arg1) dim_numbers = [b, 0, 1, f]x[o, 0, 1, i]->[b, 0, 1, f], "
                 f"{win} {attrs} : ({x}, {wt}) -> {y}")
        L.append(f"    return %0 : {y}")
    else:
        et = "f32" if variant == "tf32" else "f16"
        xn16, wn16 = t(n, c, h, w, "f16"), t(k, c, r, r, "f16")
        xn, wn, yn = t(n, c, h, w, et), t(k, c, r, r, et), t(n, k, h, w, "f32")
        L.append(f"    %0 = stablehlo.transpose %arg0, dims = [0, 3, 1, 2] : ({x}) -> {xn16}")
        L.append(f"    %1 = stablehlo.transpose %arg1, dims = [0, 3, 1, 2] : ({wt}) -> {wn16}")
        a, b = "%0", "%1"
        if et == "f32":
            L.append(f"    %2 = stablehlo.convert %0 : ({xn16}) -> {xn}")
            L.append(f"    %3 = stablehlo.convert %1 : ({wn16}) -> {wn}")
            a, b = "%2", "%3"
        L.append(f"    %4 = stablehlo.convolution({a}, {b}) dim_numbers = [b, f, 0, 1]x[o, i, 0, 1]->[b, f, 0, 1], "
                 f"{win} {attrs} : ({xn}, {wn}) -> {yn}")
        L.append(f"    %5 = stablehlo.transpose %4, dims = [0, 2, 3, 1] : ({yn}) -> {y}")
        L.append(f"    return %5 : {y}")
    L += ["  }", "}"]
    return "\n".join(L) + "\n"


def main():
    out, shapes = sys.argv[1], sys.argv[2:]
    os.makedirs(out, exist_ok=True)
    for s in shapes:
        shape = tuple(int(v) for v in s.split("x"))
        for v in ("f16op", "nhwc", "tf32"):
            with open(os.path.join(out, f"fam17_{s}_{v}.mlir"), "w") as f:
                f.write(module(shape, v))
    print(f"{3 * len(shapes)} modules in {out}")


if __name__ == "__main__":
    main()
