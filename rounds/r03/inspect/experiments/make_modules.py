#!/usr/bin/env python3
"""Edited StableHLO modules for the r03 triage experiments on fam11 (attention prefill forward, fp16).

The frontend's module (artifacts/mlir/x64_prec-highest_sdpa-ref/fam11/<shape>/w.mlir) is, for q, k, v [B, H, S, D] f16:
  q' = q / f16(sqrt(D));  s = f16(q' . k^T) (dot over D, batched over B*H);
  p = f16(softmax(f32(s)))  (reduce max, subtract, exp, reduce add, divide);  o = f16(p . v).
`orig` rebuilds that module text exactly (checked byte for byte with --check-orig against the exported files).
Variants, same parameters and result type:
  cudnn  q' as in the frontend, then XLA's existing cuDNN flash-attention custom call
         `__cudnn$fmhaSoftmax` (xla/service/gpu/cublas_cudnn.h:221-222, compiled by
         BuildGraphForCustomCallToForwardFMHA, xla/backends/gpu/transforms/cudnn_custom_call_compiler.cc:106-207)
         on (q', k, v), BNTH layout, no mask, no dropout, fmha_scale 1.0: what a rewriter that replaces only
         dot -> softmax -> dot would emit. The backend config follows JAX 0.12.1's own lowering
         (jax/_src/cudnn/fused_attention_stablehlo.py:125-244, 672-750; inference form: results output and workspace).
         Numerics: the scores stay in f32 (the frontend rounds s to f16) and the probabilities are normalised after
         P.V (online softmax), so the rounding differs from the frontend's.
  defer  the division of the softmax moved after the second product: o = f16(dot(f16(e), v -> f32) / l),
         e = exp(f32(s) - max), l = sum(e). Everything before the division is the frontend's text.
         dot(diag(1/l) E, V) = diag(1/l) dot(E, V) exactly; only rounding differs (e is rounded to f16 instead of e/l).
Usage: make_modules.py OUTDIR SHAPE...          (SHAPE = BxHxSqxSkxD)
       make_modules.py --check-orig DIR SHAPE... (DIR/<shape>/w.mlir are the exported modules)
"""
import hashlib
import json
import os
import sys

HEAD = 'module @jit_jax_func attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {'
SQRT_D = {128: "1.131250e+01"}  # f16(sqrt(D)) as the exporter prints it


def t(dims, et):
    return "tensor<" + "x".join(map(str, dims)) + "x" + et + ">"


def fmha_backend_config(b, h, sq, sk):
    dnum = lambda lc, rc: {"lhs_contracting_dimensions": [str(lc)], "rhs_contracting_dimensions": [str(rc)],
                           "lhs_batch_dimensions": ["0", "1"], "rhs_batch_dimensions": ["0", "1"]}
    cfg = {
        "algorithm": {"algo_id": "0", "math_type": "TENSOR_OP_MATH", "tuning_knobs": {"17": "1", "24": "0"},
                      "is_cudnn_frontend": True, "workspace_size": "0"},
        "fmha_scale": 1.0,
        "intermediate_tensor_shape": {
            "element_type": "F16", "dimensions": [str(b), str(h), str(sq), str(sk)], "tuple_shapes": [],
            "layout": {"dim_level_types": [], "dim_unique": [], "dim_ordered": [], "minor_to_major": ["3", "2", "1", "0"],
                       "tiles": [], "element_size_in_bits": "0", "memory_space": "0",
                       "index_primitive_type": "PRIMITIVE_TYPE_INVALID", "pointer_primitive_type": "PRIMITIVE_TYPE_INVALID",
                       "dynamic_shape_metadata_prefix_bytes": "0"},
            "is_dynamic_dimension": [False, False, False, False]},
        "is_flash_attention": True,
        "mask_type": "NO_MASK",
        "bmm1_dot_dimension_numbers": dnum(3, 3),  # BNTH, BNSH -> BNTS
        "bmm2_dot_dimension_numbers": dnum(3, 2),  # BNTS, BNSH -> BNTH
        "dropout_rate": 0.0, "seed": 42, "sliding_window_length": 0, "max_seg_per_batch": 1,
        "is_paged_attention": False,
    }
    js = json.dumps({"operation_queue_id": "0", "cudnn_fmha_backend_config": cfg})
    assert "\\" not in js
    return js.replace('"', "\\22")


def module(shape, variant):
    b, h, sq, sk, d = shape
    bh = b * h
    Q, K = t((b, h, sq, d), "f16"), t((b, h, sk, d), "f16")
    L = [HEAD, f'  func.func public @main(%arg0: {Q}, %arg1: {K}, %arg2: {K}) -> ({Q} {{jax.result_info = "result"}}) {{',
         f"    %cst = stablehlo.constant dense<{SQRT_D[d]}> : tensor<f16>",
         f"    %0 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f16>) -> {Q}",
         f"    %1 = stablehlo.divide %arg0, %0 : {Q}"]
    if variant == "cudnn":
        lay = "dense<[3, 2, 1, 0]> : tensor<4xindex>"
        L.append(f'    %2:2 = stablehlo.custom_call @__cudnn$fmhaSoftmax(%1, %arg1, %arg2) {{api_version = 2 : i32, '
                 f'backend_config = "{fmha_backend_config(b, h, sq, sk)}", operand_layouts = [{lay}, {lay}, {lay}], '
                 f'result_layouts = [{lay}, dense<0> : tensor<1xindex>]}} : ({Q}, {K}, {K}) -> ({Q}, tensor<0xui8>)')
        L.append(f"    return %2#0 : {Q}")
        L += ["  }", "}"]
        return "\n".join(L) + "\n"
    KT, S16, S32, R = t((b, h, d, sk), "f16"), t((b, h, sq, sk), "f16"), t((b, h, sq, sk), "f32"), t((b, h, sq), "f32")
    q3, k3, s3, v3, o3 = t((bh, sq, d), "f16"), t((bh, d, sk), "f16"), t((bh, sq, sk), "f16"), t((bh, sk, d), "f16"), t((bh, sq, d), "f16")
    R1 = t((b, h, sq, 1), "f32")
    L += [f"    %2 = stablehlo.transpose %arg1, dims = [0, 1, 3, 2] : ({K}) -> {KT}",
          f"    %3 = stablehlo.reshape %1 : ({Q}) -> {q3}",
          f"    %4 = stablehlo.reshape %2 : ({KT}) -> {k3}",
          f"    %5 = stablehlo.dot_general %3, %4, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [HIGHEST, HIGHEST] : ({q3}, {k3}) -> {s3}",
          f"    %6 = stablehlo.reshape %5 : ({s3}) -> {S16}",
          f"    %7 = stablehlo.convert %6 : ({S16}) -> {S32}",
          "    %cst_0 = stablehlo.constant dense<0xFF800000> : tensor<f32>",
          f"    %8 = stablehlo.reduce(%7 init: %cst_0) applies stablehlo.maximum across dimensions = [3] : ({S32}, tensor<f32>) -> {R}",
          "    %cst_1 = stablehlo.constant dense<0xFF800000> : tensor<f32>",
          f"    %9 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> {R}",
          f"    %10 = stablehlo.maximum %9, %8 : {R}",
          f"    %11 = stablehlo.broadcast_in_dim %10, dims = [0, 1, 2] : ({R}) -> {R1}",
          f"    %12 = stablehlo.broadcast_in_dim %11, dims = [0, 1, 2, 3] : ({R1}) -> {S32}",
          f"    %13 = stablehlo.subtract %7, %12 : {S32}",
          f"    %14 = stablehlo.exponential %13 : {S32}",
          "    %cst_2 = stablehlo.constant dense<0.000000e+00> : tensor<f32>",
          f"    %15 = stablehlo.reduce(%14 init: %cst_2) applies stablehlo.add across dimensions = [3] : ({S32}, tensor<f32>) -> {R}"]
    if variant == "orig":
        L += [f"    %16 = stablehlo.broadcast_in_dim %15, dims = [0, 1, 2] : ({R}) -> {R1}",
              f"    %17 = stablehlo.broadcast_in_dim %16, dims = [0, 1, 2, 3] : ({R1}) -> {S32}",
              f"    %18 = stablehlo.divide %14, %17 : {S32}",
              f"    %19 = stablehlo.convert %18 : ({S32}) -> {S16}",
              f"    %20 = stablehlo.reshape %19 : ({S16}) -> {s3}",
              f"    %21 = stablehlo.reshape %arg2 : ({K}) -> {v3}",
              f"    %22 = stablehlo.dot_general %20, %21, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [HIGHEST, HIGHEST] : ({s3}, {v3}) -> {o3}",
              f"    %23 = stablehlo.reshape %22 : ({o3}) -> {Q}",
              f"    return %23 : {Q}"]
    elif variant == "defer":
        o3f, Qf = t((bh, sq, d), "f32"), t((b, h, sq, d), "f32")
        L += [f"    %16 = stablehlo.convert %14 : ({S32}) -> {S16}",
              f"    %17 = stablehlo.reshape %16 : ({S16}) -> {s3}",
              f"    %18 = stablehlo.reshape %arg2 : ({K}) -> {v3}",
              f"    %19 = stablehlo.dot_general %17, %18, batching_dims = [0] x [0], contracting_dims = [2] x [1], precision = [HIGHEST, HIGHEST] : ({s3}, {v3}) -> {o3f}",
              f"    %20 = stablehlo.reshape %19 : ({o3f}) -> {Qf}",
              f"    %21 = stablehlo.broadcast_in_dim %15, dims = [0, 1, 2] : ({R}) -> {Qf}",
              f"    %22 = stablehlo.divide %20, %21 : {Qf}",
              f"    %23 = stablehlo.convert %22 : ({Qf}) -> {Q}",
              f"    return %23 : {Q}"]
    else:
        raise SystemExit(f"unknown variant {variant}")
    L += ["  }", "}"]
    return "\n".join(L) + "\n"


def parse(s):
    return tuple(int(x) for x in s.split("x"))


def main():
    if sys.argv[1] == "--check-orig":
        bad = 0
        for s in sys.argv[3:]:
            want = open(os.path.join(sys.argv[2], s, "w.mlir")).read()
            got = module(parse(s), "orig")
            ok = got == want
            bad += not ok
            print(s, "orig identical to the export" if ok else "DIFFERS", hashlib.sha256(got.encode()).hexdigest())
        sys.exit(1 if bad else 0)
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for s in sys.argv[2:]:
        for v in ("cudnn", "defer"):
            p = os.path.join(out, f"fam11_{s}_{v}.mlir")
            with open(p, "w") as f:
                f.write(module(parse(s), v))
            print(p, hashlib.sha256(open(p, "rb").read()).hexdigest())


if __name__ == "__main__":
    main()
