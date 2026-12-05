#!/usr/bin/env python3
"""Edited StableHLO modules for the r04 triage experiments (fam04 f32 GEMM, fam14 grouped fp16 GEMM; v_r = v4).

The frontend's modules are exported/<family>/<shape>/w.mlir, copied from the cluster's
artifacts/mlir/x64_prec-highest_sdpa-ref/<family>/<shape>/w.mlir (the modules the pairing compiled).

fam04, shape MxNxK. The frontend: one stablehlo.dot_general, f32 x f32 -> f32, precision = [HIGHEST, HIGHEST].
  orig  the frontend's module, byte for byte (so that an option experiment applies to fam04 only).
  x3    the same dot with XLA's 3xTF32 algorithm, ALG_DOT_TF32_TF32_F32_X3. StableHLO spells it
        algorithm = <tf32, tf32, f32, component counts 1 and 1, 3 primitive operations>, which XLA v4 maps to
        PrecisionConfig::ALG_DOT_TF32_TF32_F32_X3 (xla/hlo/translate/mhlo_to_hlo/attribute_exporter.cc:482-483,
        528-529). v4 supports it on CUDA >= Ampere for f32 operands and output (xla/service/algorithm_util.cc:357-361);
        a cuBLAS fallback computes it as plain f32 (algorithm_util.cc:64-66), only Triton gives the 3 TF32 products.
        What a compiler rule "HIGHEST f32 dot -> X3 on sm_80" would emit.
  bf16x6, bf16x9  the same dot with ALG_DOT_BF16_BF16_F32_X6 or _X9 (algorithm = <bf16, bf16, f32, 1, 1, 6 or 9 primitive
        operations>; attribute_exporter.cc:476-479,522-525 maps them, algorithm_util.cc:355-359 supports both on CUDA >= Ampere for f32).
        Each f32 operand is split into 3 bf16 parts; X6 sums the 6 largest of the 9 partial products, X9 all of them.
        JAX documents HIGHEST on TPU as "float32 computations in 6 bfloat16 [passes]" (jax 0.12.1,
        jax/_src/lax/lax.py:2338-2340), so X6 is the algorithm XLA's own TPU backend uses for HIGHEST. Added 2026-12-01.
fam14, shape NxKxM_1x...xM_G. The frontend: for each group i, slice A_cat rows [o_i, o_i + M_i), slice B[i],
  dot_general (f16 x f16 -> f16, precision HIGHEST), then one concatenate along rows (written twice per group,
  as the exporter does; XLA's CSE merges the copies).
  orig    the frontend's module, byte for byte.
  ragged  one chlo.ragged_dot (A_cat [M, K], B [G, K, N], group sizes [G] i32 as a constant) -> [M, N] f16, ragged
          non-contracting mode (lhs ragged dim 0, rhs group dim 0), precision HIGHEST as in the frontend. Syntax from
          xla/mlir_hlo/tests/Dialect/chlo/chlo_legalize_to_mhlo.mlir:3653-3669 (v4), which legalizes to mhlo.ragged_dot.
          What a compiler rule "concatenate of per-group dots over consecutive row slices -> ragged dot" would emit.
          On sm_80 v4 expands a ragged dot into dense dots (RaggedDotRewriter) unless
          xla_gpu_experimental_use_ragged_dot_fusion is set and cuDNN (>= 9.22, Ampere or newer) accepts it
          (xla/hlo/transforms/expanders/ragged_dot_rewriter.cc:527-563).
  The ragged expansion multiplies every row by every group's B with the other groups' rows masked to zero
  (RaggedToDense, ragged_dot_rewriter.cc:147-245; dot over the group and K dimensions). So an inf or NaN in one
  group's B turns the rows of every other group into NaN, which the per-group program never does. The three
  variants below keep each output element a function of its own group's B only (added 2026-12-01, S5 of r04,
  before choosing the emitted form of strategy B). All use only dot_general, slice, reshape, pad, broadcast and
  concatenate; each output element is one f16 rounding of an f32 sum over the same K products as the frontend's dot.
  outflat   one dot of A_cat [M, K] against B [G, K, N] over K -> [M, G, N] (every row against every group), then
            group i's rows [o_i, o_i + M_i) are taken from column block i and concatenated. The other blocks are
            computed and dropped.
  outbatch  the same with B's group dimension as a batch dimension: A_cat broadcast to [G, M, K], batched dot
            -> [G, M, N], then the same row blocks.
  padbatch  each group's rows sliced from A_cat and zero-padded to the largest group's row count, stacked
            [G, max M_i, K], batched dot with B -> [G, max M_i, N], then each group's first M_i rows concatenated.
            The padded rows are computed and dropped.
Usage: make_modules.py EXPORTED_DIR OUT_DIR
"""
import os
import re
import sys

HEAD = 'module @jit_jax_func attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {'
BF16X = ("algorithm = <lhs_precision_type = bf16, rhs_precision_type = bf16, accumulation_type = f32, "
         "lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = {n}, allow_imprecise_accumulation = false>")
X3 = ("algorithm = <lhs_precision_type = tf32, rhs_precision_type = tf32, accumulation_type = f32, "
      "lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 3, allow_imprecise_accumulation = false>")


def t(dims, et):
    return "tensor<" + "x".join(map(str, dims)) + "x" + et + ">"


def fam04_x3(text, alg=X3):
    old = "precision = [HIGHEST, HIGHEST]"
    assert text.count(old) == 1, "expected one HIGHEST dot"
    return text.replace(old, "precision = [DEFAULT, DEFAULT], " + alg)


def fam14_ragged(shape):
    n, k, ms = shape[0], shape[1], shape[2:]
    m, g = sum(ms), len(ms)
    a, b, gs, o = t([m, k], "f16"), t([g, k, n], "f16"), t([g], "i32"), t([m, n], "f16")
    dn = ("#chlo.ragged_dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [1], "
          "rhs_contracting_dimensions = [1], lhs_ragged_dimensions = [0], rhs_group_dimensions = [0]>")
    return "\n".join([
        HEAD,
        f'  func.func public @main(%arg0: {a}, %arg1: {b}) -> ({o} {{jax.result_info = "result"}}) {{',
        f"    %0 = stablehlo.constant dense<[{', '.join(map(str, ms))}]> : {gs}",
        f'    %1 = "chlo.ragged_dot"(%arg0, %arg1, %0) {{ragged_dot_dimension_numbers = {dn}, '
        f"precision_config = [#chlo<precision HIGHEST>, #chlo<precision HIGHEST>]}} : ({a}, {b}, {gs}) -> {o}",
        f"    return %1 : {o}",
        "  }",
        "}",
        ""])


def fam14_nansafe(shape, form):
    n, k, ms = shape[0], shape[1], shape[2:]
    m, g, mx = sum(ms), len(ms), max(ms)
    a, b, o = t([m, k], "f16"), t([g, k, n], "f16"), t([m, n], "f16")
    prec = "precision = [HIGHEST, HIGHEST]"
    lines = [HEAD, f'  func.func public @main(%arg0: {a}, %arg1: {b}) -> ({o} {{jax.result_info = "result"}}) {{']
    offs = [sum(ms[:i]) for i in range(g)]
    if form == "outflat":
        full = t([m, g, n], "f16")
        lines.append(f"    %full = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [1], {prec} : ({a}, {b}) -> {full}")
        blk = lambda i: (f"[{offs[i]}:{offs[i] + ms[i]}, {i}:{i + 1}, 0:{n}]", t([ms[i], 1, n], "f16"))
    elif form == "outbatch":
        ab, full = t([g, m, k], "f16"), t([g, m, n], "f16")
        lines.append(f"    %ab = stablehlo.broadcast_in_dim %arg0, dims = [1, 2] : ({a}) -> {ab}")
        lines.append(f"    %full = stablehlo.dot_general %ab, %arg1, batching_dims = [0] x [0], contracting_dims = [2] x [1], {prec} : ({ab}, {b}) -> {full}")
        blk = lambda i: (f"[{i}:{i + 1}, {offs[i]}:{offs[i] + ms[i]}, 0:{n}]", t([1, ms[i], n], "f16"))
    elif form == "padbatch":
        ap, full = t([g, mx, k], "f16"), t([g, mx, n], "f16")
        lines.append(f"    %zero = stablehlo.constant dense<0.000000e+00> : tensor<f16>")
        for i in range(g):
            lines.append(f"    %a{i} = stablehlo.slice %arg0 [{offs[i]}:{offs[i] + ms[i]}, 0:{k}] : ({a}) -> {t([ms[i], k], 'f16')}")
            lines.append(f"    %p{i} = stablehlo.pad %a{i}, %zero, low = [0, 0], high = [{mx - ms[i]}, 0], interior = [0, 0] : "
                         f"({t([ms[i], k], 'f16')}, tensor<f16>) -> {t([mx, k], 'f16')}")
            lines.append(f"    %q{i} = stablehlo.reshape %p{i} : ({t([mx, k], 'f16')}) -> {t([1, mx, k], 'f16')}")
        lines.append(f"    %ap = stablehlo.concatenate {', '.join(f'%q{i}' for i in range(g))}, dim = 0 : "
                     f"({', '.join(t([1, mx, k], 'f16') for _ in range(g))}) -> {ap}")
        lines.append(f"    %full = stablehlo.dot_general %ap, %arg1, batching_dims = [0] x [0], contracting_dims = [2] x [1], {prec} : ({ap}, {b}) -> {full}")
        blk = lambda i: (f"[{i}:{i + 1}, 0:{ms[i]}, 0:{n}]", t([1, ms[i], n], "f16"))
    else:
        raise ValueError(form)
    fullt = lines[-1].rsplit("-> ", 1)[1]
    for i in range(g):
        rng, st = blk(i)
        lines.append(f"    %s{i} = stablehlo.slice %full {rng} : ({fullt}) -> {st}")
        lines.append(f"    %r{i} = stablehlo.reshape %s{i} : ({st}) -> {t([ms[i], n], 'f16')}")
    lines.append(f"    %out = stablehlo.concatenate {', '.join(f'%r{i}' for i in range(g))}, dim = 0 : "
                 f"({', '.join(t([mi, n], 'f16') for mi in ms)}) -> {o}")
    lines += [f"    return %out : {o}", "  }", "}", ""]
    return "\n".join(lines)


def main(src, out):
    os.makedirs(out, exist_ok=True)
    for fam in ("fam04", "fam14"):
        for shape_s in sorted(os.listdir(os.path.join(src, fam))):
            text = open(os.path.join(src, fam, shape_s, "w.mlir")).read()
            open(os.path.join(out, f"{fam}_{shape_s}_orig.mlir"), "w").write(text)
            shape = [int(x) for x in shape_s.split("x")]
            if fam == "fam04":
                open(os.path.join(out, f"{fam}_{shape_s}_x3.mlir"), "w").write(fam04_x3(text))
                for n in (6, 9):
                    open(os.path.join(out, f"{fam}_{shape_s}_bf16x{n}.mlir"), "w").write(fam04_x3(text, BF16X.format(n=n)))
            else:
                # the frontend's module must be the per-group form this edit replaces
                assert text.count("stablehlo.dot_general") == len(shape) - 2 and text.count("stablehlo.concatenate") == 1
                assert re.search(r"tensor<%dx%dxf16>" % (sum(shape[2:]), shape[1]), text)
                open(os.path.join(out, f"{fam}_{shape_s}_ragged.mlir"), "w").write(fam14_ragged(shape))
                for form in ("outflat", "outbatch", "padbatch"):
                    open(os.path.join(out, f"{fam}_{shape_s}_{form}.mlir"), "w").write(fam14_nansafe(shape, form))
            print(fam, shape_s, "ok")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
