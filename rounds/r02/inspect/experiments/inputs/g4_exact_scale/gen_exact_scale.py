"""Experiment G4 of round r02 (v2 run, S2-S4; training workloads only): does the frontend's f16 attention scale explain
XLA's G4 failure on v2b_bwd_f16/2x16x16x2048x192x0x0/normal?

The module that XLA receives (artifacts/mlir/x64_prec-highest_sdpa-ref/<family>/<shape>/w.mlir) multiplies q, and the
products of the dQ and dK dots, by the constant 1/sqrt(D) rounded to f16 (`stablehlo.constant dense<7.214350e-02> :
tensor<f16>` for D = 192, 3.5e-4 below 1/sqrt(192)): jax turns the module's Python-float scale into a constant of the
tensor's dtype. Torch's eager reference (tools/harness/workloads_v2.py attn_lowp_ref, the bound's same-dtype
reference) divides by math.sqrt(D) in f32 and rounds the result once to the input dtype, and the float64 oracle uses
the exact scale.

This script writes the same module with each such multiply replaced by: convert the f16 operand to f32, multiply by
the f32 constant 1/sqrt(D), convert back to f16 (what torch computes for `x * sc` with an f16 x). Nothing else
changes: the signature, every other op, and the order of the ops. With D = 64 or 256 the f16 constant is exact
(0.125, 0.0625), so the edited module computes the same values: a control.

Usage (string processing only, no device): python3 -I gen_exact_scale.py SRC.mlir DST.mlir D
"""
import math
import re
import sys

NAME = r"%[A-Za-z0-9_.$-]+"
CONST = re.compile(r"^(\s*)(" + NAME + r") = stablehlo\.constant dense<([^>]+)> : tensor<f16>(.*)$")
BCAST = re.compile(r"^(\s*)(" + NAME + r") = stablehlo\.broadcast_in_dim (" + NAME +
                   r"), dims = \[\] : \(tensor<f16>\) -> tensor<([0-9x]+)xf16>(.*)$")
MUL = re.compile(r"^(\s*)(" + NAME + r") = stablehlo\.multiply (" + NAME + r"), (" + NAME + r") : tensor<([0-9x]+)xf16>(.*)$")


def edit(text, D):
    """Edits the body of @main only: SSA names are scoped per function, and helper functions (the mask's `_where`)
    reuse names such as %0."""
    lines = text.split("\n")
    start = next(i for i, ln in enumerate(lines) if "func.func public @main(" in ln)
    end = next(i for i in range(start + 1, len(lines)) if lines[i] == "  }")
    body, new_body = lines[start + 1:end], []
    exact = 1.0 / math.sqrt(D)
    consts, bcasts, out, n = {}, {}, new_body, 0
    uses = {}  # edited name -> number of uses by rewritten ops
    for ln in body:
        m = CONST.match(ln)
        if m and abs(float(m.group(3)) - exact) <= exact * 2.0 ** -10:
            consts[m.group(2)] = float(m.group(3))
            uses[m.group(2)] = 0
            out.append(f"{m.group(1)}{m.group(2)} = stablehlo.constant dense<{exact!r}> : tensor<f32>")
            continue
        m = BCAST.match(ln)
        if m and m.group(3) in consts:
            bcasts[m.group(2)] = m.group(4)
            uses[m.group(2)] = 0
            uses[m.group(3)] += 1
            out.append(f"{m.group(1)}{m.group(2)} = stablehlo.broadcast_in_dim {m.group(3)}, dims = [] : "
                       f"(tensor<f32>) -> tensor<{m.group(4)}xf32>")
            continue
        m = MUL.match(ln)
        if m and (m.group(3) in bcasts or m.group(4) in bcasts):
            ind, res, a, b, shp = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5)
            x, bc = (b, a) if a in bcasts else (a, b)
            if x in bcasts or bcasts[bc] != shp:
                raise SystemExit("unexpected multiply: " + ln.strip())
            n += 1
            uses[bc] += 1
            t16, t32 = f"tensor<{shp}xf16>", f"tensor<{shp}xf32>"
            out.append(f"{ind}%exs{n}x = stablehlo.convert {x} : ({t16}) -> {t32}")
            out.append(f"{ind}%exs{n}p = stablehlo.multiply %exs{n}x, {bc} : {t32}")
            out.append(f"{ind}{res} = stablehlo.convert %exs{n}p : ({t32}) -> {t16}")
            continue
        out.append(ln)
    body_text = "\n".join(new_body)
    # every use of an edited constant or broadcast must be one of the rewritten ops (definition + rewritten uses)
    for name, k in uses.items():
        found = len(re.findall(re.escape(name) + r"(?![A-Za-z0-9_.$-])", body_text))
        if found != 1 + k:
            raise SystemExit(f"{name} has {found - 1 - k} use(s) outside the rewritten ops")
    new = "\n".join(lines[:start + 1] + new_body + lines[end:])
    return new, dict(D=D, exact=exact, f16_constants=sorted(set(consts.values())), multiplies=n)


def main(src, dst, D):
    new, info = edit(open(src).read(), int(D))
    if info["multiplies"] == 0:
        raise SystemExit("no scale multiply found")
    with open(dst, "w") as fh:
        fh.write(new)
    print(dst, info)


if __name__ == "__main__":
    main(*sys.argv[1:4])
