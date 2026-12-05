#!/usr/bin/env python3
"""Round r03 (run v2) discriminating experiment X3T for gap r03-g2 (f32 convolutions at precision HIGHEST run on CUDA
cores; CUTLASS example 28 runs them on tensor cores as 3xTF32). Training workloads only; no evaluation data.

Writes, for each workload given, a hand-edited copy of its exported StableHLO in which the one f32 convolution with
precision HIGHEST is replaced by the 3xTF32 form of example 28, stated in ordinary StableHLO ops so that XLA's own
cuDNN path runs it:
    x_hi = tf32(x), x_lo = tf32(x - x_hi), the same for the filter w (tf32: round to nearest even to 10 mantissa bits,
    by integer operations on the bit pattern; exact in f32),
    y = (conv(x_lo, w_hi) + conv(x_hi, w_lo)) + conv(x_hi, w_hi), each convolution with precision DEFAULT (XLA lets
    cuDNN use TF32 tensor cores when every operand precision is at most HIGH: xla/backends/gpu/autotuner/cudnn.cc:335).
Every product of the three convolutions is exact in f32 (11-bit by 11-bit significands) and the sums accumulate in f32,
as in example 28 (its OpMultiplyAddFastF32 does the split in registers; here it is three cuDNN calls plus elementwise
work). The x_lo * w_lo term is dropped, as there. Non-finite inputs behave differently (inf - inf is NaN in x_lo): the
experiment's inputs are finite. Everything else in the module is unchanged.

    python3 -I gen_x3t.py <repo root> <out dir> <wid> [<wid> ...]

The exported module is read from artifacts/mlir/x64_prec-highest_sdpa-ref/<family>/<shape>/w.mlir (written by
tools/run_workload.py's export step). Output: <out dir>/<wid with / as __>.mlir; existing files are never overwritten.
"""
import os
import re
import sys

CONV = re.compile(r"^(\s*)(%[\w.]+) = stablehlo\.convolution\((%[\w.]+), (%[\w.]+)\) (.*) : "
                  r"\(tensor<([^>]+)>, tensor<([^>]+)>\) -> tensor<([^>]+)>$")
HIGHEST = "precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]"
DEFAULT = "precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]"


def tf32(ind, src, ty, tag):
    """Lines that round f32 tensor `src` of type `ty` to TF32 (round to nearest even); result %x3t_<tag>."""
    it = ty[:-3] + "i32"
    assert ty.endswith("xf32"), ty
    p = "%x3t_" + tag
    return [
        f"{ind}{p}_b = stablehlo.bitcast_convert {src} : (tensor<{ty}>) -> tensor<{it}>",
        f"{ind}{p}_c13 = stablehlo.constant dense<13> : tensor<{it}>",
        f"{ind}{p}_c1 = stablehlo.constant dense<1> : tensor<{it}>",
        f"{ind}{p}_c4095 = stablehlo.constant dense<4095> : tensor<{it}>",
        f"{ind}{p}_cmask = stablehlo.constant dense<-8192> : tensor<{it}>",
        f"{ind}{p}_s = stablehlo.shift_right_logical {p}_b, {p}_c13 : tensor<{it}>",
        f"{ind}{p}_o = stablehlo.and {p}_s, {p}_c1 : tensor<{it}>",
        f"{ind}{p}_r = stablehlo.add {p}_o, {p}_c4095 : tensor<{it}>",
        f"{ind}{p}_a = stablehlo.add {p}_b, {p}_r : tensor<{it}>",
        f"{ind}{p}_m = stablehlo.and {p}_a, {p}_cmask : tensor<{it}>",
        f"{ind}{p} = stablehlo.bitcast_convert {p}_m : (tensor<{it}>) -> tensor<{ty}>",
    ]


def edit(text):
    out, n = [], 0
    for line in text.splitlines():
        m = CONV.match(line)
        if not m or HIGHEST not in m.group(5) or not m.group(6).endswith("xf32"):
            out.append(line)
            continue
        ind, res, x, w, attrs, tx, tw, ty = m.groups()
        sub = attrs.replace(HIGHEST, DEFAULT)
        out += tf32(ind, x, tx, "xhi")
        out.append(f"{ind}%x3t_xr = stablehlo.subtract {x}, %x3t_xhi : tensor<{tx}>")
        out += tf32(ind, "%x3t_xr", tx, "xlo")
        out += tf32(ind, w, tw, "whi")
        out.append(f"{ind}%x3t_wr = stablehlo.subtract {w}, %x3t_whi : tensor<{tw}>")
        out += tf32(ind, "%x3t_wr", tw, "wlo")
        for name, a, b in (("lh", "%x3t_xlo", "%x3t_whi"), ("hl", "%x3t_xhi", "%x3t_wlo"), ("hh", "%x3t_xhi", "%x3t_whi")):
            out.append(f"{ind}%x3t_{name} = stablehlo.convolution({a}, {b}) {sub} : (tensor<{tx}>, tensor<{tw}>) -> tensor<{ty}>")
        out.append(f"{ind}%x3t_sum = stablehlo.add %x3t_lh, %x3t_hl : tensor<{ty}>")
        out.append(f"{ind}{res} = stablehlo.add %x3t_sum, %x3t_hh : tensor<{ty}>")
        n += 1
    if n != 1:
        raise SystemExit(f"expected exactly one f32 HIGHEST convolution, found {n}")
    return "\n".join(out) + "\n"


def main(argv):
    if len(argv) < 3:
        raise SystemExit(__doc__)
    root, outd, wids = argv[0], argv[1], argv[2:]
    os.makedirs(outd, exist_ok=True)
    for wid in wids:
        fam, shape, _kind = wid.split("/")
        src = os.path.join(root, "artifacts/mlir/x64_prec-highest_sdpa-ref", fam, shape, "w.mlir")
        dst = os.path.join(outd, wid.replace("/", "__") + ".mlir")
        if os.path.exists(dst):
            raise SystemExit(f"{dst} exists; never overwritten")
        with open(src) as f:
            text = f.read()
        with open(dst, "w") as f:
            f.write(edit(text))
        print("wrote", dst)


if __name__ == "__main__":
    main(sys.argv[1:])
