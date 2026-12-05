#!/usr/bin/env python3
"""Round r05 (run v2) discriminating experiment X2 for the int8 fused conv pair (v2f_b2b2d_s8). Training workloads only;
no evaluation data.

XLA v4 runs both convolutions of the pair as cuDNN int8 convolutions with an f32 output (s8 inputs; scale, bias and ReLU
fused: __cudnn$convBiasActivationForward), whose kernels are cuDNN's non-vectorized int8x4 ones
(_5x_cudnn_ampere_fp32_icudnn_int8x4_*_nhwc_tn: 232 us and 86 us of XLA's 404 us at 32x56x56x64x64x128, where CUTLASS
example 13's fused IMMA kernel takes 136 us for the pair), and requantizes each output in a separate kernel (27 us and
50 us). The frontend states the contract's requantization as convert<s8>(clip(round_nearest_even(relu(2^-s acc + b)),
-128, 127)); XLA's FuseConvertToS8 (xla/backends/gpu/transforms/cudnn_fused_conv_rewriter.cc:1457 at e605e44) folds
convert<s8>(clamp(-128, conv, 127)) into an s8-output convolution, but not with the round_nearest_even between the conv
and the clamp, so the conv keeps its f32 output and cannot be vectorized to int8x32.

Question: if the pattern matched, what would cuDNN give (kernels, time), and does cuDNN's int8 output conversion round
to nearest even (the program then matches the contract's oracle exactly)? This writes, for each workload given, a
hand-edited copy of its exported StableHLO in which the two private functions @round and @round_1 (each one
stablehlo.round_nearest_even) return their argument unchanged; every other op is unchanged. In StableHLO semantics the
edited module truncates toward zero at the f32 -> s8 convert, so it can match the oracle only through the fusion (cuDNN's
conversion) and not by itself: a pass is evidence for the fusion and for cuDNN's rounding, a mismatch at ties is evidence
against.

    python3 -I gen_x2.py <repo root> <out dir> <wid> [<wid> ...]

The exported module is read from artifacts/mlir/x64_prec-highest_sdpa-ref/<family>/<shape>/w.mlir. Output:
<out dir>/<wid with / as __>.mlir; existing files are never overwritten.
"""
import os
import re
import sys

ROUND = re.compile(r"(  func\.func private @round(?:_\d+)?\(%arg0: (tensor<[^>]+>)\) -> tensor<[^>]+> \{\n)"
                   r"    %0 = stablehlo\.round_nearest_even %arg0 : tensor<[^>]+>\n"
                   r"    return %0 : (tensor<[^>]+>)\n")


def edit(text):
    n = 0

    def sub(m):
        nonlocal n
        n += 1
        return f"{m.group(1)}    return %arg0 : {m.group(3)}\n"

    return ROUND.sub(sub, text), n


def main():
    root, out_dir, wids = sys.argv[1], sys.argv[2], sys.argv[3:]
    os.makedirs(out_dir, exist_ok=True)
    for wid in wids:
        fam, shape, kind = wid.split("/")
        if fam != "v2f_b2b2d_s8":
            raise SystemExit(f"{wid}: X2 is for v2f_b2b2d_s8 only")
        src = os.path.join(root, "artifacts/mlir/x64_prec-highest_sdpa-ref", fam, shape, "w.mlir")
        dst = os.path.join(out_dir, wid.replace("/", "__") + ".mlir")
        if os.path.exists(dst):
            print(f"{wid}: {dst} exists, kept")
            continue
        text = open(src).read()
        new, n = edit(text)
        want = len(re.findall(r"stablehlo\.round_nearest_even", text))
        if n != 2 or want != 2 or "round_nearest_even" in new:
            raise SystemExit(f"{wid}: {n} of {want} round functions edited")
        with open(dst, "x") as f:
            f.write(new)
        print(f"{wid}: {n} round functions made the identity -> {dst}")


if __name__ == "__main__":
    main()
