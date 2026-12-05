"""Round-evaluation shape generators of the v2 families (tools/harness/workloads_v2.py), added to
tools/harness/shapes.py's GEN at the end of that file; no generator defined there is changed.

Same interface as shapes.py: gen(rng, toks, tuples, dropped) -> [(role, shape)], mem(shape) ->
(host oracle bytes, device bytes). generate_eval() draws from them with the round's frozen seed when
the candidate is frozen (references/PROTOCOL.md section 2).

The space each generator draws from is the variant space of the family's training units (head
sizes, causal, softcap, grouped-query heads, paged or slotted cache), stated below, with sizes drawn
log-uniformly inside the ranges of the contract text in inputs/pairing_table.json. It is fixed here,
before any pairing result of the family exists.
"""
import math

from harness.shapes import loguni, seen

# head sizes of the batch-1 units of each family (round_workloads_v2.json); the eval set draws from these
HD = {
    "v2a_prefill_f16": (64, 96, 128, 192, 256),
    "v2a_prefill_bf16": (32, 128, 192, 256),
    "v2a_dec_f16": (32, 64, 96, 128, 192, 256),
    "v2a_dec_bf16": (64, 96, 128, 192),
    "v2a_paged_f16": (64, 96, 192),
    "v2a_paged_bf16": (64, 192, 256),
    "v2a_varlen_f16": (64, 128),
}


def _heads(rng):
    """(Hq, Hkv): multi-head or grouped-query (group 2, 4 or 8), as in current models."""
    Hq = rng.choice((8, 16, 32))
    g = rng.choice((1, 1, 2, 4, 8))
    while Hq % g or Hq // g < 1:
        g //= 2
    return Hq, Hq // g


def _draw(rng, toks, tuples, dropped, f, tries=1000):
    for _ in range(tries):
        s = f()
        if s is None:
            continue
        if seen(s, toks, tuples):
            dropped["excluded"] += 1
            continue
        return s
    return None


def prefill_gen(fam):
    def gen(rng, toks, tuples, dropped):
        def f():
            D = rng.choice(HD[fam])
            Hq, Hkv = _heads(rng)
            S = loguni(rng, 256, 4096)
            B = loguni(rng, 1, 8)
            if B * Hq * S * S > 1 << 29:
                return None
            return (B, Hq, Hkv, S, D, rng.choice((0, 1)), rng.choice((0, 0, 50)))
        return [("random", _draw(rng, toks, tuples, dropped, f))]

    def mem(s):
        B, Hq, Hkv, S, D = s[:5]
        n_in = B * D * S * (Hq + 2 * Hkv)
        return n_in * (2 + 4 + 8) + min(S, 512) * S * 8 * 4 + B * Hq * S * D * 8, n_in * 2 + B * Hq * S * S * 8
    return gen, mem


def dec_gen(fam):
    def gen(rng, toks, tuples, dropped):
        def f():
            D = rng.choice(HD[fam])
            Hq, Hkv = _heads(rng)
            Sq = rng.choice((1, 1, 2, 4, 8))
            Sk = loguni(rng, 1024, 16384)
            B = loguni(rng, 1, 16)
            causal = rng.choice((0, 1)) if Sq > 1 else 0
            if 2 * B * Hkv * Sk * D * 2 * 2 > 4 << 30:
                return None
            return (B, Hq, Hkv, Sq, Sk, D, causal, rng.choice((0, 0, 50)), 2 * B)
        return [("random", _draw(rng, toks, tuples, dropped, f))]

    def mem(s):
        B, Hq, Hkv, Sq, Sk, D, _, _, Bc = s
        n_cache = Bc * Hkv * Sk * D
        return n_cache * 2 * (2 + 4) + B * Hq * Sq * D * 8 * 2, n_cache * 2 * 2 + B * Hkv * Sk * D * 2 * 2
    return gen, mem


def paged_gen(fam):
    def gen(rng, toks, tuples, dropped):
        def f():
            D = rng.choice(HD[fam])
            Hq, Hkv = _heads(rng)
            Sq = rng.choice((1, 1, 4, 128, 512))
            page = 64
            Sk = loguni(rng, 1024, 16384) // page * page
            B = loguni(rng, 1, 8)
            if Sk < max(page, Sq) or B * Hkv * Sk * D * 2 * 2 > 4 << 30 or B * Hq * Sq * Sk > 1 << 29:
                return None
            causal = rng.choice((0, 1)) if Sq > 1 else 0
            return (B, Hq, Hkv, Sq, Sk, D, causal, rng.choice((0, 0, 50)), page)
        return [("random", _draw(rng, toks, tuples, dropped, f))]

    def mem(s):
        B, Hq, Hkv, Sq, Sk, D = s[:6]
        n_cache = B * Hkv * Sk * D
        return n_cache * 2 * (2 + 4 + 8) + B * Hq * Sq * Sk * 8, n_cache * 2 * 2 * 2 + B * Hq * Sq * Sk * 8
    return gen, mem


def varlen_gen(rng, toks, tuples, dropped):
    def f():
        D = rng.choice(HD["v2a_varlen_f16"])
        H = rng.choice((8, 16))
        S = loguni(rng, 256, 2048)
        B = loguni(rng, 2, 16)
        if B * H * S * S > 1 << 29:
            return None
        return (B, H, S, D, rng.choice((0, 1)))
    return [("random", _draw(rng, toks, tuples, dropped, f))]


def varlen_mem(s):
    B, H, S, D, _ = s
    n = B * H * S * D * 3
    return n * (2 + 4 + 8) + S * S * 8 * 4, n * 2 + B * H * S * S * 8


GEN_V2 = {}
for _dt in ("f16", "bf16"):
    GEN_V2[f"v2a_prefill_{_dt}"] = (*prefill_gen(f"v2a_prefill_{_dt}"), None, ["normal", "scaled"])
    GEN_V2[f"v2a_dec_{_dt}"] = (*dec_gen(f"v2a_dec_{_dt}"), None, ["normal", "scaled"])
    GEN_V2[f"v2a_paged_{_dt}"] = (*paged_gen(f"v2a_paged_{_dt}"), None, ["normal", "scaled"])
GEN_V2["v2a_varlen_f16"] = (varlen_gen, varlen_mem, None, ["normal", "scaled"])


# ---- attention backward (batch B2): the variant space of the FlashAttention-2/3 backward units (head sizes, causal, softcap,
# grouped-query heads); B*Hq*S*S <= 2**28, half the forward's cap, since the module keeps four S x S intermediates
HD["v2b_bwd_f16"] = (32, 64, 96, 128, 192, 256)
HD["v2b_bwd_bf16"] = (64, 128, 192, 256)


def bwd_gen(fam):
    def gen(rng, toks, tuples, dropped):
        def f():
            D = rng.choice(HD[fam])
            Hq, Hkv = _heads(rng)
            S = loguni(rng, 256, 4096)
            B = loguni(rng, 1, 8)
            if B * Hq * S * S > 1 << 28:
                return None
            return (B, Hq, Hkv, S, D, rng.choice((0, 1)), rng.choice((0, 0, 50)))
        return [("random", _draw(rng, toks, tuples, dropped, f))]

    def mem(s):
        B, Hq, Hkv, S, D = s[:5]
        n_in = B * D * S * (2 * Hq + 2 * Hkv)
        return n_in * (2 + 4 + 8) * 2 + S * S * 8 * 6, n_in * 2 * 2 + B * Hq * S * S * (2 + 4 * 3)
    return gen, mem


for _dt in ("f16", "bf16"):
    GEN_V2[f"v2b_bwd_{_dt}"] = (*bwd_gen(f"v2b_bwd_{_dt}"), None, ["normal", "scaled"])


# ---- convolution gradients (batch B2): the variant space of the CUTLASS dgrad/wgrad units (unity and strided, 1x1 and 3x3
# filters, aligned and unaligned channel counts), sizes of convolutional networks: 2-D spatial 7..112, channels 16..512;
# 3-D depth 4..32, spatial 7..56, channels 16..256. pad = filter // 2. Output and inputs <= 1 GiB each.
def conv_gen(nd):
    def gen(rng, toks, tuples, dropped):
        def f():
            st = rng.choice((1, 1, 2))
            R = rng.choice((1, 3, 3))
            ch = (16, 32, 64, 128, 256, 512) if nd == 2 else (16, 32, 64, 128, 256)
            C, K = rng.choice(ch), rng.choice(ch)
            if rng.random() < 0.25:     # an unaligned channel count, as the align1/2/4 units handle
                C -= rng.choice((1, 2, 4))
            if nd == 2:
                H = rng.choice((7, 14, 28, 56, 112))
                N = loguni(rng, 1, 64)
                s = (N, H, H, C, K, R, R, st, R // 2)
                n_sp = N * H * H
            else:
                D, H = rng.choice((4, 8, 16, 32)), rng.choice((7, 14, 28, 56))
                N = loguni(rng, 1, 8)
                s = (N, D, H, H, C, K, R, R, R, st, R // 2)
                n_sp = N * D * H * H
            if n_sp * max(C, K) * 4 > 1 << 30 or n_sp * C * K * R ** nd > 1 << 40:
                return None
            return s
        return [("random", _draw(rng, toks, tuples, dropped, f))]

    def mem(s):
        n_sp = math.prod(s[:nd + 1])
        C, K = s[nd + 1], s[nd + 2]
        n = n_sp * (C + K) + K * C * math.prod(s[nd + 3:2 * nd + 3])
        return n * (4 + 8) * 2, n * 4 * 2
    return gen, mem


for _op in ("dgrad", "wgrad"):
    for _nd in (2, 3):
        for _dt in ("f16", "f16f32", "f32"):
            if _nd == 3 and _dt == "f16":
                continue
            GEN_V2[f"v2c_{_op}{_nd}d_{_dt}"] = (*conv_gen(_nd), None, ["normal", "scaled"])


# ---- transformer-block fusions (batch B1): sizes of transformer layers, drawn log-uniformly
def _mult(v, m):
    return max(m, int(round(v / m)) * m)


def swiglu_gen(rng, toks, tuples, dropped):
    def f():
        M = _mult(loguni(rng, 256, 8192), 8)
        K = _mult(loguni(rng, 1024, 8192), 64)
        N = _mult(K * rng.choice((2.0, 2.6875, 3.5)), 64)
        return (M, N, K) if M * N * K <= 1 << 38 else None
    return [("random", _draw(rng, toks, tuples, dropped, f))]


def ln_gemm_gen(rng, toks, tuples, dropped):
    def f():
        T = _mult(loguni(rng, 512, 16384), 8)
        H = rng.choice((512, 768, 1024, 1280, 1536, 2048))
        return (T, H, 4 * H)
    return [("random", _draw(rng, toks, tuples, dropped, f))]


def bmm_merge_gen(rng, toks, tuples, dropped):
    def f():
        S = _mult(loguni(rng, 128, 2048), 8)
        return (loguni(rng, 1, 32), 12, S, rng.choice((64, 128)), S)
    return [("random", _draw(rng, toks, tuples, dropped, f))]


def gather_gemm_gen(rng, toks, tuples, dropped):
    def f():
        N = _mult(loguni(rng, 2048, 32768), 8)
        K = _mult(loguni(rng, 1024, 8192), 64)
        M = _mult(loguni(rng, 1024, 8192), 64)
        I = _mult(N / rng.choice((2, 4, 8, 16)), 8)
        return (N, K, M, I) if N * M * 4 * 3 <= 4 << 30 else None
    return [("random", _draw(rng, toks, tuples, dropped, f))]


GEN_V2.update({
    "v2_swiglu_bf16": (swiglu_gen, lambda s: ((s[0] * s[2] + 2 * s[1] * s[2]) * 14 + s[0] * s[1] * 24, (s[0] * s[2] + 2 * s[1] * s[2] + 3 * s[0] * s[1]) * 2),
                       None, ["normal", "scaled"]),
    "v2_ln_gemm_f16": (ln_gemm_gen, lambda s: ((s[0] * s[1] + s[1] * s[1] + s[2] * s[1]) * 14 + s[0] * (s[1] + s[2]) * 24,
                                               (s[0] * s[1] + s[1] * s[1] + s[2] * s[1] + s[0] * (2 * s[1] + s[2])) * 2), None, ["normal", "scaled"]),
    "v2_bmm_merge_f16": (bmm_merge_gen, lambda s: (s[0] * s[1] * (s[2] * s[4] + s[4] * s[3]) * 14 + s[0] * s[1] * s[2] * s[3] * 24,
                                                   s[0] * s[1] * (s[2] * s[4] + s[4] * s[3] + 2 * s[2] * s[3]) * 2), None, ["normal", "scaled"]),
    "v2_gather_gemm_f16": (gather_gemm_gen, lambda s: ((s[0] * s[1] + s[1] * s[2]) * 14 + s[0] * s[2] * 28, (s[0] * s[1] + s[1] * s[2]) * 2 + s[0] * s[2] * 4 * 3),
                           None, ["normal", "scaled"]),
})


# ---- convolution forward (batch B3, written 2026-11-29 before any pairing of the batch): the variant space of the CUTLASS
# fprop, deconv, group and depthwise units and example programs (unity and strided, 1x1 and 3x3 filters, aligned and unaligned
# channel counts, the epilogues each family's units carry; network stems with 1-8 input channels where the few/fixed-channel
# units are), sizes of convolutional networks as conv_gen. Output and inputs <= 1 GiB each.
def fwd_gen(nd, op, epis, stems=False):
    def gen(rng, toks, tuples, dropped):
        def f():
            if stems and rng.random() < 0.3:   # a stem: few input channels, 7x7 stride 2 (the few/fixed-channel units)
                C, K, H, N = rng.choice((1, 2, 3, 4, 8)), rng.choice((32, 64)), rng.choice((112, 224)), loguni(rng, 1, 32)
                s, n_sp, R = (N, H, H, C, K, 7, 7, 2, 3), N * H * H, 7
            else:
                st = rng.choice((1, 1, 2))
                R = rng.choice((1, 3, 3)) if op == "fprop" else 3
                ch = (16, 32, 64, 128, 256, 512) if nd == 2 else (16, 32, 64, 128, 256)
                C, K = rng.choice(ch), rng.choice(ch)
                if rng.random() < 0.25:     # an unaligned channel count, as the align2/4 units handle
                    C -= rng.choice((1, 2, 4))
                if nd == 2:
                    H, N = rng.choice((7, 14, 28, 56, 112)), loguni(rng, 1, 64)
                    s, n_sp = (N, H, H, C, K, R, R, st, R // 2), N * H * H
                else:
                    D, H, N = rng.choice((4, 8, 16, 32)), rng.choice((7, 14, 28, 56)), loguni(rng, 1, 8)
                    s, n_sp = (N, D, H, H, C, K, R, R, R, st, R // 2), N * D * H * H
            if n_sp * max(C, K) * 4 > 1 << 30 or n_sp * C * K * R ** nd > 1 << 40:
                return None
            return s + (rng.choice(epis),)
        return [("random", _draw(rng, toks, tuples, dropped, f))]

    def mem(s):
        n_sp = math.prod(s[:nd + 1])
        C, K = s[nd + 1], s[nd + 2]
        n = n_sp * (C + 2 * K) + K * C * math.prod(s[nd + 3:2 * nd + 3])
        return n * (4 + 8) * 2, n * 4 * 2
    return gen, mem


def group_gen(rng, toks, tuples, dropped):
    def f():
        g, cg, kg = rng.choice((2, 4, 8)), rng.choice((16, 32, 64, 128, 256)), rng.choice((16, 32, 64, 128, 256))
        H, N, st = rng.choice((7, 14, 28, 56, 112)), loguni(rng, 1, 64), rng.choice((1, 1, 2))
        n_sp = N * H * H
        if n_sp * g * max(cg, kg) * 4 > 1 << 30 or n_sp * g * cg * kg * 9 > 1 << 40:
            return None
        return (N, H, H, g * cg, g * kg, 3, 3, st, 1, g)
    return [("random", _draw(rng, toks, tuples, dropped, f))]


def group_mem(s):
    N, H, W, C, K, R, S, st, pd, g = s
    n = N * H * W * (C + K) + K * R * S * (C // g)
    return n * (4 + 8) * 2, n * 4 * 2


def depthwise_gen(rng, toks, tuples, dropped):
    def f():
        C, H, N = rng.choice((16, 32, 64, 96, 128, 192, 256, 384, 512)), rng.choice((7, 14, 28, 56, 112, 224)), loguni(rng, 1, 64)
        return None if N * H * H * C * 4 > 1 << 30 else (N, H, H, C, 3, 3, 1, 1)
    return [("random", _draw(rng, toks, tuples, dropped, f))]


def depthwise_mem(s):
    n = s[0] * s[1] * s[2] * s[3] * 2 + s[3] * 9
    return n * (4 + 8) * 2, n * 4 * 2


def b2b_gen(rng, toks, tuples, dropped):
    def f():
        H, N, K1 = rng.choice((14, 28, 56, 112)), loguni(rng, 1, 64), rng.choice((128, 256))
        return None if N * H * H * K1 * 4 > 1 << 30 else (N, H, H, 64, 64, K1)
    return [("random", _draw(rng, toks, tuples, dropped, f))]


def b2b_mem(s):
    n = s[0] * s[1] * s[2] * (s[3] + s[4] + s[5]) + s[4] * 9 * s[3] + s[5] * s[4]
    return n * (4 + 8) * 2, n * 4 * 2


def ssr_gen(nd):
    def gen(rng, toks, tuples, dropped):
        def f():
            ch = (16, 32, 64, 128, 256)
            C, K = rng.choice(ch), rng.choice(ch)
            if nd == 2:
                H, N = rng.choice((7, 14, 28, 56, 112)), loguni(rng, 1, 64)
                s, n_sp = (N, H, H, C, K, 3, 3, 1, 1), N * H * H
            else:
                D, H, N = rng.choice((4, 8, 16, 32)), rng.choice((7, 14, 28, 56)), loguni(rng, 1, 8)
                s, n_sp = (N, D, H, H, C, K, 3, 3, 3, 1, 1), N * D * H * H
            return None if n_sp * max(C, K) * 4 > 1 << 30 else s
        return [("random", _draw(rng, toks, tuples, dropped, f))]
    return gen, conv_gen(nd)[1]


GEN_V2.update({
    "v2d_fprop2d_f16": (*fwd_gen(2, "fprop", (0,), stems=True), None, ["normal", "scaled"]),
    "v2d_fprop2d_f16f32": (*fwd_gen(2, "fprop", (0, 1)), None, ["normal", "scaled"]),
    "v2d_fprop2d_f32": (*fwd_gen(2, "fprop", (0, 1, 2)), None, ["normal", "scaled"]),
    "v2d_fprop3d_f16f32": (*fwd_gen(3, "fprop", (0,)), None, ["normal", "scaled"]),
    "v2d_fprop3d_f32": (*fwd_gen(3, "fprop", (0, 2)), None, ["normal", "scaled"]),
    "v2d_deconv2d_f32": (*fwd_gen(2, "deconv", (0, 1, 2)), None, ["normal", "scaled"]),
    "v2d_deconv2d_f16": (*fwd_gen(2, "deconv", (0,)), None, ["normal", "scaled"]),
    "v2d_group2d_f16": (group_gen, group_mem, None, ["normal", "scaled"]),
    "v2d_group2d_f16f32": (group_gen, group_mem, None, ["normal", "scaled"]),
    "v2d_depthwise2d_f16": (depthwise_gen, depthwise_mem, None, ["normal", "scaled"]),
    "v2d_b2b2d_f16": (b2b_gen, b2b_mem, None, ["normal", "scaled"]),
    "v2d_ssr_fprop2d_f16": (*ssr_gen(2), None, ["normal", "scaled"]),
    "v2d_ssr_fprop3d_f16": (*ssr_gen(3), None, ["normal", "scaled"]),
    "v2c_ssr_wgrad2d_f16": (*ssr_gen(2), None, ["normal", "scaled"]),
})


# ---- dense GEMM (batch B4, written 2026-11-30 before any pairing of the batch): the variant space of the CUTLASS units and
# example programs: their operand layouts (ta, tb, tc), decode-like few-row and narrow problems as well as square and long-K
# ones, sizes of current models (rows 16 .. 8192, widths 16 .. 16384, K 256 .. 16384) drawn log-uniformly; multiples of 8 (the
# 16-bit units' 128-bit accesses), of 32 for s8 (the interleaved unit). Each tensor <= 2^27 elements (1 GiB as the f64 oracle's
# copy), the product <= 2^40 multiply-adds (2^38 for f32 and f64, which run on CUDA cores or DMMA).
GEMM_LAYOUTS = {
    "v2e_gemm_f16": ((1, 0, 1), (0, 1, 1), (1, 1, 1), (1, 0, 0)),
    "v2e_gemm_f16f32": ((1, 0, 1), (1, 1, 0)),
    "v2e_gemm_bf16": ((1, 1, 1),),
    "v2e_gemm_bf16f32": ((0, 0, 1),),
    "v2e_gemm_f32": ((0, 0, 1), (1, 0, 1), (0, 0, 0), (0, 1, 1)),
    "v2e_gemm_f64": ((0, 1, 1), (1, 0, 1)),
    "v2e_gemm_s8s32": ((1, 0, 0),),
    "v2e_gemm_s8f16": ((1, 0, 1),),
    "v2e_gemm_s8": ((1, 0, 1),),
    "v2e_gemm_bias_gelu_f16": ((1, 1, 1),),
    "v2e_gemm_kreduce_bf16": ((0, 1, 0),),
    "v2e_gemm_bias_res2_f16": ((1, 1, 1),),
}
GROUPED_LAYOUTS = {"v2e_grouped_f16": ((1, 0, 1), (0, 0, 0)), "v2e_grouped_f32": ((1, 1, 0),), "v2e_grouped_f64": ((1, 1, 0),)}


def s8_shift(K):
    """The requantizing shift of v2e_gemm_s8: the result's standard deviation about 24 of the int8 range's 127."""
    return int(round(math.log2(math.sqrt(K) * 5461 / 24)))


def gemm_gen(fam):
    mult = 32 if fam.startswith("v2e_gemm_s8") else 8
    macs_max = 1 << (38 if fam in ("v2e_gemm_f32", "v2e_gemm_f64") else 40)

    def gen(rng, toks, tuples, dropped):
        def f():
            M = rng.choice((16, 32, 64, 128)) if rng.random() < 0.25 else loguni(rng, 128, 8192)
            N = rng.choice((16, 32, 64)) if rng.random() < 0.1 else loguni(rng, 128, 16384)
            M, N, K = _mult(M, mult), _mult(N, mult), _mult(loguni(rng, 256, 16384), mult)
            if max(M * K, K * N, M * N) > 1 << 27 or M * N * K > macs_max:
                return None
            s = (M, N, K) + tuple(rng.choice(GEMM_LAYOUTS[fam]))
            return s + (s8_shift(K),) if fam == "v2e_gemm_s8" else s
        return [("random", _draw(rng, toks, tuples, dropped, f))]

    def mem(s):
        M, N, K = s[:3]
        n = M * K + K * N + 2 * M * N + M
        return n * (4 + 8) * 2, n * 4 * 2
    return gen, mem


def grouped_gen(fam):
    macs_max = 1 << (38 if fam != "v2e_grouped_f16" else 40)

    def gen(rng, toks, tuples, dropped):
        def f():
            G, Mmax = rng.choice((2, 4, 8, 16, 32)), _mult(loguni(rng, 64, 4096), 8)
            N, K = _mult(loguni(rng, 64, 8192), 8), _mult(loguni(rng, 64, 8192), 8)
            Mt = sum(8 * math.ceil(Mmax * (i + 1) / (8 * G)) for i in range(G))
            if max(Mt * K, G * K * N, Mt * N) > 1 << 27 or Mt * N * K > macs_max:
                return None
            return (G, Mmax, N, K) + tuple(rng.choice(GROUPED_LAYOUTS[fam]))
        return [("random", _draw(rng, toks, tuples, dropped, f))]

    def mem(s):
        G, Mmax, N, K = s[:4]
        Mt = sum(8 * math.ceil(Mmax * (i + 1) / (8 * G)) for i in range(G))
        n = Mt * K + G * K * N + 2 * Mt * N
        return n * (4 + 8) * 2, n * 8 * 2
    return gen, mem


for _f in GEMM_LAYOUTS:
    GEN_V2[_f] = (*gemm_gen(_f), None, ["normal"] if _f.startswith("v2e_gemm_s8") else ["normal", "scaled"])
for _f in GROUPED_LAYOUTS:
    GEN_V2[_f] = (*grouped_gen(_f), None, ["normal", "scaled"])


# ---- beyond dense GEMM (batch B5, written 2026-12-01 before any pairing of the batch): the variant space of the CUTLASS units
# and example programs of each family: their operand layouts, integer sides, conjugations, sides and fill modes; the dimensions
# their kernels tie to their tiles (the fused pairs' N0 = 64, the gather convolution's static image shape) kept; sizes of current
# models drawn log-uniformly. Each tensor <= 2^27 elements, the product <= 2^40 multiply-adds (2^38 for f32, f64 and complex).
B5_VARIANTS = {
    "v2f_mixed_bf16": [(1, 0, 1, 0, 1), (1, 0, 1, 1, 1), (1, 0, 1, 1, 0), (1, 0, 1, 0, 0)],
    "v2f_mixed_bf16f32": [(1, 0, 1, 1, 1), (1, 0, 1, 0, 1)],
    "v2f_mixed_f16": [(1, 0, 1, 1, 1), (1, 0, 1, 1, 0), (1, 0, 1, 0, 1), (1, 0, 1, 0, 0)],
    "v2f_sparse_f16": [(0, 0, 1)],
    "v2f_sparse_f16f32": [(0, 1, 1), (1, 0, 1)],
    "v2f_sparse_f32": [(1, 0, 1)],
    "v2f_sparse_s8s32": [(1, 0, 1)],
    "v2f_cgemm_c64": [(1, 0, 1, 0, 0), (0, 1, 1, 0, 0)],
    "v2f_cgemm_c128": [(1, 1, 0, 1, 0)],
    "v2f_cgemm_planar_f16": [(1, 0, 1, 1, 1)],
}


def b5_gemm_gen(fam):
    big = fam.startswith(("v2f_sparse_f32", "v2f_cgemm_c")) and fam != "v2f_cgemm_planar_f16"
    macs_max = 1 << (38 if big else 40)
    sparse = fam.startswith("v2f_sparse")

    def gen(rng, toks, tuples, dropped):
        def f():
            M = rng.choice((16, 32, 64, 128)) if rng.random() < 0.25 else loguni(rng, 128, 8192)
            N = rng.choice((16, 32, 64)) if rng.random() < 0.25 else loguni(rng, 128, 16384)
            K = loguni(rng, 256, 16384)
            M, N, K = (_mult(M, 32), _mult(N, 32), _mult(K, 128)) if sparse else (_mult(M, 16), _mult(N, 16), _mult(K, 16))
            if fam == "v2f_cgemm_c128":
                M, N, K = min(M, 4096), min(N, 4096), min(K, 4096)
            if max(M * K, K * N, M * N) > 1 << 27 or M * N * K > macs_max:
                return None
            return (M, N, K) + tuple(rng.choice(B5_VARIANTS[fam]))
        return [("random", _draw(rng, toks, tuples, dropped, f))]

    def mem(s):
        M, N, K = s[:3]
        n = M * K + K * N + 3 * M * N
        return n * (16 + 16) * 2, n * 8 * 2
    return gen, mem


def ell_gen(rng, toks, tuples, dropped):
    def f():
        bs = rng.choice((16, 32))
        M, N, K = _mult(loguni(rng, 256, 8192), 128), _mult(loguni(rng, 128, 8192), 128), _mult(loguni(rng, 512, 16384), 128)
        ec = _mult(K * rng.choice((0.125, 0.25, 0.5)), bs)
        if max(M * K, K * N, M * N) > 1 << 27 or M * N * K > 1 << 40:
            return None
        return (M, N, K, 1, 0, 0, ec, bs)
    return [("random", _draw(rng, toks, tuples, dropped, f))]


def _square_gen(op):
    variants = {"v2f_syrk_f32": [(0, 1, 1)], "v2f_syrk_f64": [(0, 0, 1)],
                "v2f_symm_f32": [(0, 0, 0, 0, 0), (1, 1, 0, 0, 0)],
                "v2f_trmm_f32": [(1, 1, 0, 0, 1, 1), (0, 0, 0, 0, 1, 1)], "v2f_trmm_f64": [(1, 1, 0, 0, 0, 0)]}[op]
    f64 = op.endswith("f64")
    hi = 4096 if f64 else 8192

    def gen(rng, toks, tuples, dropped):
        def f():
            A, B = _mult(loguni(rng, 64, hi), 16), _mult(loguni(rng, 64, hi), 16)
            if A * B * max(A, B) > 1 << 38 or max(A, B) ** 2 > 1 << 27:
                return None
            return (A, B) + tuple(rng.choice(variants))
        return [("random", _draw(rng, toks, tuples, dropped, f))]

    def mem(s):
        A, B = s[:2]
        n = 3 * max(A, B) ** 2 + 2 * A * B
        return n * 8 * 3, n * 8 * 2
    return gen, mem


def s8_shift2(N0):
    """The second requantizing shift of the int8 fused pairs: h is a ReLU of about N(0, 24^2), so E[h^2] ~ 288."""
    return int(round(math.log2(math.sqrt(N0 * 288 * 5461) / 24)))


def b2b_gemm_gen(fam):
    def gen(rng, toks, tuples, dropped):
        def f():
            M = _mult(loguni(rng, 256, 131072), 128)
            N1 = rng.choice((128, 256))
            if fam == "v2f_b2b_grouped_f16":
                G, Mmax, K0 = rng.choice((2, 4, 8, 16, 32)), _mult(loguni(rng, 64, 4096), 8), _mult(loguni(rng, 64, 2048), 64)
                Mt = sum(8 * math.ceil(Mmax * (i + 1) / (8 * G)) for i in range(G))
                return None if Mt * max(K0, N1) > 1 << 27 else (G, Mmax, K0, 64, 128)
            if fam == "v2f_b2b_gemm_s8":
                K0 = _mult(loguni(rng, 64, 1024), 64)
                return None if M * max(K0, N1) > 1 << 27 else (M, K0, 64, N1, s8_shift(K0), s8_shift2(64))
            K0 = _mult(loguni(rng, 64, 2048), 64)
            return None if M * max(K0, N1) > 1 << 27 else (M, K0, 64, N1)
        return [("random", _draw(rng, toks, tuples, dropped, f))]

    def mem(s):
        n = (sum(8 * math.ceil(s[1] * (i + 1) / (8 * s[0])) for i in range(s[0])) * (s[2] + s[4] + s[3]) + s[0] * s[3] * (s[2] + s[4])
             if fam == "v2f_b2b_grouped_f16" else s[0] * (s[1] + s[2] + s[3]) + s[2] * (s[1] + s[3]))
        return n * (4 + 8) * 2, n * 4 * 2
    return gen, mem


def b2b2d_s8_gen(rng, toks, tuples, dropped):
    def f():
        H, N, K1 = rng.choice((14, 28, 56, 112)), loguni(rng, 1, 64), rng.choice((128, 256))
        return None if N * H * H * K1 > 1 << 27 else (N, H, H, 64, 64, K1, s8_shift(9 * 64), s8_shift2(64))
    return [("random", _draw(rng, toks, tuples, dropped, f))]


def gather_conv3d_gen(rng, toks, tuples, dropped):
    def f():
        return (_mult(loguni(rng, 4, 65536), 4), 6, 4, 4, 64, 128, 3, 3, 3)
    return [("random", _draw(rng, toks, tuples, dropped, f))]


GEN_V2.update({f: (*b5_gemm_gen(f), None, ["normal"] if f.endswith("s8s32") else ["normal", "scaled"]) for f in B5_VARIANTS})
GEN_V2.update({
    "v2f_ell_f16": (ell_gen, b5_gemm_gen("v2f_sparse_f16")[1], None, ["normal", "scaled"]),
    **{op: (*_square_gen(op), None, ["normal", "scaled"])
       for op in ("v2f_syrk_f32", "v2f_syrk_f64", "v2f_symm_f32", "v2f_trmm_f32", "v2f_trmm_f64")},
    "v2f_b2b_gemm_f16": (*b2b_gemm_gen("v2f_b2b_gemm_f16"), None, ["normal", "scaled"]),
    "v2f_b2b_grouped_f16": (*b2b_gemm_gen("v2f_b2b_grouped_f16"), None, ["normal", "scaled"]),
    "v2f_b2b_gemm_s8": (*b2b_gemm_gen("v2f_b2b_gemm_s8"), None, ["normal"]),
    "v2f_b2b2d_s8": (b2b2d_s8_gen, b2b_mem, None, ["normal"]),
    "v2f_gather_conv3d_f32": (gather_conv3d_gen, lambda s: (s[0] * 6 * 4 * 4 * 64 * 2 * 8 * 3, s[0] * 6 * 4 * 4 * 64 * 4 * 3),
                              None, ["normal", "scaled"]),
})
