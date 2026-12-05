"""Variant X3c (copied from gen_x3b.py; X3b's changes kept): dQ is accumulated inside the dk/dv kernel, as
FlashAttention does: each (key tile, query tile) pair adds its partial dS . k into an f32 dQ buffer with atomic adds
(tt.atomic_rmw fadd), so the separate dq kernel and its two recompute GEMMs disappear (7 GEMMs per tile pair instead
of 9). Kernel 1 zeroes the buffer; the dk/dv custom call receives it as operand 5 aliased to its result 2
(output_operand_aliases); the module then converts it to the input dtype and multiplies by the program's scale
constant, the program's own ops for dq. The order of the atomic additions is not fixed: dQ is not bitwise
deterministic (the oracle bounds it; a candidate would keep the deterministic form under XLA's determinism options).

Variant X3b of experiment X3 (copied from gen_x3.py, which step 122 ran; this file changes only what is listed
here): (1) the probabilities are exp(s - lse) with lse = m + log(l) from kernel 1, so no division per element
(FlashAttention's form; the stats tensor holds rows [lse, D]); (2) the dq and dk/dv kernels load each tile once and
transpose it in registers (tt.trans) instead of loading q, do and k a second time in transposed order; (3) a tanh of
the input dtype uses the hardware approximation tanh.approx.f32, as round r01's fused forward (c1) does.

Discriminating experiment X3 of round r02 (v2 run, S2-S4; training workloads only): the fused form of the attention
backward, stated explicitly as three hand-written Triton IR kernels (three __gpu$xla.gpu.triton custom calls in one
module), instantiated by plain string substitution as a compiler emitter would do it (round r01's X1b method,
rounds/r01/inspect/experiments/inputs/x1_fused_attention/gen_x1b.py).

It tests the diagnosis of gap r02-g1 before any XLA source change: XLA's program materializes the [S, S] scores,
probabilities and their gradients (two GEMM outputs, two elementwise passes, three GEMMs that read them back) and
computes every masked causal tile; a fused form keeps those tiles on chip and skips masked tiles. If the fused form is
not faster than XLA's program on the training shapes, the diagnosis is wrong.

Semantics follow the frontend's program (tools/harness/workloads_v2.py attn_bwd_compose; the exported module
artifacts/mlir/.../v2b_bwd_*/<shape>/w.mlir), op by op where the fused form allows:
  qs = q * c (input dtype T; c = the program's constant 1/sqrt(D) in T);  s = dot(qs, k^T) accumulated in f32 and
  rounded to T (the dot's result type); softcap: s / cap, tanh, * cap, each rounded to T; then f32; the causal mask
  (col <= row + Sk - Sq) and the key bound set -inf; p = exp(s - m) / l in f32 with m the row max and l the row sum of
  exp(s - m); dv = dot(round_T(p)^T, do); dp = dot(do, v^T) rounded to T, then f32; D = rowsum(dp * p);
  ds = p * (dp - D) [* (1 - t*t), t the tanh output in T, under softcap], rounded to T; dq = round_T(dot(ds, k)) * c;
  dk = round_T(dot(ds^T, q)) * c; grouped-query heads sum dk and dv over the group.
What the fused form changes (all checked by the oracle):
  - m, l and D come from an online pass (kernel 1: running max with rescaling, as FlashAttention), so l and D are sums
    in a different order with rescaled terms; D is computed as rowsum(dp * exp(s - m)) / l;
  - the reduction orders of every dot differ, as in any fusion;
  - grouped-query heads: dk and dv are summed over the group in the f32 accumulator, where the program rounds each
    head's gradient to T and sums those in f32 (fewer roundings).
Kernels (no atomics, deterministic):
  K1 stats  one program per (query tile, batch, query head): loops over key tiles; s and dp tiles (2 dots per tile);
            writes m, l, D as f32 rows of a [3, B*Hq*S] tensor.
  K2 dq     one program per (query tile, batch, query head): loops over key tiles; s, dp, then dq += ds . k (3 dots).
  K3 dkdv   one program per (key tile, batch, KV head): loops over the query heads of the group and the query tiles;
            s^T, dp^T, then dv += p^T . do and dk += ds^T . q (4 dots).
Causal programs skip the tiles that the mask removes entirely (K1/K2: key tiles past the diagonal; K3: query tiles
before it).

Usage (string formatting only, no device): python3 -I gen_x3.py OUTDIR [--cfg K1BM,K1BN,K1W,K1S/K2BM,K2BN,K2W,K2S/K3BN,K3BM,K3W,K3S] [--suffix NAME] WID ...
"""
import json
import math
import os
import sys

import numpy as np


def pow2_at_least(n):
    p = 1
    while p < n:
        p *= 2
    return p


def default_cfg(Dp):
    """((BM, BN, warps, stages) of K1, of K2, (BN, BM, warps, stages) of K3)."""
    if Dp <= 64:
        return (128, 64, 4, 3), (128, 64, 8, 2), (64, 64, 8, 2)
    return (128, 64, 8, 2), (64, 64, 4, 2), (64, 64, 8, 2)


def thex(x, dt):
    """MLIR hex literal of a scalar in the element type (exact bits of the program's constant)."""
    if dt == "f16":
        return "0x%04X" % np.array(x, np.float16).view(np.uint16)
    if dt == "bf16":
        b = int(np.array(x, np.float32).view(np.uint32))
        r = ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) & 0xFFFF
        return "0x%04X" % r
    if dt == "f32":
        return "0x%08X" % int(np.array(x, np.float32).view(np.uint32))
    raise ValueError(dt)


class IR:
    """Minimal Triton IR writer: unique SSA names, full tile types."""

    def __init__(self, T):
        self.L, self.n, self.depth, self.T = [], 0, 2, T
        self._ptypes = {}  # pointer SSA name -> element type

    def fresh(self, base="v"):
        self.n += 1
        return f"%{base}{self.n}"

    def emit(self, s):
        self.L.append("  " * self.depth + s)

    # --- scalars
    def ci32(self, x):
        r = self.fresh("c")
        self.emit(f"{r} = arith.constant {int(x)} : i32")
        return r

    def ci64(self, x):
        r = self.fresh("c")
        self.emit(f"{r} = arith.constant {int(x)} : i64")
        return r

    def sop(self, op, a, b, ty="i32"):
        r = self.fresh()
        self.emit(f"{r} = arith.{op} {a}, {b} : {ty}")
        return r

    def ext64(self, a):
        r = self.fresh()
        self.emit(f"{r} = arith.extsi {a} : i32 to i64")
        return r

    def addptr_s(self, p, off):
        r = self.fresh("p")
        self.emit(f"{r} = tt.addptr {p}, {off} : !tt.ptr<{self.ptype(p)}>, i64")
        return r

    def ptype(self, p):
        return self._ptypes[p]

    def set_ptype(self, p, t):
        self._ptypes[p] = t

    # --- tensors
    @staticmethod
    def tt(shape, et):
        return "tensor<" + "x".join(str(s) for s in shape) + f"x{et}>"

    def rng(self, n):
        r = self.fresh("r")
        self.emit(f"{r} = tt.make_range {{end = {n} : i32, start = 0 : i32}} : tensor<{n}xi32>")
        return r

    def splat(self, a, shape, et):
        r = self.fresh()
        self.emit(f"{r} = tt.splat {a} : {et} -> {self.tt(shape, et)}")
        return r

    def cst(self, val, shape, et):
        r = self.fresh("k")
        self.emit(f"{r} = arith.constant dense<{val}> : {self.tt(shape, et)}")
        return r

    def expand(self, a, n, axis, et="i32"):
        r = self.fresh()
        dst = (n, 1) if axis == 1 else (1, n)
        self.emit(f"{r} = tt.expand_dims {a} {{axis = {axis} : i32}} : tensor<{n}x{et}> -> {self.tt(dst, et)}")
        return r

    def bcast(self, a, src, dst, et):
        r = self.fresh()
        self.emit(f"{r} = tt.broadcast {a} : {self.tt(src, et)} -> {self.tt(dst, et)}")
        return r

    def op(self, op, a, b, shape, et):
        r = self.fresh()
        self.emit(f"{r} = arith.{op} {a}, {b} : {self.tt(shape, et)}")
        return r

    def cmpi(self, pred, a, b, shape):
        r = self.fresh("m")
        self.emit(f"{r} = arith.cmpi {pred}, {a}, {b} : {self.tt(shape, 'i32')}")
        return r

    def cmpf(self, pred, a, b, shape):
        r = self.fresh("m")
        self.emit(f"{r} = arith.cmpf {pred}, {a}, {b} : {self.tt(shape, 'f32')}")
        return r

    def andi(self, a, b, shape):
        r = self.fresh("m")
        self.emit(f"{r} = arith.andi {a}, {b} : {self.tt(shape, 'i1')}")
        return r

    def select(self, c, a, b, shape, et):
        r = self.fresh()
        self.emit(f"{r} = arith.select {c}, {a}, {b} : {self.tt(shape, 'i1')}, {self.tt(shape, et)}")
        return r

    def truncf(self, a, shape, et):
        r = self.fresh()
        self.emit(f"{r} = arith.truncf {a} : {self.tt(shape, 'f32')} to {self.tt(shape, et)}")
        return r

    def extf(self, a, shape, et):
        r = self.fresh()
        self.emit(f"{r} = arith.extf {a} : {self.tt(shape, et)} to {self.tt(shape, 'f32')}")
        return r

    def exp(self, a, shape):
        r = self.fresh()
        self.emit(f"{r} = math.exp {a} : {self.tt(shape, 'f32')}")
        return r

    def trans(self, a, shape, et):
        R, C = shape
        r = self.fresh("tr")
        self.emit(f"{r} = tt.trans {a} {{order = array<i32: 1, 0>}} : {self.tt((R, C), et)} -> {self.tt((C, R), et)}")
        return r

    def tanh_approx(self, a, shape):
        r = self.fresh()
        self.emit(f'{r} = tt.elementwise_inline_asm "tanh.approx.f32 $0, $1;" {{constraints = "=f,f", packed_element = 1 : i32, pure = true}} '
                  f"{a} : {self.tt(shape, 'f32')} -> {self.tt(shape, 'f32')}")
        return r

    def log(self, a, shape):
        r = self.fresh()
        self.emit(f"{r} = math.log {a} : {self.tt(shape, 'f32')}")
        return r

    def tanh(self, a, shape):
        r = self.fresh()
        self.emit(f'{r} = tt.extern_elementwise {a} {{libname = "", libpath = "", pure = true, symbol = "__nv_tanhf"}} : '
                  f"({self.tt(shape, 'f32')}) -> {self.tt(shape, 'f32')}")
        return r

    def dot(self, a, b, c, M, N, K, et):
        r = self.fresh("d")
        self.emit(f"{r} = tt.dot {a}, {b}, {c}, inputPrecision = tf32 : {self.tt((M, K), et)} * {self.tt((K, N), et)} -> {self.tt((M, N), 'f32')}")
        return r

    def reduce(self, a, shape, kind):
        """Row reduction (axis 1) of an f32 [R, C] tile."""
        R, C = shape
        r = self.fresh("red")
        x0, x1, y = self.fresh("x"), self.fresh("x"), self.fresh("y")
        self.emit(f'{r} = "tt.reduce"({a}) <{{axis = 1 : i32}}> ({{')
        self.emit(f"^bb0({x0}: f32, {x1}: f32):")
        self.emit(f"  {y} = arith.{'maximumf' if kind == 'max' else 'addf'} {x0}, {x1} : f32")
        self.emit(f"  tt.reduce.return {y} : f32")
        self.emit(f"}}) : ({self.tt((R, C), 'f32')}) -> tensor<{R}xf32>")
        return r

    def colreduce(self, a, shape, kind):
        """Column reduction (axis 0) of an f32 [R, C] tile."""
        R, C = shape
        r = self.fresh("red")
        x0, x1, y = self.fresh("x"), self.fresh("x"), self.fresh("y")
        self.emit(f'{r} = "tt.reduce"({a}) <{{axis = 0 : i32}}> ({{')
        self.emit(f"^bb0({x0}: f32, {x1}: f32):")
        self.emit(f"  {y} = arith.{'maximumf' if kind == 'max' else 'addf'} {x0}, {x1} : f32")
        self.emit(f"  tt.reduce.return {y} : f32")
        self.emit(f"}}) : ({self.tt((R, C), 'f32')}) -> tensor<{C}xf32>")
        return r

    def ptrs(self, base, offs, shape, et):
        s = self.splat(base, shape, f"!tt.ptr<{et}>")
        r = self.fresh("pt")
        self.emit(f"{r} = tt.addptr {s}, {offs} : {self.tt(shape, '!tt.ptr<' + et + '>')}, {self.tt(shape, 'i32')}")
        return r

    def load(self, p, mask, other, shape, et):
        r = self.fresh("ld")
        self.emit(f"{r} = tt.load {p}, {mask}, {other} : {self.tt(shape, '!tt.ptr<' + et + '>')}")
        return r

    def store(self, p, val, mask, shape, et):
        self.emit(f"tt.store {p}, {val}, {mask} : {self.tt(shape, '!tt.ptr<' + et + '>')}")


class Shape:
    def __init__(self, wid):
        fam, shape, kind = wid.split("/")
        self.fam, self.kind = fam, kind
        self.B, self.Hq, self.Hkv, self.S, self.D, causal, softcap = (int(x) for x in shape.split("x"))
        self.causal, self.softcap = bool(causal), float(softcap)
        self.T = {"v2b_bwd_f16": "f16", "v2b_bwd_bf16": "bf16"}[fam]
        self.G = self.Hq // self.Hkv
        self.Dp = max(16, pow2_at_least(self.D))
        self.scale = 1.0 / math.sqrt(self.D)  # the program's constant is this value rounded to T


def tile_2d(ir, rows, R, cols, C, row_stride, row_bound, col_bound):
    """Offsets rows[:, None] * row_stride + cols[None, :] of an [R, C] tile, and the mask rows < row_bound and
    cols < col_bound. rows: tensor<R>, cols: tensor<C> (i32)."""
    re_ = ir.expand(rows, R, 1)
    st = ir.cst(row_stride, (R, 1), "i32")
    rs = ir.op("muli", re_, st, (R, 1), "i32")
    rsb = ir.bcast(rs, (R, 1), (R, C), "i32")
    ce = ir.expand(cols, C, 0)
    ceb = ir.bcast(ce, (1, C), (R, C), "i32")
    offs = ir.op("addi", rsb, ceb, (R, C), "i32")
    rb = ir.cst(row_bound, (R, 1), "i32")
    rm = ir.cmpi("slt", re_, rb, (R, 1))
    rmb = ir.bcast(rm, (R, 1), (R, C), "i1")
    cb = ir.cst(col_bound, (1, C), "i32")
    cm = ir.cmpi("slt", ce, cb, (1, C))
    cmb = ir.bcast(cm, (1, C), (R, C), "i1")
    return offs, ir.andi(rmb, cmb, (R, C))


def tile_2d_t(ir, rows, R, cols, C, col_stride, row_bound, col_bound):
    """Offsets rows[:, None] + cols[None, :] * col_stride of an [R, C] tile (a transposed view: element (r, c) is
    memory row c, column r), and the mask rows < row_bound and cols < col_bound."""
    re_ = ir.expand(rows, R, 1)
    reb = ir.bcast(re_, (R, 1), (R, C), "i32")
    ce = ir.expand(cols, C, 0)
    st = ir.cst(col_stride, (1, C), "i32")
    cs = ir.op("muli", ce, st, (1, C), "i32")
    csb = ir.bcast(cs, (1, C), (R, C), "i32")
    offs = ir.op("addi", reb, csb, (R, C), "i32")
    rb = ir.cst(row_bound, (R, 1), "i32")
    rm = ir.cmpi("slt", re_, rb, (R, 1))
    rmb = ir.bcast(rm, (R, 1), (R, C), "i1")
    cb = ir.cst(col_bound, (1, C), "i32")
    cm = ir.cmpi("slt", ce, cb, (1, C))
    cmb = ir.bcast(cm, (1, C), (R, C), "i1")
    return offs, ir.andi(rmb, cmb, (R, C))


def offset_range(ir, start_scalar, n):
    """start + range(n) as tensor<n x i32>."""
    r = ir.rng(n)
    s = ir.splat(start_scalar, (n,), "i32")
    return ir.op("addi", s, r, (n,), "i32")


def score_chain(ir, sh, s32, shape):
    """The program's chain after the first dot: round to T, softcap (/ cap, tanh, * cap, each rounded to T), to f32.
    Returns (sf f32 tile, t16 tanh output in T or None)."""
    T = sh.T
    s16 = ir.truncf(s32, shape, T)
    if not sh.softcap:
        return ir.extf(s16, shape, T), None
    # s / cap in T: computed in f32 and rounded (the quotient of two T values, correctly rounded in f32, then to T)
    a = ir.extf(s16, shape, T)
    capf = ir.cst(thex(float(np.array(sh.softcap, {"f16": np.float16, "bf16": np.float32}[T])), "f32"), shape, "f32")
    q = ir.op("divf", a, capf, shape, "f32")
    q16 = ir.truncf(q, shape, T)
    th = ir.tanh_approx(ir.extf(q16, shape, T), shape)
    t16 = ir.truncf(th, shape, T)
    capT = ir.cst(thex(sh.softcap, T), shape, T)
    s3 = ir.op("mulf", t16, capT, shape, T)
    return ir.extf(s3, shape, T), t16


def scale_tile(ir, sh, x, shape):
    """x * c in T (the program's multiply by its constant 1/sqrt(D), rounded to T)."""
    c = ir.cst(thex(sh.scale, sh.T), shape, sh.T)
    return ir.op("mulf", x, c, shape, sh.T)


def kernel_stats(name, sh, cfg):
    BM, BN, warps, stages = cfg
    T, S, D, Dp, Hq, Hkv, G = sh.T, sh.S, sh.D, sh.Dp, sh.Hq, sh.Hkv, sh.G
    NM, NK = -(-S // BM), -(-S // BN)
    N = sh.B * Hq * S
    ir = IR(T)
    ir.L.append("module {")
    ir.L.append(f"  tt.func public @{name}(%q: !tt.ptr<{T}> {{tt.divisibility = 16 : i32}}, %k: !tt.ptr<{T}> {{tt.divisibility = 16 : i32}}, "
                f"%v: !tt.ptr<{T}> {{tt.divisibility = 16 : i32}}, %do: !tt.ptr<{T}> {{tt.divisibility = 16 : i32}}, "
                f"%st: !tt.ptr<f32> {{tt.divisibility = 16 : i32}}, %dqa: !tt.ptr<f32> {{tt.divisibility = 16 : i32}}) attributes {{noinline = false}} {{")
    for p, t in (("%q", T), ("%k", T), ("%v", T), ("%do", T), ("%st", "f32"), ("%dqa", "f32")):
        ir.set_ptype(p, t)
    pid = ir.fresh("pid")
    ir.emit(f"{pid} = tt.get_program_id x : i32")
    i = ir.sop("remsi", pid, ir.ci32(NM))
    bh = ir.sop("divsi", pid, ir.ci32(NM))
    b = ir.sop("divsi", bh, ir.ci32(Hq))
    h = ir.sop("remsi", bh, ir.ci32(Hq))
    hk = ir.sop("divsi", h, ir.ci32(G))
    bk = ir.sop("addi", ir.sop("muli", b, ir.ci32(Hkv)), hk)
    qoff = ir.sop("muli", ir.ext64(bh), ir.ci64(S * D), "i64")
    koff = ir.sop("muli", ir.ext64(bk), ir.ci64(S * D), "i64")
    qb, dob = ir.addptr_s("%q", qoff), ir.addptr_s("%do", qoff)
    kb, vb = ir.addptr_s("%k", koff), ir.addptr_s("%v", koff)
    for p, t in ((qb, T), (dob, T), (kb, T), (vb, T)):
        ir.set_ptype(p, t)
    m0 = ir.sop("muli", i, ir.ci32(BM))
    rows = offset_range(ir, m0, BM)
    dcol = ir.rng(Dp)
    qo, qmask = tile_2d(ir, rows, BM, dcol, Dp, D, S, D)
    zq = ir.cst("0.000000e+00", (BM, Dp), T)
    q0 = ir.load(ir.ptrs(qb, qo, (BM, Dp), T), qmask, zq, (BM, Dp), T)
    qs = scale_tile(ir, sh, q0, (BM, Dp))
    do0 = ir.load(ir.ptrs(dob, qo, (BM, Dp), T), qmask, zq, (BM, Dp), T)
    ninf_m = ir.cst("0xFF800000", (BM,), "f32")
    zero_m = ir.cst("0.000000e+00", (BM,), "f32")
    zs = ir.cst("0.000000e+00", (BM, BN), "f32")
    ninf = ir.cst("0xFF800000", (BM, BN), "f32")
    rowe = ir.expand(rows, BM, 1)
    rlim = ir.op("addi", rowe, ir.cst(0, (BM, 1), "i32"), (BM, 1), "i32")  # Sq == Sk: shift 0
    rlimb = ir.bcast(rlim, (BM, 1), (BM, BN), "i32")
    if sh.causal:
        last = ir.sop("addi", ir.sop("muli", ir.sop("addi", i, ir.ci32(1)), ir.ci32(BM)), ir.ci32(-1))
        nend = ir.sop("minsi", ir.sop("addi", ir.sop("divsi", last, ir.ci32(BN)), ir.ci32(1)), ir.ci32(NK))
    else:
        nend = ir.ci32(NK)
    c0, c1 = ir.ci32(0), ir.ci32(1)
    res = ir.fresh("res")
    j, m, l, dacc = ir.fresh("j"), ir.fresh("m"), ir.fresh("l"), ir.fresh("da")
    ir.emit(f"{res}:3 = scf.for {j} = {c0} to {nend} step {c1} iter_args({m} = {ninf_m}, {l} = {zero_m}, {dacc} = {zero_m}) "
            f"-> (tensor<{BM}xf32>, tensor<{BM}xf32>, tensor<{BM}xf32>)  : i32 {{")
    ir.depth += 1
    n0 = ir.sop("muli", j, ir.ci32(BN))
    cols = offset_range(ir, n0, BN)
    kto, ktmask = tile_2d_t(ir, dcol, Dp, cols, BN, D, D, S)
    zkt = ir.cst("0.000000e+00", (Dp, BN), T)
    kt = ir.load(ir.ptrs(kb, kto, (Dp, BN), T), ktmask, zkt, (Dp, BN), T)
    s32 = ir.dot(qs, kt, zs, BM, BN, Dp, T)
    sf, _ = score_chain(ir, sh, s32, (BM, BN))
    cole = ir.expand(cols, BN, 0)
    coleb = ir.bcast(cole, (1, BN), (BM, BN), "i32")
    valid = ir.cmpi("slt", coleb, ir.cst(S, (BM, BN), "i32"), (BM, BN))
    if sh.causal:
        valid = ir.andi(valid, ir.cmpi("sle", coleb, rlimb, (BM, BN)), (BM, BN))
    sm = ir.select(valid, sf, ninf, (BM, BN), "f32")
    rmax = ir.reduce(sm, (BM, BN), "max")
    mnew = ir.op("maximumf", m, rmax, (BM,), "f32")
    isninf = ir.cmpf("oeq", mnew, ninf_m, (BM,))
    msafe = ir.select(isninf, zero_m, mnew, (BM,), "f32")
    alpha = ir.exp(ir.op("subf", m, msafe, (BM,), "f32"), (BM,))
    msb = ir.bcast(ir.expand(msafe, BM, 1, "f32"), (BM, 1), (BM, BN), "f32")
    e = ir.exp(ir.op("subf", sm, msb, (BM, BN), "f32"), (BM, BN))
    lnew = ir.op("addf", ir.op("mulf", l, alpha, (BM,), "f32"), ir.reduce(e, (BM, BN), "sum"), (BM,), "f32")
    vt = ir.load(ir.ptrs(vb, kto, (Dp, BN), T), ktmask, zkt, (Dp, BN), T)
    dp32 = ir.dot(do0, vt, zs, BM, BN, Dp, T)
    dpf = ir.extf(ir.truncf(dp32, (BM, BN), T), (BM, BN), T)
    edp = ir.op("mulf", e, dpf, (BM, BN), "f32")
    dnew = ir.op("addf", ir.op("mulf", dacc, alpha, (BM,), "f32"), ir.reduce(edp, (BM, BN), "sum"), (BM,), "f32")
    ir.emit(f"scf.yield {mnew}, {lnew}, {dnew} : tensor<{BM}xf32>, tensor<{BM}xf32>, tensor<{BM}xf32>")
    ir.depth -= 1
    ir.emit("}")
    dfin = ir.op("divf", f"{res}#2", f"{res}#1", (BM,), "f32")
    lse = ir.op("addf", f"{res}#0", ir.log(f"{res}#1", (BM,)), (BM,), "f32")
    rowm = ir.cmpi("slt", rows, ir.cst(S, (BM,), "i32"), (BM,))
    base_row = ir.sop("muli", bh, ir.ci32(S))
    for idx, val in ((0, lse), (1, dfin)):
        o = ir.op("addi", ir.splat(ir.sop("addi", base_row, ir.ci32(idx * N)), (BM,), "i32"), rows, (BM,), "i32")
        ir.store(ir.ptrs("%st", o, (BM,), "f32"), val, rowm, (BM,), "f32")
    dqab = ir.addptr_s("%dqa", qoff)
    ir.set_ptype(dqab, "f32")
    ir.store(ir.ptrs(dqab, qo, (BM, Dp), "f32"), ir.cst("0.000000e+00", (BM, Dp), "f32"), qmask, (BM, Dp), "f32")
    ir.emit("tt.return")
    ir.L.append("  }")
    ir.L.append("}")
    return "\n".join(ir.L), dict(grid=sh.B * Hq * NM, num_warps=warps, num_stages=stages, BM=BM, BN=BN)


def load_rowstats(ir, sh, bh, rows, R):
    """lse, D of query rows `rows` (tensor<R>) of (batch, head) bh from the stats tensor."""
    N = sh.B * sh.Hq * sh.S
    base_row = ir.sop("muli", bh, ir.ci32(sh.S))
    rowm = ir.cmpi("slt", rows, ir.cst(sh.S, (R,), "i32"), (R,))
    out = []
    for idx, other in ((0, "0.000000e+00"), (1, "0.000000e+00")):
        o = ir.op("addi", ir.splat(ir.sop("addi", base_row, ir.ci32(idx * N)), (R,), "i32"), rows, (R,), "i32")
        out.append(ir.load(ir.ptrs("%st", o, (R,), "f32"), rowm, ir.cst(other, (R,), "f32"), (R,), "f32"))
    return out


def kernel_dq(name, sh, cfg):
    BM, BN, warps, stages = cfg
    T, S, D, Dp, Hq, Hkv, G = sh.T, sh.S, sh.D, sh.Dp, sh.Hq, sh.Hkv, sh.G
    NM, NK = -(-S // BM), -(-S // BN)
    ir = IR(T)
    ir.L.append("module {")
    ir.L.append(f"  tt.func public @{name}(%q: !tt.ptr<{T}> {{tt.divisibility = 16 : i32}}, %k: !tt.ptr<{T}> {{tt.divisibility = 16 : i32}}, "
                f"%v: !tt.ptr<{T}> {{tt.divisibility = 16 : i32}}, %do: !tt.ptr<{T}> {{tt.divisibility = 16 : i32}}, "
                f"%st: !tt.ptr<f32> {{tt.divisibility = 16 : i32}}, %dq: !tt.ptr<{T}> {{tt.divisibility = 16 : i32}}) attributes {{noinline = false}} {{")
    for p, t in (("%q", T), ("%k", T), ("%v", T), ("%do", T), ("%st", "f32"), ("%dq", T)):
        ir.set_ptype(p, t)
    pid = ir.fresh("pid")
    ir.emit(f"{pid} = tt.get_program_id x : i32")
    i = ir.sop("remsi", pid, ir.ci32(NM))
    bh = ir.sop("divsi", pid, ir.ci32(NM))
    b = ir.sop("divsi", bh, ir.ci32(Hq))
    h = ir.sop("remsi", bh, ir.ci32(Hq))
    hk = ir.sop("divsi", h, ir.ci32(G))
    bk = ir.sop("addi", ir.sop("muli", b, ir.ci32(Hkv)), hk)
    qoff = ir.sop("muli", ir.ext64(bh), ir.ci64(S * D), "i64")
    koff = ir.sop("muli", ir.ext64(bk), ir.ci64(S * D), "i64")
    qb, dob, dqb = ir.addptr_s("%q", qoff), ir.addptr_s("%do", qoff), ir.addptr_s("%dq", qoff)
    kb, vb = ir.addptr_s("%k", koff), ir.addptr_s("%v", koff)
    for p in (qb, dob, dqb, kb, vb):
        ir.set_ptype(p, T)
    m0 = ir.sop("muli", i, ir.ci32(BM))
    rows = offset_range(ir, m0, BM)
    dcol = ir.rng(Dp)
    qo, qmask = tile_2d(ir, rows, BM, dcol, Dp, D, S, D)
    zq = ir.cst("0.000000e+00", (BM, Dp), T)
    q0 = ir.load(ir.ptrs(qb, qo, (BM, Dp), T), qmask, zq, (BM, Dp), T)
    qs = scale_tile(ir, sh, q0, (BM, Dp))
    do0 = ir.load(ir.ptrs(dob, qo, (BM, Dp), T), qmask, zq, (BM, Dp), T)
    lr, dr = load_rowstats(ir, sh, bh, rows, BM)
    lb = ir.bcast(ir.expand(lr, BM, 1, "f32"), (BM, 1), (BM, BN), "f32")
    db = ir.bcast(ir.expand(dr, BM, 1, "f32"), (BM, 1), (BM, BN), "f32")
    zs = ir.cst("0.000000e+00", (BM, BN), "f32")
    ninf = ir.cst("0xFF800000", (BM, BN), "f32")
    acc0 = ir.cst("0.000000e+00", (BM, Dp), "f32")
    rowe = ir.expand(rows, BM, 1)
    rlimb = ir.bcast(rowe, (BM, 1), (BM, BN), "i32")
    if sh.causal:
        last = ir.sop("addi", ir.sop("muli", ir.sop("addi", i, ir.ci32(1)), ir.ci32(BM)), ir.ci32(-1))
        nend = ir.sop("minsi", ir.sop("addi", ir.sop("divsi", last, ir.ci32(BN)), ir.ci32(1)), ir.ci32(NK))
    else:
        nend = ir.ci32(NK)
    c0, c1 = ir.ci32(0), ir.ci32(1)
    res, j, acc = ir.fresh("res"), ir.fresh("j"), ir.fresh("acc")
    ir.emit(f"{res} = scf.for {j} = {c0} to {nend} step {c1} iter_args({acc} = {acc0}) -> ({ir.tt((BM, Dp), 'f32')})  : i32 {{")
    ir.depth += 1
    n0 = ir.sop("muli", j, ir.ci32(BN))
    cols = offset_range(ir, n0, BN)
    ko, kmask = tile_2d(ir, cols, BN, dcol, Dp, D, S, D)
    zk = ir.cst("0.000000e+00", (BN, Dp), T)
    kk = ir.load(ir.ptrs(kb, ko, (BN, Dp), T), kmask, zk, (BN, Dp), T)
    kt = ir.trans(kk, (BN, Dp), T)
    s32 = ir.dot(qs, kt, zs, BM, BN, Dp, T)
    sf, t16 = score_chain(ir, sh, s32, (BM, BN))
    cole = ir.expand(cols, BN, 0)
    coleb = ir.bcast(cole, (1, BN), (BM, BN), "i32")
    valid = ir.cmpi("slt", coleb, ir.cst(S, (BM, BN), "i32"), (BM, BN))
    if sh.causal:
        valid = ir.andi(valid, ir.cmpi("sle", coleb, rlimb, (BM, BN)), (BM, BN))
    sm = ir.select(valid, sf, ninf, (BM, BN), "f32")
    p = ir.exp(ir.op("subf", sm, lb, (BM, BN), "f32"), (BM, BN))
    vt = ir.trans(ir.load(ir.ptrs(vb, ko, (BN, Dp), T), kmask, zk, (BN, Dp), T), (BN, Dp), T)
    dpf = ir.extf(ir.truncf(ir.dot(do0, vt, zs, BM, BN, Dp, T), (BM, BN), T), (BM, BN), T)
    ds = ir.op("mulf", p, ir.op("subf", dpf, db, (BM, BN), "f32"), (BM, BN), "f32")
    if sh.softcap:
        tf = ir.extf(t16, (BM, BN), T)
        one = ir.cst("1.000000e+00", (BM, BN), "f32")
        ds = ir.op("mulf", ds, ir.op("subf", one, ir.op("mulf", tf, tf, (BM, BN), "f32"), (BM, BN), "f32"), (BM, BN), "f32")
    ds16 = ir.truncf(ds, (BM, BN), T)
    accn = ir.dot(ds16, kk, acc, BM, Dp, BN, T)
    ir.emit(f"scf.yield {accn} : {ir.tt((BM, Dp), 'f32')}")
    ir.depth -= 1
    ir.emit("}")
    dq16 = ir.truncf(res, (BM, Dp), T)
    dq = scale_tile(ir, sh, dq16, (BM, Dp))
    ir.store(ir.ptrs(dqb, qo, (BM, Dp), T), dq, qmask, (BM, Dp), T)
    ir.emit("tt.return")
    ir.L.append("  }")
    ir.L.append("}")
    return "\n".join(ir.L), dict(grid=sh.B * Hq * NM, num_warps=warps, num_stages=stages, BM=BM, BN=BN)


def kernel_dkdv(name, sh, cfg):
    BN, BM, warps, stages = cfg
    T, S, D, Dp, Hq, Hkv, G = sh.T, sh.S, sh.D, sh.Dp, sh.Hq, sh.Hkv, sh.G
    NM, NN = -(-S // BM), -(-S // BN)
    ir = IR(T)
    ir.L.append("module {")
    ir.L.append(f"  tt.func public @{name}(%q: !tt.ptr<{T}> {{tt.divisibility = 16 : i32}}, %k: !tt.ptr<{T}> {{tt.divisibility = 16 : i32}}, "
                f"%v: !tt.ptr<{T}> {{tt.divisibility = 16 : i32}}, %do: !tt.ptr<{T}> {{tt.divisibility = 16 : i32}}, "
                f"%st: !tt.ptr<f32> {{tt.divisibility = 16 : i32}}, %dqai: !tt.ptr<f32> {{tt.divisibility = 16 : i32}}, %dk: !tt.ptr<{T}> {{tt.divisibility = 16 : i32}}, "
                f"%dv: !tt.ptr<{T}> {{tt.divisibility = 16 : i32}}, %dqa: !tt.ptr<f32> {{tt.divisibility = 16 : i32}}) attributes {{noinline = false}} {{")
    for p, t in (("%q", T), ("%k", T), ("%v", T), ("%do", T), ("%st", "f32"), ("%dqai", "f32"), ("%dk", T), ("%dv", T), ("%dqa", "f32")):
        ir.set_ptype(p, t)
    pid = ir.fresh("pid")
    ir.emit(f"{pid} = tt.get_program_id x : i32")
    jt = ir.sop("remsi", pid, ir.ci32(NN))
    bk = ir.sop("divsi", pid, ir.ci32(NN))
    b = ir.sop("divsi", bk, ir.ci32(Hkv))
    hk = ir.sop("remsi", bk, ir.ci32(Hkv))
    koff = ir.sop("muli", ir.ext64(bk), ir.ci64(S * D), "i64")
    kb, vb = ir.addptr_s("%k", koff), ir.addptr_s("%v", koff)
    dkb, dvb = ir.addptr_s("%dk", koff), ir.addptr_s("%dv", koff)
    for p in (kb, vb, dkb, dvb):
        ir.set_ptype(p, T)
    n0 = ir.sop("muli", jt, ir.ci32(BN))
    cols = offset_range(ir, n0, BN)  # key rows of this program
    dcol = ir.rng(Dp)
    ko, kmask = tile_2d(ir, cols, BN, dcol, Dp, D, S, D)
    zk = ir.cst("0.000000e+00", (BN, Dp), T)
    kk = ir.load(ir.ptrs(kb, ko, (BN, Dp), T), kmask, zk, (BN, Dp), T)
    vv = ir.load(ir.ptrs(vb, ko, (BN, Dp), T), kmask, zk, (BN, Dp), T)
    acc0 = ir.cst("0.000000e+00", (BN, Dp), "f32")
    zs = ir.cst("0.000000e+00", (BN, BM), "f32")
    ninf = ir.cst("0xFF800000", (BN, BM), "f32")
    keyb = ir.bcast(ir.expand(cols, BN, 1), (BN, 1), (BN, BM), "i32")
    keyok = ir.cmpi("slt", keyb, ir.cst(S, (BN, BM), "i32"), (BN, BM))
    if sh.causal:
        istart = ir.sop("divsi", n0, ir.ci32(BM))  # first query tile with a row >= the first key of this tile
    else:
        istart = ir.ci32(0)
    c0, c1 = ir.ci32(0), ir.ci32(1)
    resg, g, adv, adk = ir.fresh("resg"), ir.fresh("g"), ir.fresh("adv"), ir.fresh("adk")
    ir.emit(f"{resg}:2 = scf.for {g} = {c0} to {ir.ci32(G)} step {c1} iter_args({adv} = {acc0}, {adk} = {acc0}) "
            f"-> ({ir.tt((BN, Dp), 'f32')}, {ir.tt((BN, Dp), 'f32')})  : i32 {{")
    ir.depth += 1
    h = ir.sop("addi", ir.sop("muli", hk, ir.ci32(G)), g)
    bh = ir.sop("addi", ir.sop("muli", b, ir.ci32(Hq)), h)
    qoff = ir.sop("muli", ir.ext64(bh), ir.ci64(S * D), "i64")
    qb, dob = ir.addptr_s("%q", qoff), ir.addptr_s("%do", qoff)
    for p in (qb, dob):
        ir.set_ptype(p, T)
    resi, it, adv2, adk2 = ir.fresh("resi"), ir.fresh("i"), ir.fresh("adv"), ir.fresh("adk")
    ir.emit(f"{resi}:2 = scf.for {it} = {istart} to {ir.ci32(NM)} step {c1} iter_args({adv2} = {adv}, {adk2} = {adk}) "
            f"-> ({ir.tt((BN, Dp), 'f32')}, {ir.tt((BN, Dp), 'f32')})  : i32 {{")
    ir.depth += 1
    m0 = ir.sop("muli", it, ir.ci32(BM))
    rows = offset_range(ir, m0, BM)  # query rows
    # q^T and do^T as [Dp, BM] (for s^T = k . qs^T and dp^T = v . do^T), q and do as [BM, Dp] (for dk and dv)
    qo, qmask = tile_2d(ir, rows, BM, dcol, Dp, D, S, D)
    zq = ir.cst("0.000000e+00", (BM, Dp), T)
    q0 = ir.load(ir.ptrs(qb, qo, (BM, Dp), T), qmask, zq, (BM, Dp), T)
    do0 = ir.load(ir.ptrs(dob, qo, (BM, Dp), T), qmask, zq, (BM, Dp), T)
    qst = ir.trans(scale_tile(ir, sh, q0, (BM, Dp)), (BM, Dp), T)
    dot_ = ir.trans(do0, (BM, Dp), T)
    lr, dr = load_rowstats(ir, sh, bh, rows, BM)
    lb = ir.bcast(ir.expand(lr, BM, 0, "f32"), (1, BM), (BN, BM), "f32")
    db = ir.bcast(ir.expand(dr, BM, 0, "f32"), (1, BM), (BN, BM), "f32")
    st32 = ir.dot(kk, qst, zs, BN, BM, Dp, T)
    sf, t16 = score_chain(ir, sh, st32, (BN, BM))
    qrb = ir.bcast(ir.expand(rows, BM, 0), (1, BM), (BN, BM), "i32")
    valid = ir.andi(keyok, ir.cmpi("slt", qrb, ir.cst(S, (BN, BM), "i32"), (BN, BM)), (BN, BM))
    if sh.causal:
        valid = ir.andi(valid, ir.cmpi("sle", keyb, qrb, (BN, BM)), (BN, BM))
    sm = ir.select(valid, sf, ninf, (BN, BM), "f32")
    p = ir.exp(ir.op("subf", sm, lb, (BN, BM), "f32"), (BN, BM))
    dpf = ir.extf(ir.truncf(ir.dot(vv, dot_, zs, BN, BM, Dp, T), (BN, BM), T), (BN, BM), T)
    ds = ir.op("mulf", p, ir.op("subf", dpf, db, (BN, BM), "f32"), (BN, BM), "f32")
    if sh.softcap:
        tf = ir.extf(t16, (BN, BM), T)
        one = ir.cst("1.000000e+00", (BN, BM), "f32")
        ds = ir.op("mulf", ds, ir.op("subf", one, ir.op("mulf", tf, tf, (BN, BM), "f32"), (BN, BM), "f32"), (BN, BM), "f32")
    p16 = ir.truncf(p, (BN, BM), T)
    ds16 = ir.truncf(ds, (BN, BM), T)
    advn = ir.dot(p16, do0, adv2, BN, Dp, BM, T)
    dsq = ir.trans(ds16, (BN, BM), T)  # [BM, BN]
    dqp = ir.dot(dsq, kk, ir.cst("0.000000e+00", (BM, Dp), "f32"), BM, Dp, BN, T)
    dqab = ir.addptr_s("%dqa", qoff)
    ir.set_ptype(dqab, "f32")
    dqpt = ir.ptrs(dqab, qo, (BM, Dp), "f32")
    at = ir.fresh("at")
    ir.emit(f"{at} = tt.atomic_rmw fadd, relaxed, gpu, {dqpt}, {dqp}, {qmask} : ({ir.tt((BM, Dp), '!tt.ptr<f32>')}, "
            f"{ir.tt((BM, Dp), 'f32')}, {ir.tt((BM, Dp), 'i1')}) -> {ir.tt((BM, Dp), 'f32')}")
    adkn = ir.dot(ds16, q0, adk2, BN, Dp, BM, T)
    ir.emit(f"scf.yield {advn}, {adkn} : {ir.tt((BN, Dp), 'f32')}, {ir.tt((BN, Dp), 'f32')}")
    ir.depth -= 1
    ir.emit("}")
    ir.emit(f"scf.yield {resi}#0, {resi}#1 : {ir.tt((BN, Dp), 'f32')}, {ir.tt((BN, Dp), 'f32')}")
    ir.depth -= 1
    ir.emit("}")
    dv = ir.truncf(f"{resg}#0", (BN, Dp), T)
    dk = scale_tile(ir, sh, ir.truncf(f"{resg}#1", (BN, Dp), T), (BN, Dp))
    ir.store(ir.ptrs(dvb, ko, (BN, Dp), T), dv, kmask, (BN, Dp), T)
    ir.store(ir.ptrs(dkb, ko, (BN, Dp), T), dk, kmask, (BN, Dp), T)
    ir.emit("tt.return")
    ir.L.append("  }")
    ir.L.append("}")
    return "\n".join(ir.L), dict(grid=sh.B * Hkv * NN, num_warps=warps, num_stages=stages, BM=BM, BN=BN)


def mlir_str(s):
    out = []
    for ch in s:
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ch == "\n":
            out.append("\\0A")
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


def module(wid, cfg=None):
    sh = Shape(wid)
    if sh.Dp > 128:
        raise SystemExit(f"{wid}: head size above 128 is out of this experiment's scope")
    c1, c2, c3 = cfg or default_cfg(sh.Dp)
    tag = f"d{sh.Dp}" + ("_causal" if sh.causal else "") + ("_softcap" if sh.softcap else "") + (f"_g{sh.G}" if sh.G > 1 else "")
    names = [f"x3c_stats_{tag}", f"x3c_dkdvq_{tag}"]
    t1, m1 = kernel_stats(names[0], sh, c1)
    t3, m3 = kernel_dkdv(names[1], sh, c3)
    T = sh.T
    tq = f"tensor<{sh.B}x{sh.Hq}x{sh.S}x{sh.D}x{T}>"
    tk = f"tensor<{sh.B}x{sh.Hkv}x{sh.S}x{sh.D}x{T}>"
    tst = f"tensor<2x{sh.B * sh.Hq * sh.S}xf32>"

    def bc(text, meta, name):
        return (f"{{debug = false, grid_x = {meta['grid']} : i32, grid_y = 1 : i32, grid_z = 1 : i32, ir = {mlir_str(text)}, "
                f"name = \"{name}\", num_stages = {meta['num_stages']} : i32, num_warps = {meta['num_warps']} : i32}}")
    tdqa = f"tensor<{sh.B}x{sh.Hq}x{sh.S}x{sh.D}xf32>"
    mod = (f"module @jit_x3c attributes {{mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32}} {{\n"
           f"  func.func public @main(%arg0: {tq}, %arg1: {tk}, %arg2: {tk}, %arg3: {tq}) -> ({tq} {{jax.result_info = \"result[0]\"}}, "
           f"{tk} {{jax.result_info = \"result[1]\"}}, {tk} {{jax.result_info = \"result[2]\"}}) {{\n"
           f"    %0:2 = stablehlo.custom_call @\"__gpu$xla.gpu.triton\"(%arg0, %arg1, %arg2, %arg3) {{api_version = 4 : i32, backend_config = {bc(t1, m1, names[0])}}} : ({tq}, {tk}, {tk}, {tq}) -> ({tst}, {tdqa})\n"
           f"    %1:3 = stablehlo.custom_call @\"__gpu$xla.gpu.triton\"(%arg0, %arg1, %arg2, %arg3, %0#0, %0#1) {{api_version = 4 : i32, backend_config = {bc(t3, m3, names[1])}, "
           f"output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [2], operand_index = 5, operand_tuple_indices = []>]}} : ({tq}, {tk}, {tk}, {tq}, {tst}, {tdqa}) -> ({tk}, {tk}, {tdqa})\n"
           f"    %2 = stablehlo.convert %1#2 : ({tdqa}) -> {tq}\n"
           f"    %3 = stablehlo.constant dense<{thex(sh.scale, T)}> : tensor<{T}>\n"
           f"    %4 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<{T}>) -> {tq}\n"
           f"    %5 = stablehlo.multiply %2, %4 : {tq}\n"
           f"    return %5, %1#0, %1#1 : {tq}, {tk}, {tk}\n  }}\n}}\n")
    return mod, (t1, t3), dict(stats=m1, dkdvq=m3, names=names)


def main(outdir, wids, cfg=None, suffix="x3"):
    os.makedirs(outdir, exist_ok=True)
    meta = {}
    for wid in wids:
        mod, texts, m = module(wid, cfg)
        base = wid.replace("/", "__") + ("" if suffix == "x3" else "." + suffix)
        with open(os.path.join(outdir, base + ".x3.mlir"), "w") as fh:
            fh.write(mod)
        for nm, tx in zip(("stats", "dkdvq"), texts):
            with open(os.path.join(outdir, base + f".x3.{nm}.ttir"), "w") as fh:
                fh.write(tx)
        meta[wid] = m
        print(wid, json.dumps({k: v for k, v in m.items() if k != "names"}), flush=True)
    with open(os.path.join(outdir, f"{suffix}_modules.json"), "w") as fh:
        json.dump(meta, fh, indent=1)


if __name__ == "__main__":
    args = sys.argv[2:]
    cfg, suffix = None, "x3"
    while args and args[0].startswith("--"):
        flag, val = args[0], args[1]
        args = args[2:]
        if flag == "--cfg":
            cfg = tuple(tuple(int(x) for x in part.split(",")) for part in val.split("/"))
        elif flag == "--suffix":
            suffix = val
    main(sys.argv[1], args, cfg, suffix)
