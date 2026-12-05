"""Discriminating experiment X1b of round r01 (v2 run): the fused form of X1, but with a hand-written Triton IR
template instead of Pallas, instantiated by plain string substitution, exactly as a compiler emitter would do it.

It validates, before any XLA source change, the kernel text a candidate emitter would generate: that XLA v1's Triton
parses and compiles it, that it passes the float64 oracle (normal and scaled kinds), and how fast it is next to v1's
program and next to X1 (Pallas). The module has the workload's exact signature and holds one __gpu$xla.gpu.triton
custom call whose "ir" is the template's text.

Semantics follow the unfused program of the frontend (rounds/r01/inspect/xla_passes/dump_pf_*): q is scaled in the
input dtype (q * scale rounded, as the program's multiply), the score tile q k^T is accumulated in f32 and rounded to
the input dtype (the program's dot result type), the elementwise chain between the dots (softcap: * (1/c), tanh, * c)
is applied with the program's input-dtype rounding after each op, then converted to f32; the causal mask
(col <= row + Sk - Sq) and the key bound (col < Sk) set -inf; the softmax is online (running max m, NaN-propagating
like HLO maximum; running sum l; rescaled accumulator), the unnormalized probabilities are rounded to the input
dtype before the second dot (f32 accumulate), and the output is acc / l rounded to the input dtype. The order of
the softmax normalization is the one difference from the unfused program (as FlashAttention and cuDNN): checked by
the oracle.

Grid: one program per (query tile i, batch b, query head h), pid = (b * Hq + h) * NM + i (a 1-D grid: the launch
XLA's GetLaunchConfig gives a fusion with output tile [1, BM, Dp] of a [B*Hq, Sq, D] result). The program of query
head h reads KV head h // (Hq / Hkv) (grouped-query attention without a copy).

Usage on a GPU node (lowering of the wrapper only): python gen_x1b.py OUTDIR WID [WID ...]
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


def config(D, causal):
    """(Dp, BM, BN, num_warps, num_stages): the same table as X1 (gen_x1.config)."""
    Dp = pow2_at_least(max(D, 16))
    if Dp <= 64:
        return Dp, 128, 64, 4, 3
    if Dp <= 128:
        return (Dp, 128, 64, 4, 2) if causal else (Dp, 128, 64, 8, 2)
    return Dp, 64, 64, 4, 2


def f16_hex(x, dt):
    """MLIR hex literal of a scalar in the element type (exact bits of the program's constant)."""
    if dt == "f16":
        return "0x%04X" % np.array(x, np.float16).view(np.uint16)
    if dt == "bf16":
        b = np.array(x, np.float32).view(np.uint32)
        # round to nearest even, as XLA's constant folding of f32 -> bf16
        r = ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) & 0xFFFF
        return "0x%04X" % r
    raise ValueError(dt)


def ttir(name, dt, B, Hq, Hkv, Sq, Sk, D, causal, softcap, scale_in_dtype, cfg, tanh="libdevice"):
    Dp, BM, BN, warps, stages = cfg
    NM = -(-Sq // BM)
    G = Hq // Hkv
    T = dt
    sh = Sk - Sq
    L = []
    a = L.append
    a("module {")
    a(f"  tt.func public @{name}(%q: !tt.ptr<{T}> {{tt.divisibility = 16 : i32}}, %k: !tt.ptr<{T}> {{tt.divisibility = 16 : i32}}, "
      f"%v: !tt.ptr<{T}> {{tt.divisibility = 16 : i32}}, %o: !tt.ptr<{T}> {{tt.divisibility = 16 : i32}}) attributes {{noinline = false}} {{")
    # scalar ids
    a("    %pid = tt.get_program_id x : i32")
    a(f"    %cNM = arith.constant {NM} : i32")
    a("    %i = arith.remsi %pid, %cNM : i32")
    a("    %bh = arith.divsi %pid, %cNM : i32")
    a(f"    %cHq = arith.constant {Hq} : i32")
    a("    %b = arith.divsi %bh, %cHq : i32")
    a("    %h = arith.remsi %bh, %cHq : i32")
    a(f"    %cG = arith.constant {G} : i32")
    a("    %hk = arith.divsi %h, %cG : i32")
    a(f"    %cHkv = arith.constant {Hkv} : i32")
    a("    %bk0 = arith.muli %b, %cHkv : i32")
    a("    %bk = arith.addi %bk0, %hk : i32")
    # base offsets in elements (i64): q/o: bh*Sq*D ; k/v: (b*Hkv+hk)*Sk*D
    a("    %bh64 = arith.extsi %bh : i32 to i64")
    a("    %bk64 = arith.extsi %bk : i32 to i64")
    a(f"    %cSqD = arith.constant {Sq * D} : i64")
    a(f"    %cSkD = arith.constant {Sk * D} : i64")
    a("    %qoff = arith.muli %bh64, %cSqD : i64")
    a("    %koff = arith.muli %bk64, %cSkD : i64")
    a(f"    %qb = tt.addptr %q, %qoff : !tt.ptr<{T}>, i64")
    a(f"    %ob = tt.addptr %o, %qoff : !tt.ptr<{T}>, i64")
    a(f"    %kb = tt.addptr %k, %koff : !tt.ptr<{T}>, i64")
    a(f"    %vb = tt.addptr %v, %koff : !tt.ptr<{T}>, i64")
    # ranges
    a(f"    %rm = tt.make_range {{end = {BM} : i32, start = 0 : i32}} : tensor<{BM}xi32>")
    a(f"    %rn = tt.make_range {{end = {BN} : i32, start = 0 : i32}} : tensor<{BN}xi32>")
    a(f"    %rd = tt.make_range {{end = {Dp} : i32, start = 0 : i32}} : tensor<{Dp}xi32>")
    a(f"    %cBM = arith.constant {BM} : i32")
    a("    %m0 = arith.muli %i, %cBM : i32")
    a(f"    %m0s = tt.splat %m0 : i32 -> tensor<{BM}xi32>")
    a(f"    %om = arith.addi %m0s, %rm : tensor<{BM}xi32>")
    # [BM, Dp] offsets and mask (q, o)
    a(f"    %cD_m = arith.constant dense<{D}> : tensor<{BM}x1xi32>")
    a(f"    %ome = tt.expand_dims %om {{axis = 1 : i32}} : tensor<{BM}xi32> -> tensor<{BM}x1xi32>")
    a(f"    %omD = arith.muli %ome, %cD_m : tensor<{BM}x1xi32>")
    a(f"    %omDb = tt.broadcast %omD : tensor<{BM}x1xi32> -> tensor<{BM}x{Dp}xi32>")
    a(f"    %rde0 = tt.expand_dims %rd {{axis = 0 : i32}} : tensor<{Dp}xi32> -> tensor<1x{Dp}xi32>")
    a(f"    %rdb_m = tt.broadcast %rde0 : tensor<1x{Dp}xi32> -> tensor<{BM}x{Dp}xi32>")
    a(f"    %qo_off = arith.addi %omDb, %rdb_m : tensor<{BM}x{Dp}xi32>")
    a(f"    %cSq_m = arith.constant dense<{Sq}> : tensor<{BM}x1xi32>")
    a(f"    %mrow = arith.cmpi slt, %ome, %cSq_m : tensor<{BM}x1xi32>")
    a(f"    %mrowb = tt.broadcast %mrow : tensor<{BM}x1xi1> -> tensor<{BM}x{Dp}xi1>")
    a(f"    %cD_d = arith.constant dense<{D}> : tensor<1x{Dp}xi32>")
    a(f"    %mcol = arith.cmpi slt, %rde0, %cD_d : tensor<1x{Dp}xi32>")
    a(f"    %mcolb_m = tt.broadcast %mcol : tensor<1x{Dp}xi1> -> tensor<{BM}x{Dp}xi1>")
    a(f"    %qmask = arith.andi %mrowb, %mcolb_m : tensor<{BM}x{Dp}xi1>")
    a(f"    %qbs = tt.splat %qb : !tt.ptr<{T}> -> tensor<{BM}x{Dp}x!tt.ptr<{T}>>")
    a(f"    %qp = tt.addptr %qbs, %qo_off : tensor<{BM}x{Dp}x!tt.ptr<{T}>>, tensor<{BM}x{Dp}xi32>")
    a(f"    %zq = arith.constant dense<0.000000e+00> : tensor<{BM}x{Dp}x{T}>")
    a(f"    %q0 = tt.load %qp, %qmask, %zq : tensor<{BM}x{Dp}x!tt.ptr<{T}>>")
    if scale_in_dtype is not None:
        a(f"    %qsc = arith.constant dense<{f16_hex(scale_in_dtype, T)}> : tensor<{BM}x{Dp}x{T}>")
        a(f"    %qt = arith.mulf %q0, %qsc : tensor<{BM}x{Dp}x{T}>")
        qt = "%qt"
    else:
        qt = "%q0"
    # [Dp, BN] offsets for k^T: d[:,None] + n[None,:]*D ; [BN, Dp] for v: n[:,None]*D + d[None,:]
    a(f"    %rde1 = tt.expand_dims %rd {{axis = 1 : i32}} : tensor<{Dp}xi32> -> tensor<{Dp}x1xi32>")
    a(f"    %rdb_k = tt.broadcast %rde1 : tensor<{Dp}x1xi32> -> tensor<{Dp}x{BN}xi32>")
    a(f"    %mcol_k = arith.cmpi slt, %rde1, %cD_k : tensor<{Dp}x1xi32>".replace("%cD_k", "%cD_k1"))
    L.insert(len(L) - 1, f"    %cD_k1 = arith.constant dense<{D}> : tensor<{Dp}x1xi32>")
    a(f"    %mcolb_k = tt.broadcast %mcol_k : tensor<{Dp}x1xi1> -> tensor<{Dp}x{BN}xi1>")
    a(f"    %rne0 = tt.expand_dims %rn {{axis = 0 : i32}} : tensor<{BN}xi32> -> tensor<1x{BN}xi32>")
    a(f"    %rne1 = tt.expand_dims %rn {{axis = 1 : i32}} : tensor<{BN}xi32> -> tensor<{BN}x1xi32>")
    a(f"    %rdb_v = tt.broadcast %rde0 : tensor<1x{Dp}xi32> -> tensor<{BN}x{Dp}xi32>")
    a(f"    %mcolb_v = tt.broadcast %mcol : tensor<1x{Dp}xi1> -> tensor<{BN}x{Dp}xi1>")
    a(f"    %kbs = tt.splat %kb : !tt.ptr<{T}> -> tensor<{Dp}x{BN}x!tt.ptr<{T}>>")
    a(f"    %vbs = tt.splat %vb : !tt.ptr<{T}> -> tensor<{BN}x{Dp}x!tt.ptr<{T}>>")
    a(f"    %zk = arith.constant dense<0.000000e+00> : tensor<{Dp}x{BN}x{T}>")
    a(f"    %zv = arith.constant dense<0.000000e+00> : tensor<{BN}x{Dp}x{T}>")
    a(f"    %cD_n0 = arith.constant dense<{D}> : tensor<1x{BN}xi32>")
    a(f"    %cD_n1 = arith.constant dense<{D}> : tensor<{BN}x1xi32>")
    a(f"    %cSk_n0 = arith.constant dense<{Sk}> : tensor<1x{BN}xi32>")
    a(f"    %cSk_n1 = arith.constant dense<{Sk}> : tensor<{BN}x1xi32>")
    # causal: rows + shift as [BM, 1]
    a(f"    %csh = arith.constant dense<{sh}> : tensor<{BM}x1xi32>")
    a(f"    %rlim = arith.addi %ome, %csh : tensor<{BM}x1xi32>")
    a(f"    %rlimb = tt.broadcast %rlim : tensor<{BM}x1xi32> -> tensor<{BM}x{BN}xi32>")
    a(f"    %ninf = arith.constant dense<0xFF800000> : tensor<{BM}x{BN}xf32>")
    a(f"    %zs = arith.constant dense<0.000000e+00> : tensor<{BM}x{BN}xf32>")
    a(f"    %ninf_m = arith.constant dense<0xFF800000> : tensor<{BM}xf32>")
    a(f"    %zero_m = arith.constant dense<0.000000e+00> : tensor<{BM}xf32>")
    a(f"    %acc0 = arith.constant dense<0.000000e+00> : tensor<{BM}x{Dp}xf32>")
    # loop bound
    NK = -(-Sk // BN)
    a(f"    %cNK = arith.constant {NK} : i32")
    if causal:
        # n_end = clamp(floor(((i+1)*BM - 1 + sh) / BN) + 1, 0, NK); with i >= 0 and sh >= 0 the floor is a plain divsi
        a("    %c1 = arith.constant 1 : i32")
        a("    %ip1 = arith.addi %i, %c1 : i32")
        a("    %rowend = arith.muli %ip1, %cBM : i32")
        a(f"    %cshm1 = arith.constant {sh - 1} : i32")
        a("    %lastc = arith.addi %rowend, %cshm1 : i32")
        a(f"    %cBN = arith.constant {BN} : i32")
        a("    %lastt = arith.divsi %lastc, %cBN : i32")
        a("    %nend0 = arith.addi %lastt, %c1 : i32")
        a("    %nend = arith.minsi %nend0, %cNK : i32")
    else:
        a("    %nend = arith.addi %cNK, %c0x : i32".replace("%c0x", "%cz"))
        L.insert(len(L) - 1, "    %cz = arith.constant 0 : i32")
    a("    %c0 = arith.constant 0 : i32")
    a("    %c1s = arith.constant 1 : i32")
    a(f"    %res:3 = scf.for %j = %c0 to %nend step %c1s iter_args(%acc = %acc0, %m = %ninf_m, %l = %zero_m) -> (tensor<{BM}x{Dp}xf32>, tensor<{BM}xf32>, tensor<{BM}xf32>)  : i32 {{")
    a(f"      %cBNj = arith.constant {BN} : i32")
    a("      %n0 = arith.muli %j, %cBNj : i32")
    a(f"      %n0s0 = tt.splat %n0 : i32 -> tensor<1x{BN}xi32>")
    a(f"      %cols0 = arith.addi %n0s0, %rne0 : tensor<1x{BN}xi32>")
    a(f"      %n0s1 = tt.splat %n0 : i32 -> tensor<{BN}x1xi32>")
    a(f"      %cols1 = arith.addi %n0s1, %rne1 : tensor<{BN}x1xi32>")
    # k^T pointers [Dp, BN]
    a(f"      %kcolD = arith.muli %cols0, %cD_n0 : tensor<1x{BN}xi32>")
    a(f"      %kcolDb = tt.broadcast %kcolD : tensor<1x{BN}xi32> -> tensor<{Dp}x{BN}xi32>")
    a(f"      %koffs = arith.addi %rdb_k, %kcolDb : tensor<{Dp}x{BN}xi32>")
    a(f"      %kp = tt.addptr %kbs, %koffs : tensor<{Dp}x{BN}x!tt.ptr<{T}>>, tensor<{Dp}x{BN}xi32>")
    a(f"      %kin = arith.cmpi slt, %cols0, %cSk_n0 : tensor<1x{BN}xi32>")
    a(f"      %kinb = tt.broadcast %kin : tensor<1x{BN}xi1> -> tensor<{Dp}x{BN}xi1>")
    a(f"      %kmask = arith.andi %mcolb_k, %kinb : tensor<{Dp}x{BN}xi1>")
    a(f"      %kt = tt.load %kp, %kmask, %zk : tensor<{Dp}x{BN}x!tt.ptr<{T}>>")
    a(f"      %s32 = tt.dot {qt}, %kt, %zs, inputPrecision = tf32 : tensor<{BM}x{Dp}x{T}> * tensor<{Dp}x{BN}x{T}> -> tensor<{BM}x{BN}xf32>")
    # the program's dot result type, then the elementwise chain with input-dtype rounding
    a(f"      %s16 = arith.truncf %s32 : tensor<{BM}x{BN}xf32> to tensor<{BM}x{BN}x{T}>")
    cur = "%s16"
    if softcap:
        a(f"      %scA = arith.constant dense<{f16_hex(1.0 / softcap, T)}> : tensor<{BM}x{BN}x{T}>")
        a(f"      %sc1 = arith.mulf {cur}, %scA : tensor<{BM}x{BN}x{T}>")
        a(f"      %sc1f = arith.extf %sc1 : tensor<{BM}x{BN}x{T}> to tensor<{BM}x{BN}xf32>")
        if tanh == "approx":
            # the hardware approximation (MUFU.TANH, sm_75+), as FlashAttention-2/3 apply softcap
            a(f'      %sc2f = tt.elementwise_inline_asm "tanh.approx.f32 $0, $1;" {{constraints = "=f,f", packed_element = 1 : i32, pure = true}} '
              f"%sc1f : tensor<{BM}x{BN}xf32> -> tensor<{BM}x{BN}xf32>")
        else:
            # libdevice tanhf, as Pallas lowers an f32 tanh (jax/_src/pallas/triton/lowering.py tanh_dispatch_table)
            a(f'      %sc2f = tt.extern_elementwise %sc1f {{libname = "", libpath = "", pure = true, symbol = "__nv_tanhf"}} : '
              f"(tensor<{BM}x{BN}xf32>) -> tensor<{BM}x{BN}xf32>")
        a(f"      %sc2 = arith.truncf %sc2f : tensor<{BM}x{BN}xf32> to tensor<{BM}x{BN}x{T}>")
        a(f"      %scB = arith.constant dense<{f16_hex(float(softcap), T)}> : tensor<{BM}x{BN}x{T}>")
        a(f"      %sc3 = arith.mulf %sc2, %scB : tensor<{BM}x{BN}x{T}>")
        cur = "%sc3"
    a(f"      %sf = arith.extf {cur} : tensor<{BM}x{BN}x{T}> to tensor<{BM}x{BN}xf32>")
    # masks: key bound, causal
    a(f"      %colsb = tt.broadcast %cols0 : tensor<1x{BN}xi32> -> tensor<{BM}x{BN}xi32>")
    a(f"      %cSk_mn = arith.constant dense<{Sk}> : tensor<{BM}x{BN}xi32>")
    a(f"      %valid0 = arith.cmpi slt, %colsb, %cSk_mn : tensor<{BM}x{BN}xi32>")
    if causal:
        a(f"      %cz_ok = arith.cmpi sle, %colsb, %rlimb : tensor<{BM}x{BN}xi32>")
        a(f"      %valid = arith.andi %valid0, %cz_ok : tensor<{BM}x{BN}xi1>")
    else:
        a(f"      %valid = arith.andi %valid0, %valid0 : tensor<{BM}x{BN}xi1>")
    a(f"      %sm = arith.select %valid, %sf, %ninf : tensor<{BM}x{BN}xi1>, tensor<{BM}x{BN}xf32>")
    a(f'      %rmax = "tt.reduce"(%sm) <{{axis = 1 : i32}}> ({{')
    a("      ^bb0(%x0: f32, %x1: f32):")
    a("        %mx = arith.maximumf %x0, %x1 : f32")
    a("        tt.reduce.return %mx : f32")
    a(f"      }}) : (tensor<{BM}x{BN}xf32>) -> tensor<{BM}xf32>")
    a(f"      %mnew = arith.maximumf %m, %rmax : tensor<{BM}xf32>")
    a(f"      %isninf = arith.cmpf oeq, %mnew, %ninf_m : tensor<{BM}xf32>")
    a(f"      %msafe = arith.select %isninf, %zero_m, %mnew : tensor<{BM}xi1>, tensor<{BM}xf32>")
    a(f"      %dm = arith.subf %m, %msafe : tensor<{BM}xf32>")
    a(f"      %alpha = math.exp %dm : tensor<{BM}xf32>")
    a(f"      %mse = tt.expand_dims %msafe {{axis = 1 : i32}} : tensor<{BM}xf32> -> tensor<{BM}x1xf32>")
    a(f"      %msb = tt.broadcast %mse : tensor<{BM}x1xf32> -> tensor<{BM}x{BN}xf32>")
    a(f"      %sd = arith.subf %sm, %msb : tensor<{BM}x{BN}xf32>")
    a(f"      %p = math.exp %sd : tensor<{BM}x{BN}xf32>")
    a(f'      %rsum = "tt.reduce"(%p) <{{axis = 1 : i32}}> ({{')
    a("      ^bb0(%y0: f32, %y1: f32):")
    a("        %ad = arith.addf %y0, %y1 : f32")
    a("        tt.reduce.return %ad : f32")
    a(f"      }}) : (tensor<{BM}x{BN}xf32>) -> tensor<{BM}xf32>")
    a(f"      %la = arith.mulf %l, %alpha : tensor<{BM}xf32>")
    a(f"      %lnew = arith.addf %la, %rsum : tensor<{BM}xf32>")
    a(f"      %ale = tt.expand_dims %alpha {{axis = 1 : i32}} : tensor<{BM}xf32> -> tensor<{BM}x1xf32>")
    a(f"      %alb = tt.broadcast %ale : tensor<{BM}x1xf32> -> tensor<{BM}x{Dp}xf32>")
    a(f"      %accs = arith.mulf %acc, %alb : tensor<{BM}x{Dp}xf32>")
    a(f"      %p16 = arith.truncf %p : tensor<{BM}x{BN}xf32> to tensor<{BM}x{BN}x{T}>")
    # v pointers [BN, Dp]
    a(f"      %vrowD = arith.muli %cols1, %cD_n1 : tensor<{BN}x1xi32>")
    a(f"      %vrowDb = tt.broadcast %vrowD : tensor<{BN}x1xi32> -> tensor<{BN}x{Dp}xi32>")
    a(f"      %voffs = arith.addi %vrowDb, %rdb_v : tensor<{BN}x{Dp}xi32>")
    a(f"      %vp = tt.addptr %vbs, %voffs : tensor<{BN}x{Dp}x!tt.ptr<{T}>>, tensor<{BN}x{Dp}xi32>")
    a(f"      %vin = arith.cmpi slt, %cols1, %cSk_n1 : tensor<{BN}x1xi32>")
    a(f"      %vinb = tt.broadcast %vin : tensor<{BN}x1xi1> -> tensor<{BN}x{Dp}xi1>")
    a(f"      %vmask = arith.andi %vinb, %mcolb_v : tensor<{BN}x{Dp}xi1>")
    a(f"      %vt = tt.load %vp, %vmask, %zv : tensor<{BN}x{Dp}x!tt.ptr<{T}>>")
    a(f"      %accn = tt.dot %p16, %vt, %accs, inputPrecision = tf32 : tensor<{BM}x{BN}x{T}> * tensor<{BN}x{Dp}x{T}> -> tensor<{BM}x{Dp}xf32>")
    a(f"      scf.yield %accn, %mnew, %lnew : tensor<{BM}x{Dp}xf32>, tensor<{BM}xf32>, tensor<{BM}xf32>")
    a("    }")
    a(f"    %lfe = tt.expand_dims %res#2 {{axis = 1 : i32}} : tensor<{BM}xf32> -> tensor<{BM}x1xf32>")
    a(f"    %lfb = tt.broadcast %lfe : tensor<{BM}x1xf32> -> tensor<{BM}x{Dp}xf32>")
    a(f"    %outf = arith.divf %res#0, %lfb : tensor<{BM}x{Dp}xf32>")
    a(f"    %out = arith.truncf %outf : tensor<{BM}x{Dp}xf32> to tensor<{BM}x{Dp}x{T}>")
    a(f"    %op = tt.addptr %obs, %qo_off : tensor<{BM}x{Dp}x!tt.ptr<{T}>>, tensor<{BM}x{Dp}xi32>")
    L.insert(len(L) - 1, f"    %obs = tt.splat %ob : !tt.ptr<{T}> -> tensor<{BM}x{Dp}x!tt.ptr<{T}>>")
    a(f"    tt.store %op, %out, %qmask : tensor<{BM}x{Dp}x!tt.ptr<{T}>>")
    a("    tt.return")
    a("  }")
    a("}")
    return "\n".join(L), dict(Dp=Dp, BM=BM, BN=BN, num_warps=warps, num_stages=stages, grid=B * Hq * NM)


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


def module(wid, override=None, tanh="libdevice"):
    fam, shape, kind = wid.split("/")
    B, Hq, Hkv, S, D, causal, softcap = (int(x) for x in shape.split("x"))
    T = {"v2a_prefill_f16": "f16", "v2a_prefill_bf16": "bf16"}[fam]
    cfg = config(D, bool(causal))
    if override:
        cfg = (cfg[0],) + tuple(override)
    name = f"x1b_fa_d{cfg[0]}_bm{cfg[1]}_bn{cfg[2]}_w{cfg[3]}_s{cfg[4]}" + ("_causal" if causal else "") + ("_softcap" if softcap else "")
    # the frontend scales q by 1/sqrt(D) in the input dtype (q / sqrt(D): a divide the compiler turns into a multiply
    # by the rounded reciprocal; rounds/r01/inspect/xla_passes/dump_pf_*: "multiply(q, 0.125)" / "0.10205")
    if tanh != "libdevice":
        name += "_tanh" + tanh
    text, meta = ttir(name, T, B, Hq, Hkv, S, S, D, bool(causal), float(softcap), 1.0 / math.sqrt(D), cfg, tanh=tanh)
    tq = f"tensor<{B}x{Hq}x{S}x{D}x{T}>"
    tk = f"tensor<{B}x{Hkv}x{S}x{D}x{T}>"
    cfgd = (f"{{debug = false, grid_x = {meta['grid']} : i32, grid_y = 1 : i32, grid_z = 1 : i32, ir = {mlir_str(text)}, "
            f"name = \"{name}\", num_stages = {meta['num_stages']} : i32, num_warps = {meta['num_warps']} : i32}}")
    mod = (f"module @jit_x1b attributes {{mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32}} {{\n"
           f"  func.func public @main(%arg0: {tq}, %arg1: {tk}, %arg2: {tk}) -> ({tq} {{jax.result_info = \"result\"}}) {{\n"
           f"    %0 = stablehlo.custom_call @\"__gpu$xla.gpu.triton\"(%arg0, %arg1, %arg2) {{api_version = 4 : i32, backend_config = {cfgd}}} : ({tq}, {tk}, {tk}) -> {tq}\n"
           f"    return %0 : {tq}\n  }}\n}}\n")
    return mod, text, dict(meta, name=name)


def main(outdir, wids, override=None, tanh="libdevice", suffix="x1b"):
    os.makedirs(outdir, exist_ok=True)
    meta = {}
    for wid in wids:
        mod, text, m = module(wid, override, tanh)
        base = wid.replace("/", "__") + ("" if suffix == "x1b" else "." + suffix)
        with open(os.path.join(outdir, base + ".x1b.mlir"), "w") as fh:
            fh.write(mod)
        with open(os.path.join(outdir, base + ".x1b.ttir"), "w") as fh:
            fh.write(text)
        meta[wid] = m
        print(wid, m, flush=True)
    with open(os.path.join(outdir, f"{suffix}_modules.json"), "w") as fh:
        json.dump(meta, fh, indent=1)


if __name__ == "__main__":
    # python gen_x1b.py OUTDIR [--cfg BM,BN,WARPS,STAGES] [--tanh approx] [--suffix NAME] WID ...
    args = sys.argv[2:]
    override, tanh, suffix = None, "libdevice", "x1b"
    while args and args[0].startswith("--"):
        flag, val = args[0], args[1]
        args = args[2:]
        if flag == "--cfg":
            override = tuple(int(x) for x in val.split(","))
        elif flag == "--tanh":
            tanh = val
        elif flag == "--suffix":
            suffix = val
    main(sys.argv[1], args, override, tanh, suffix)
