"""Discriminating experiment X1 of round r01 (v2 run), S2-S4 triage of gap "attention materializes the score matrix".

Writes, for prefill attention training workloads, a StableHLO module with the workload's exact signature
(main(q[B,Hq,S,D], k[B,Hkv,S,D], v[B,Hkv,S,D]) -> o[B,Hq,S,D]) that states the fused form explicitly: one Triton
flash-attention kernel (Pallas, Triton backend of jax 0.12.1, which is built from XLA v1's commit, so the embedded
Triton IR is the dialect version XLA v1 compiles) as a __gpu$xla.gpu.triton custom call. The module is compiled
and run by XLA v1 through tools/run_workload.py --exp-input (oracle check + ABBA timing against v1's own program).

Kernel (FlashAttention-2 forward algorithm, Dao 2023): grid (ceil(S/BM), B*Hq); a program owns BM query rows of
one (batch, query head); it streams the K/V rows of the head's KV head (h // (Hq/Hkv): grouped-query heads read
their shared KV head, no copy) in BN-row tiles: s = q k^T (f32 accumulate), s *= 1/sqrt(D), optional softcap
c*tanh(s/c), causal mask (bottom-right: col <= row + Sk - Sq) only on tiles that cross the diagonal, online softmax
(running max m, running sum l, rescale of the accumulator), p rounded to the input dtype before p v (f32
accumulate); out = acc / l in the input dtype. Causal programs stop at the diagonal tile. Head sizes that are not
a power of two are zero-padded (to 128 or 256) inside the module: zero columns add nothing to q k^T and the padded
output columns are sliced off; the pad and slice cost an extra copy (counted against the fused form).

This is an experiment input, not a compiler change. Run on a GPU node: python gen_x1.py OUTDIR WID [WID ...]
"""
import json
import math
import os
import sys

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu


def pow2_at_least(n):
    p = 1
    while p < n:
        p *= 2
    return p


def config(D, causal):
    """Block sizes per padded head size, in the spirit of FA2's per-head-dim table (flash_fwd_launch_template.h)
    within the A100's 164 KB of shared memory per block: (BM, BN, num_warps, num_stages)."""
    Dp = pow2_at_least(max(D, 16))
    if Dp <= 64:
        return Dp, (128, 64, 4, 3)
    if Dp <= 128:
        return Dp, (128, 64, 8, 2) if not causal else (128, 64, 4, 2)
    return Dp, (64, 64, 4, 2)


def fa_kernel(q_ref, k_ref, v_ref, o_ref, *, scale, causal, softcap, BM, BN, Sq, Sk):
    i = pl.program_id(0)
    q = q_ref[...]                                   # [BM, Dp], input dtype
    m = jnp.full((BM,), -jnp.inf, jnp.float32)
    l = jnp.zeros((BM,), jnp.float32)
    acc = jnp.zeros((BM, q.shape[-1]), jnp.float32)
    rows = i * BM + lax.broadcasted_iota(jnp.int32, (BM, BN), 0)
    shift = Sk - Sq

    def step(j, carry, masked):
        acc, m, l = carry
        k = k_ref[pl.ds(j * BN, BN), :]
        v = v_ref[pl.ds(j * BN, BN), :]
        s = plgpu.dot(q, k, trans_b=True) * scale       # f32 [BM, BN]
        if softcap:
            s = softcap * jnp.tanh(s / softcap)
        if masked:
            cols = j * BN + lax.broadcasted_iota(jnp.int32, (BM, BN), 1)
            s = jnp.where(cols <= rows + shift, s, -jnp.inf)
        m_new = jnp.maximum(m, s.max(axis=1))
        m_safe = jnp.where(m_new == -jnp.inf, 0.0, m_new)
        alpha = jnp.exp(m - m_safe)
        p = jnp.exp(s - m_safe[:, None])
        l = l * alpha + p.sum(axis=1)
        acc = acc * alpha[:, None] + plgpu.dot(p.astype(v.dtype), v)
        return acc, m_new, l

    n_kv = pl.cdiv(Sk, BN)
    if causal:
        # tiles j with (j+1)*BN-1 <= i*BM + shift need no mask; tiles up to the last one that touches the diagonal do
        n_full = jnp.clip((i * BM + shift + 1) // BN, 0, n_kv)
        n_end = jnp.clip(((i + 1) * BM - 1 + shift) // BN + 1, 0, n_kv)
        carry = lax.fori_loop(0, n_full, lambda j, c: step(j, c, False), (acc, m, l))
        acc, m, l = lax.fori_loop(n_full, n_end, lambda j, c: step(j, c, True), carry)
    else:
        acc, m, l = lax.fori_loop(0, n_kv, lambda j, c: step(j, c, False), (acc, m, l))
    o_ref[...] = (acc / l[:, None]).astype(o_ref.dtype)


def fused_attention(q, k, v, *, causal, softcap):
    B, Hq, Sq, D = q.shape
    Hkv, Sk = k.shape[1], k.shape[2]
    g = Hq // Hkv
    Dp, (BM, BN, warps, stages) = config(D, causal)
    if Dp != D:
        pad = ((0, 0), (0, 0), (0, 0), (0, Dp - D))
        q, k, v = jnp.pad(q, pad), jnp.pad(k, pad), jnp.pad(v, pad)
    kern = lambda *r: fa_kernel(*r, scale=1.0 / math.sqrt(D), causal=causal, softcap=softcap, BM=BM, BN=BN, Sq=Sq, Sk=Sk)
    o = pl.pallas_call(
        kern,
        out_shape=jax.ShapeDtypeStruct((B, Hq, Sq, Dp), q.dtype),
        grid=(pl.cdiv(Sq, BM), B * Hq),
        in_specs=[pl.BlockSpec((None, None, BM, Dp), lambda i, bh: (bh // Hq, bh % Hq, i, 0)),
                  pl.BlockSpec((None, None, Sk, Dp), lambda i, bh: (bh // Hq, (bh % Hq) // g, 0, 0)),
                  pl.BlockSpec((None, None, Sk, Dp), lambda i, bh: (bh // Hq, (bh % Hq) // g, 0, 0))],
        out_specs=pl.BlockSpec((None, None, BM, Dp), lambda i, bh: (bh // Hq, bh % Hq, i, 0)),
        compiler_params=plgpu.CompilerParams(num_warps=warps, num_stages=stages),
        name=f"x1_fa_d{Dp}_bm{BM}_bn{BN}_w{warps}_s{stages}{'_causal' if causal else ''}{'_softcap' if softcap else ''}",
    )(q, k, v)
    return o[..., :D] if Dp != D else o, dict(D=D, Dp=Dp, BM=BM, BN=BN, num_warps=warps, num_stages=stages)


def main(outdir, wids):
    os.makedirs(outdir, exist_ok=True)
    meta = {}
    for wid in wids:
        fam, shape, kind = wid.split("/")
        B, Hq, Hkv, S, D, causal, softcap = (int(x) for x in shape.split("x"))
        dt = {"v2a_prefill_f16": jnp.float16, "v2a_prefill_bf16": jnp.bfloat16}[fam]
        q = jax.ShapeDtypeStruct((B, Hq, S, D), dt)
        kv = jax.ShapeDtypeStruct((B, Hkv, S, D), dt)
        cfg = {}

        def f(q, k, v):
            o, c = fused_attention(q, k, v, causal=bool(causal), softcap=float(softcap))
            cfg.update(c)
            return o
        text = jax.jit(f).lower(q, kv, kv).as_text()
        name = wid.replace("/", "__") + ".mlir"
        with open(os.path.join(outdir, name), "w") as fh:
            fh.write(text)
        meta[wid] = dict(cfg, file=name, bytes=len(text))
        print(wid, meta[wid], flush=True)
    with open(os.path.join(outdir, "x1_modules.json"), "w") as fh:
        json.dump({"jax": jax.__version__, "modules": meta}, fh, indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
