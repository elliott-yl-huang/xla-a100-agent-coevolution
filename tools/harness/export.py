"""Export one family's PyTorch workload at one static shape to a StableHLO module for XLA.
Run in the "xla" venv with python -I and JAX_PLATFORMS=cpu (no GPU is needed to export).

Usage: python -I export.py <family> <out.mlir> <dim> [<dim> ...]

Path: the family's torch.nn.Module (tools/harness/workloads.py, the same definitions as the IREE
part of the project) -> torchax.extract_jax -> jax.jit(...).lower(...) -> StableHLO text.
- jax_enable_x64 is on, so int64 and float64 in the contract stay 64-bit.
- jax_default_matmul_precision is "highest": every dot and convolution carries precision HIGHEST, so
  XLA may not use TF32 for f32 operands (tools/harness/common.py FRONTEND).
- keep_unused=True, so the module's arguments are exactly the contract's inputs, in order.
- torchax decides how each torch op becomes jax/lax ops, and XLA sees the result. Fused torch ops
  therefore arrive as their component ops; XLA has no attention op to keep
  (references/XLA_INTEGRATION.md section 2).
- One import rule (SDPAReference below): the fp16 attention families are exported as the contract's
  reference composition, because torchax's lowering of F.scaled_dot_product_attention rounds the
  fp16 logits twice and lands at the edge of the contract's bound on any compiler.
"""
import json
import math
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
# torch.matmul never uses TF32 unless asked to, and the contracts are f32-accurate. jax's default lets
# XLA run f32 dots and convolutions on TF32 tensor cores on Ampere (seen on the A100, 2026-11-24:
# relative error 2.9e-4 against a tolerance of 1e-4), so the export asks for full precision.
jax.config.update("jax_default_matmul_precision", "highest")
import jax.numpy as jnp  # noqa: E402
import ml_dtypes  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torchax  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from harness import workloads as W  # noqa: E402

RAW = {torch.bfloat16: (ml_dtypes.bfloat16, torch.int16), torch.float8_e4m3fn: (ml_dtypes.float8_e4m3fn, torch.uint8),
       torch.float8_e5m2: (ml_dtypes.float8_e5m2, torch.uint8)}


class SDPAReference(torch.nn.Module):
    """Import rule for the fp16 attention families the workload table marks keep_sdpa (fam11, fam09).

    The module exported for them is the contract's own same-dtype reference composition
    (workloads.attn_torch_fp16, FlashAttention's attention_ref with upcast=False), with the f32
    softmax of the contract ("fp16 q, k, v; fp32 softmax inside every side") written out:
        s = (q / sqrt(D)) @ k^T      fp16, the logits are rounded once
        p = softmax(s in f32)        rounded to fp16 once
        o = p @ v                    fp16
    Why not F.scaled_dot_product_attention itself: torchax lowers it as (q @ k^T) * scale, which
    rounds the logits twice (once at sqrt(D) times their final size, once after scaling). The
    contract's bound is 2 x the error of the reference composition, so that form has little room
    left, and whether it passes hangs on rounding order, not on the compiler:
    - with XLA v1 on the A100 it missed the bound on fam11/3x8x233x233x128 (1.117 x, 2026-11-24);
    - on XLA's CPU backend the same module passes there (0.45 x), while the twice-rounded logits
      followed by an f32 softmax give 1.117 x again, and 0.96 x on fam11/2x16x1024x1024x128;
    - this composition gives 0.41 to 0.70 x on five shapes of fam11 and fam09 (CPU backend).
    A workload that fails for a rounding order chosen by the frontend would send rounds after a
    gap that no compiler patch should close."""

    def forward(self, q, k, v):
        s = torch.matmul(q / math.sqrt(q.shape[-1]), k.transpose(-1, -2))
        return torch.matmul(torch.softmax(s.float(), dim=-1).to(v.dtype), v)


def import_module_for(fam):
    """The torch module exported for a family: the workload table's module, or its import rule."""
    F = W.FAMILIES[fam]
    return SDPAReference if F.get("keep_sdpa") else F["module"]


def to_jax(t):
    """A torch tensor as a jax array of the same dtype (bf16 and fp8 through their raw bytes)."""
    t = t.contiguous().cpu()
    if t.dtype in RAW:
        npdt, view = RAW[t.dtype]
        return jnp.asarray(t.view(view).numpy().view(npdt).reshape(tuple(t.shape)))
    return jnp.asarray(t.numpy())


def lower(module, example):
    """(StableHLO text, number of leading parameter arguments). The lowered main takes the
    module's parameters and buffers first, in jax pytree order, then the inputs."""
    params, fn = torchax.extract_jax(module)
    jin = [to_jax(t) for t in example]
    low = jax.jit(fn, keep_unused=True).lower(params, jin)
    n_params = len(jax.tree_util.tree_leaves(params))
    return low.as_text(), n_params, params


def main():
    fam, out = sys.argv[1], sys.argv[2]
    shape = [int(v) for v in sys.argv[3:]]
    if os.path.exists(out):
        sys.exit(f"{out} exists")
    F = W.FAMILIES[fam]
    example = F["inputs"](shape, "normal", 0)
    M = import_module_for(fam)
    mod = M(shape) if F.get("module_takes_shape") else M()
    txt, n_params, _ = lower(mod.eval(), example)
    if n_params:
        sys.exit(f"{fam}: the module has {n_params} parameters; kernel families take every tensor as an input")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out + ".tmp", "w") as f:
        f.write(txt)
    os.replace(out + ".tmp", out)
    import importlib.metadata as md
    print(json.dumps(dict(family=fam, shape=shape, out=out, bytes=len(txt), module=M.__name__, torch=torch.__version__, jax=jax.__version__,
                          torchax=md.version("torchax"), numpy=np.__version__)))


if __name__ == "__main__":
    main()
