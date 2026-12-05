"""Print the Triton IR embedded (as MLIR bytecode) in the __gpu$xla.gpu.triton custom calls of a StableHLO module
written by gen_x1.py, as text, with jaxlib's own MLIR and Triton dialect bindings (parsing only, no device, no XLA
client). Usage: python ttir_text.py MODULE.mlir > kernel.ttir"""
import sys

from jax._src.lib.mlir import ir
from jax._src.lib.mlir.dialects import stablehlo  # noqa: F401  (registers the dialect with jaxlib's contexts)
from jaxlib.triton import dialect as tt_dialect


def main(path):
    with ir.Context() as ctx:
        ctx.allow_unregistered_dialects = True
        stablehlo.register_dialect(ctx)
        mod = ir.Module.parse(open(path).read())
        calls = []

        def walk(op):
            for region in op.regions:
                for block in region.blocks:
                    for o in block.operations:
                        if o.operation.name == "stablehlo.custom_call":
                            calls.append(o.operation)
                        walk(o.operation)
        walk(mod.operation)
    for c in calls:
        tgt = ir.StringAttr(c.attributes["call_target_name"]).value
        if tgt != "__gpu$xla.gpu.triton":
            continue
        cfg = ir.DictAttr(c.attributes["backend_config"])
        meta = {k: str(cfg[k]) for k in ("name", "num_warps", "num_stages", "grid_x", "grid_y", "grid_z") if k in cfg}
        blob = ir.StringAttr(cfg["ir"]).value_bytes
        with ir.Context() as tctx:
            tt_dialect.register_dialect(tctx)
            tctx.allow_unregistered_dialects = True
            tmod = ir.Module.parse(blob)
            print("// ", meta)
            print(tmod.operation.get_asm(enable_debug_info=False))


if __name__ == "__main__":
    main(sys.argv[1])
