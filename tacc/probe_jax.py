"""A100 probe, JAX/XLA part: device, compile of a StableHLO module, executable serialization,
XLA dumps, autotune cache, and an NVTX "timed" range for ncu. Prints one JSON object per check.
Usage: probe_jax.py OUT_DIR [--iters N]
"""
import json
import os
import sys
import time

out = sys.argv[1]
iters = int(sys.argv[sys.argv.index("--iters") + 1]) if "--iters" in sys.argv else 13
os.makedirs(out, exist_ok=True)


def say(name, **kw):
    print(json.dumps({"check": name, **kw}), flush=True)


import numpy as np  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax._src import xla_bridge as xb  # noqa: E402
from jax._src.lib import xla_client as xc  # noqa: E402

be = xb.get_backend()
dev = be.local_devices()[0]
say("backend", platform=be.platform, platform_version=be.platform_version, device=str(dev), jax=jax.__version__)

rng = np.random.default_rng(0)
M, N, K = 1024, 1024, 1024
a16 = rng.standard_normal((M, K)).astype(np.float16)
b16 = rng.standard_normal((K, N)).astype(np.float16)
f = lambda a, b: a @ b  # noqa: E731
low = jax.jit(f).lower(a16, b16)
text = low.as_text()
open(os.path.join(out, "gemm_f16.stablehlo.mlir"), "w").write(text)

opts = xc.CompileOptions()
dump = os.path.join(out, "dump")
cache = os.path.join(out, "autotune")
os.makedirs(dump, exist_ok=True)
os.makedirs(cache, exist_ok=True)
ov = [("xla_dump_to", dump), ("xla_dump_hlo_as_text", True), ("xla_gpu_dump_llvmir", True),
      ("xla_autotune_cache_dir", cache)]
try:
    opts.env_option_overrides = ov
    say("env_option_overrides", ok=True, set=[k for k, _ in ov])
except Exception as e:  # noqa: BLE001
    say("env_option_overrides", ok=False, error=repr(e)[:300])

devs = xc.DeviceList((dev,))
t0 = time.time()
exe = be.compile_and_load(text, devs, opts)
say("compile_and_load", ok=True, wall_s=round(time.time() - t0, 2), fingerprint=str(getattr(exe, "fingerprint", None))[:40],
    code_bytes=exe.size_of_generated_code_in_bytes())
say("dump_files", files=sorted(os.listdir(dump))[:60], autotune_cache=sorted(os.listdir(cache))[:20])
hlo = exe.get_hlo_text() if hasattr(exe, "get_hlo_text") else exe.hlo_modules()[0].to_string()
open(os.path.join(out, "gemm_f16.optimized_hlo.txt"), "w").write(hlo)
say("optimized_hlo", n_chars=len(hlo), has_triton=("triton" in hlo), has_cublas=("cublas" in hlo), head=hlo[:1500])

ins = [jax.device_put(x, dev) for x in (a16, b16)]
try:
    res = exe.execute(ins)
    got = np.asarray(res[0]).astype(np.float64)
    ref = a16.astype(np.float64) @ b16.astype(np.float64)
    say("execute", ok=True, max_abs_err=float(np.abs(got - ref).max()), ref_absmax=float(np.abs(ref).max()))
except Exception as e:  # noqa: BLE001
    say("execute", ok=False, error=repr(e)[:400])

# serialization round trip (the "compiled program" artifact)
try:
    blob = be.serialize_executable(exe)
    p = os.path.join(out, "gemm_f16.xla")
    open(p, "wb").write(blob)
    exe2 = be.deserialize_executable(blob, devs, opts)
    r2 = np.asarray(exe2.execute(ins)[0])
    say("serialize", ok=True, n_bytes=len(blob), same_output=bool((r2 == np.asarray(res[0])).all()))
    exe = exe2
except Exception as e:  # noqa: BLE001
    say("serialize", ok=False, error=repr(e)[:500])

# determinism of a second compile with the autotune cache in place
try:
    opts2 = xc.CompileOptions()
    opts2.env_option_overrides = [("xla_autotune_cache_dir", cache)]
    exe3 = be.compile_and_load(text, devs, opts2)
    h3 = exe3.get_hlo_text() if hasattr(exe3, "get_hlo_text") else ""
    b3 = be.serialize_executable(exe3)
    say("recompile_with_cache", same_hlo=(h3 == hlo), same_bytes=(b3 == blob), n_bytes=len(b3))
except Exception as e:  # noqa: BLE001
    say("recompile_with_cache", ok=False, error=repr(e)[:400])

# timed range for ncu: 3 warm-up calls, then 10 calls inside an NVTX range named "timed"
try:
    import nvtx
    for _ in range(3):
        exe.execute(ins)[0].block_until_ready()
    walls = []
    with nvtx.annotate("timed"):
        for _ in range(iters - 3):
            t = time.perf_counter()
            exe.execute(ins)[0].block_until_ready()
            walls.append((time.perf_counter() - t) * 1e6)
    say("timed_range", ok=True, calls=len(walls), wall_us_median=float(np.median(walls)), wall_us_min=float(min(walls)))
except Exception as e:  # noqa: BLE001
    say("timed_range", ok=False, error=repr(e)[:400])
