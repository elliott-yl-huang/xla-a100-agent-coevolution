"""Compile, run and replay one program with one XLA side. Runs in the "xla" venv with python -I.

  xla_side.py compile MLIR OUT_DIR [--flag NAME=VALUE ...] [--seed-autotune DIR]
  xla_side.py run     PROGRAM_DIR CASE_DIR OUT_PREFIX
  xla_side.py bench   PROGRAM_DIR CASE_DIR --iters N [--nvtx] [--wall-json FILE]

The side is chosen by the environment that tools/harness/common.py side_env() sets:
  JAX_PLATFORMS=cuda and XLA_SIDE_PLUGIN=<snapshot>/lib/xla_cuda_plugin.so   one GPU side
  JAX_PLATFORMS=cpu                                                           the cpu test side
XLA_SIDE_PLUGIN replaces the library that the installed jax CUDA plugin package would load, so
jax's own plugin setup (NVIDIA library loading, client options) is used unchanged.

compile  Reads a StableHLO module (text), compiles it once and writes into OUT_DIR:
           m.xla               the serialized executable; every later run loads this file, so
                               checks and timings always execute the same compiled program
           optimized_hlo.txt   XLA's optimized HLO (fusions, library calls, autotuned configs)
           dump/               XLA's own dumps (xla_dump_to), including generated PTX
           autotune/           the autotune cache of this compile (xla_autotune_cache_dir)
           compile.json        wall time, flags, hashes
         --flag passes one XLA DebugOptions field (verify each against xla/xla.proto of the pinned
         commit). --seed-autotune copies an earlier side's autotune cache in first (the whole
         tree), so that instructions XLA fingerprints as identical reuse that side's decision
         (MEASUREMENT.md section 9). compile.json then says how many instructions were tuned in
         this compile all the same (autotune_tuned_here): 0 for an unchanged compiler.
run      Loads m.xla, runs one call on the case's inputs and writes OUT_PREFIX<i>.bin in the
         contract's output dtypes.
bench    Loads m.xla and runs N calls, each synchronised. With --nvtx the calls after the first
         WARMUP sit in an NVTX range named "timed". With --wall-json the per-call host wall times
         (microseconds) are written; they are the timing source only when ncu cannot be used.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time

WARMUP = 3


def _backend():
    plugin = os.environ.get("XLA_SIDE_PLUGIN")
    if plugin:
        import jax_plugins.xla_cuda12 as pkg
        if not hasattr(pkg, "_get_library_path"):
            raise SystemExit("jax_plugins.xla_cuda12 has no _get_library_path: the pinned jax version changed; "
                             "see references/XLA_INTEGRATION.md section 3")
        import pathlib
        pkg._get_library_path = lambda: pathlib.Path(plugin)
    import jax
    jax.config.update("jax_enable_x64", True)
    from jax._src import xla_bridge as xb
    from jax._src.lib import xla_client as xc
    be = xb.get_backend()
    # jax reports the CUDA backend's platform as "gpu"; the plugin itself reports "cuda" in its version
    if plugin and be.platform not in ("gpu", "cuda"):
        raise SystemExit(f"expected the GPU backend from {plugin}, got {be.platform}")
    if plugin and "cuda" not in str(be.platform_version).lower():
        raise SystemExit(f"the GPU backend is not a CUDA plugin: {be.platform_version!r}")
    return jax, xc, be


def _cuda_data_dir():
    if not os.environ.get("XLA_SIDE_PLUGIN"):
        return None
    try:
        import importlib.util
        spec = importlib.util.find_spec("nvidia.cuda_nvcc")
        d = list(spec.submodule_search_locations)[0] if spec and spec.submodule_search_locations else None
        return d if d and os.path.isdir(os.path.join(d, "nvvm")) else None
    except (ImportError, ValueError, IndexError):
        return None


def _np_dtype(name):
    import numpy as np
    import ml_dtypes
    return {"torch.bfloat16": ml_dtypes.bfloat16, "torch.float8_e4m3fn": ml_dtypes.float8_e4m3fn,
            "torch.float8_e5m2": ml_dtypes.float8_e5m2, "torch.float16": np.float16, "torch.float32": np.float32,
            "torch.float64": np.float64, "torch.int8": np.int8, "torch.int32": np.int32, "torch.int64": np.int64,
            "torch.bool": np.bool_,
            # batch B5 (2026-12-01): unsigned 8-bit and complex inputs and outputs
            "torch.uint8": np.uint8, "torch.complex64": np.complex64, "torch.complex128": np.complex128}[name]


def _inputs(case_dir):
    import numpy as np
    with open(os.path.join(case_dir, "case.json")) as f:
        case = json.load(f)
    arrs = []
    for m in case["inputs"]:
        a = np.fromfile(m["file"], dtype=_np_dtype(m["dtype"])).reshape(m["shape"])
        arrs.append(a)
        _drop_cache(m["file"])
    return case, arrs


def _drop_cache(path):
    """The array is in memory now: hint the kernel to drop the file from the page cache. A model's
    weights would otherwise stay cached for the rest of the job and lower MemAvailable until the next
    step's memory precheck refuses (tools/harness/common.py drop_file_cache). Never an error."""
    if not hasattr(os, "posix_fadvise"):
        return
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass
    finally:
        os.close(fd)


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _options(xc, flags):
    opts = xc.CompileOptions()
    if flags:
        opts.env_option_overrides = flags
    return opts


def _value(v):
    if v in ("true", "True"):
        return True
    if v in ("false", "False"):
        return False
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


def autotune_entries(cache):
    """{relative path: {"sha256", "mtime_ns"}} of every entry of an autotune cache directory. XLA keeps
    one file per tuned instruction, <device fingerprint>/[<explicit version>/]<HLO fingerprint>.pb
    (xla/backends/autotuner/directory_store.cc); names starting with .tmp_ are its unfinished writes."""
    out = {}
    for root, dirs, files in os.walk(cache):
        dirs.sort()
        for fn in sorted(files):
            if not fn.startswith(".tmp_"):
                p = os.path.join(root, fn)
                out[os.path.relpath(p, cache)] = {"sha256": _sha(p), "mtime_ns": os.stat(p).st_mtime_ns}
    return out


def seed_autotune(src, cache):
    """Copy an earlier compile's autotune cache into this compile's cache directory, as a tree: the
    entries sit in a subdirectory per device, so a copy of the top-level files alone seeds nothing.
    Returns the entries as they are in `cache` before the compile (autotune_entries)."""
    if src and os.path.isdir(src):
        for rel in autotune_entries(src):
            dst = os.path.join(cache, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(os.path.join(src, rel), dst)
    return autotune_entries(cache)


def autotune_use(seeded, after):
    """What a compile did with its seed. XLA reads an entry it can use and leaves the file alone; an
    instruction it tunes is written, through a new file (xla/backends/autotuner/tiered_cache.cc,
    directory_store.cc). So an entry that is new or rewritten after the compile is an instruction
    tuned in this compile; a kept entry was reused, or belongs to an instruction this module lacks."""
    new = sorted(set(after) - set(seeded))
    rewritten = sorted(r for r in seeded if r in after and after[r] != seeded[r])
    return {"autotune_seeded_files": len(seeded), "autotune_cache_files": len(after),
            "autotune_tuned_here": len(new) + len(rewritten), "autotune_new_entries": new[:40],
            "autotune_rewritten_entries": [{"entry": r, "same_choice": after[r]["sha256"] == seeded[r]["sha256"]}
                                           for r in rewritten[:40]],
            "autotune_kept_entries": len(seeded) - len(rewritten)}


def cmd_compile(a):
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, "compile.json")):
        raise SystemExit(f"{a.out}/compile.json exists")
    dump, cache = os.path.join(a.out, "dump"), os.path.join(a.out, "autotune")
    os.makedirs(dump, exist_ok=True)
    os.makedirs(cache, exist_ok=True)
    seeded = seed_autotune(a.seed_autotune, cache)
    user = [(f.split("=", 1)[0], _value(f.split("=", 1)[1])) for f in a.flag]
    # xla_dump_emitter_re=ptx: XLA writes the PTX of every kernel it generates (gpu_compiler.cc dumps
    # an emitter's output only when this expression matches its name); the identity check hashes it.
    flags = [("xla_dump_to", dump), ("xla_dump_hlo_as_text", True), ("xla_dump_emitter_re", "ptx"),
             ("xla_autotune_cache_dir", cache)]
    # XLA looks for libdevice and ptxas relative to the plugin file; a snapshot is not inside the venv,
    # so name the venv's CUDA compiler package. The same directory for every side.
    cuda_dir = _cuda_data_dir()
    if cuda_dir and not any(k == "xla_gpu_cuda_data_dir" for k, _ in user):
        flags.append(("xla_gpu_cuda_data_dir", cuda_dir))
    flags += user
    jax, xc, be = _backend()
    dev = be.local_devices()[0]
    devs = xc.DeviceList((dev,))
    with open(a.mlir) as f:
        text = f.read()
    rec = {"mlir": a.mlir, "mlir_sha256": _sha(a.mlir), "flags": [[k, v] for k, v in flags], "user_flags": a.flag,
           "platform": be.platform, "platform_version": be.platform_version, "device": str(dev),
           "plugin": os.environ.get("XLA_SIDE_PLUGIN"), "autotune_seed": a.seed_autotune,
           "autotune_seeded_files": len(seeded), "jax": jax.__version__}
    t0 = time.time()
    try:
        exe = be.compile_and_load(text, devs, _options(xc, flags))
        rec["compile_wall_s"] = round(time.time() - t0, 3)
        hlo = exe.get_hlo_text() if hasattr(exe, "get_hlo_text") else "\n".join(m.to_string() for m in exe.hlo_modules())
        with open(os.path.join(a.out, "optimized_hlo.txt"), "w") as f:
            f.write(hlo)
        blob = be.serialize_executable(exe)
        with open(os.path.join(a.out, "m.xla"), "wb") as f:
            f.write(blob)
        rec.update(ok=True, xla_bytes=len(blob), xla_sha256=hashlib.sha256(blob).hexdigest(),
                   generated_code_bytes=exe.size_of_generated_code_in_bytes(), dump_files=len(os.listdir(dump)),
                   **autotune_use(seeded, autotune_entries(cache)))
    except Exception as e:  # noqa: BLE001 - a compile failure is a result, recorded as such
        rec.update(ok=False, compile_wall_s=round(time.time() - t0, 3), error=f"{type(e).__name__}: {str(e)[:4000]}")
    with open(os.path.join(a.out, "compile.json"), "w") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps({k: rec[k] for k in ("ok", "compile_wall_s") if k in rec} | ({"error": rec["error"][:300]} if not rec["ok"] else {})))
    return 0 if rec["ok"] else 1


def _load(program):
    jax, xc, be = _backend()
    dev = be.local_devices()[0]
    with open(os.path.join(program, "m.xla"), "rb") as f:
        blob = f.read()
    exe = be.deserialize_executable(blob, xc.DeviceList((dev,)), xc.CompileOptions())
    return jax, be, dev, exe


def _call(exe, ins):
    outs = exe.execute(ins)
    for o in outs:
        o.block_until_ready()
    return outs


def cmd_run(a):
    import numpy as np
    case, arrs = _inputs(a.case)
    jax, be, dev, exe = _load(a.program)
    ins = [jax.device_put(x, dev) for x in arrs]
    outs = _call(exe, ins)
    spec = case["outputs"]
    if len(outs) != len(spec):
        raise SystemExit(f"program returned {len(outs)} outputs, the contract has {len(spec)}")
    widened = []
    for i, (o, s) in enumerate(zip(outs, spec)):
        n = np.asarray(o)
        want = _np_dtype(s["dtype"])
        if list(n.shape) != list(s["shape"]):
            raise SystemExit(f"output {i}: shape {list(n.shape)}, the contract says {s['shape']}")
        if n.dtype != want:
            # Integer results may be widened to the contract's integer type (jax returns int32 indices from
            # top_k, the torch contract says int64): the values are unchanged. Nothing else is converted.
            if n.dtype.kind in "iu" and np.dtype(want).kind == n.dtype.kind and n.dtype.itemsize <= np.dtype(want).itemsize:
                widened.append({"output": i, "from": str(n.dtype), "to": s["dtype"]})
                n = n.astype(want)
            else:
                raise SystemExit(f"output {i}: dtype {n.dtype}, the contract says {s['dtype']}")
        n.tofile(f"{a.out_prefix}{i}.bin")
    print(json.dumps({"outputs": len(outs), "integer_outputs_widened": widened}))
    return 0


def cmd_bench(a):
    case, arrs = _inputs(a.case)
    jax, be, dev, exe = _load(a.program)
    ins = [jax.device_put(x, dev) for x in arrs]
    for x in ins:
        x.block_until_ready()
    walls = []

    def timed(n):
        for _ in range(n):
            t = time.perf_counter()
            _call(exe, ins)
            walls.append((time.perf_counter() - t) * 1e6)

    if a.nvtx:
        import nvtx
        warm = min(WARMUP, max(a.iters - 1, 0))
        timed(warm)
        with nvtx.annotate("timed"):
            timed(a.iters - warm)
    else:
        timed(a.iters)
    if a.wall_json:
        with open(a.wall_json, "w") as f:
            json.dump({"iters": a.iters, "per_call_wall_us": walls}, f)
    print(json.dumps({"iters": a.iters}))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compile")
    c.add_argument("mlir")
    c.add_argument("out")
    c.add_argument("--flag", action="append", default=[])
    c.add_argument("--seed-autotune")
    r = sub.add_parser("run")
    r.add_argument("program")
    r.add_argument("case")
    r.add_argument("out_prefix")
    b = sub.add_parser("bench")
    b.add_argument("program")
    b.add_argument("case")
    b.add_argument("--iters", type=int, required=True)
    b.add_argument("--nvtx", action="store_true")
    b.add_argument("--wall-json")
    a = ap.parse_args(argv)
    return {"compile": cmd_compile, "run": cmd_run, "bench": cmd_bench}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
