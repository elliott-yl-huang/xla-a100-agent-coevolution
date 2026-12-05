#!/usr/bin/env python3
"""Copy the XLA binaries of one build into a read-only snapshot directory (a "side").

  snapshot_build.py bazel BAZEL_BIN DEST [--source XLA_SOURCE] [--config LABEL] [--flags="BAZEL FLAGS"]
  snapshot_build.py wheel DEST

Every version (v1, v2, ...) and every candidate is measured from its own snapshot, so one Bazel
output tree can be reused for incremental builds of later candidates.

bazel  BAZEL_BIN is the bazel-bin directory of the XLA source tree after
         bazel build <xla_v1.bazel_flags> //xla/pjrt/c:pjrt_c_api_gpu_plugin.so [tools]
       Copies xla/pjrt/c/pjrt_c_api_gpu_plugin.so to DEST/lib/xla_cuda_plugin.so (the PJRT GPU
       plugin: XLA's compiler and runtime) and, when they were built, the inspection tools hlo-opt,
       hlo_runner_main and run_hlo_module to DEST/bin/. Records the XLA source commit and whether
       its tree was clean.
wheel  Copies the plugin that the pinned jax-cuda12-pjrt wheel of the "xla" venv installed. Its
       XLA is the v1 commit as built by the JAX release process (plus jax's WSL allocation patch,
       which does not apply to this machine). Use it to validate the environment and as a
       cross-check of the source-built v1; a version that candidates are compared with must come
       from the same source build as the candidates (references/XLA_INTEGRATION.md section 4).

Writes DEST/SHA256SUMS and DEST/snapshot.json and makes the files read-only. Works in DEST.partial
and renames it at the end; refuses an existing DEST or DEST.partial.
"""
import argparse
import json
import os
import shutil
import stat
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import common as C  # noqa: E402

PLUGIN_BAZEL = os.path.join("xla", "pjrt", "c", "pjrt_c_api_gpu_plugin.so")
TOOLS_BAZEL = {"hlo-opt": os.path.join("xla", "tools", "hlo-opt"),
               "hlo_runner_main": os.path.join("xla", "tools", "multihost_hlo_runner", "hlo_runner_main"),
               "run_hlo_module": os.path.join("xla", "tools", "run_hlo_module")}


def wheel_plugin():
    """(path of the installed plugin library, package versions) from the xla venv, without starting a GPU client."""
    code = ("import importlib.metadata as md, importlib.util as u, json, os;"
            "s = u.find_spec('jax_plugins.xla_cuda12');"
            "d = os.path.dirname(s.origin);"
            "print(json.dumps({'dir': d, 'versions': {p: md.version(p) for p in ('jax', 'jaxlib', 'jax-cuda12-pjrt', 'jax-cuda12-plugin')}}))")
    p = subprocess.run([C.py("xla"), "-I", "-c", code], capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"cannot locate jax_plugins.xla_cuda12 in the xla venv:\n{p.stderr[-2000:]}")
    info = json.loads(p.stdout.strip().splitlines()[-1])
    lib = os.path.join(info["dir"], "xla_cuda_plugin.so")
    if not os.path.exists(lib):
        raise SystemExit(f"{lib} does not exist")
    return lib, info["versions"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="kind", required=True)
    b = sub.add_parser("bazel")
    b.add_argument("bazel_bin")
    b.add_argument("dest")
    b.add_argument("--source", help="XLA source tree (default: environment xla_source)")
    b.add_argument("--config", help="label of the build configuration (default: experiment xla_v1.bazel_config)")
    b.add_argument("--flags", help="the bazel flags the build used, as one string; write --flags=\"...\" because the "
                                   "value starts with dashes (default: experiment xla_v1.bazel_flags)")
    w = sub.add_parser("wheel")
    w.add_argument("dest")
    a = ap.parse_args(argv)
    final = a.dest.rstrip("/")
    part = final + ".partial"
    for d in (final, part):
        if os.path.exists(d):
            raise SystemExit(f"{d} exists; snapshots are made once (a failed attempt leaves .partial for inspection)")
    exp = C.experiment()
    files, rec = {}, {"utc": C.utc(), "kind": a.kind}
    if a.kind == "bazel":
        src = a.source or C.env().get("xla_source")
        plugin = os.path.join(a.bazel_bin, PLUGIN_BAZEL)
        if not os.path.exists(plugin):
            raise SystemExit(f"missing {plugin}: build //xla/pjrt/c:pjrt_c_api_gpu_plugin.so first")
        files[C.PLUGIN] = plugin
        for name, rel in TOOLS_BAZEL.items():
            p = os.path.join(a.bazel_bin, rel)
            if os.path.exists(p):
                files[os.path.join("bin", name)] = p
        commit = dirty = None
        if src:
            commit = subprocess.run(["git", "-C", src, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or None
            dirty = bool(subprocess.run(["git", "-C", src, "status", "--porcelain", "--untracked-files=no"],
                                        capture_output=True, text=True).stdout.strip())
        rec.update(bazel_bin=os.path.abspath(a.bazel_bin), xla_source=src, xla_source_commit=commit, source_dirty=dirty,
                   bazel_config=a.config or exp["xla_v1"]["bazel_config"],
                   bazel_flags=a.flags.split() if a.flags else exp["xla_v1"].get("bazel_flags"))
    else:
        plugin, versions = wheel_plugin()
        files[C.PLUGIN] = plugin
        rec.update(wheel_plugin=plugin, wheel_versions=versions, xla_source_commit=exp["xla_v1"]["commit"],
                   xla_source_commit_basis=exp["xla_v1"]["pinned_by"], source_dirty=None)
    sums = {}
    for rel, src_file in files.items():
        dst = os.path.join(part, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src_file, dst, follow_symlinks=True)
        sums[rel] = C.sha256_file(dst)
    with open(os.path.join(part, "SHA256SUMS"), "w") as f:
        for k, v in sorted(sums.items()):
            f.write(f"{v}  {k}\n")
    rec["files"] = sums
    with open(os.path.join(part, "snapshot.json"), "w") as f:
        json.dump(rec, f, indent=1)
    for dp, _, fns in os.walk(part):
        for fn in fns:
            p = os.path.join(dp, fn)
            os.chmod(p, os.stat(p).st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    os.rename(part, final)
    print(json.dumps({"dest": final, "kind": a.kind, "commit": rec.get("xla_source_commit"), "source_dirty": rec.get("source_dirty"),
                      "files": sorted(sums)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
