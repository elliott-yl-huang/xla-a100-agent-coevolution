#!/usr/bin/env python3
"""Register a compiler version (v1, v2, ...) or freeze it.

  register_version.py vK --build-dir SNAPSHOT [--xla-source DIR] [--versions-dir versions] [--allow-wheel]
  register_version.py vK --freeze [--versions-dir versions]

Registering records the XLA source commit, which must be clean and must be the commit the
snapshot was built from, and the sha256 of the snapshot's binaries, in versions/vK/manifest.json
and versions/vK/SHA256SUMS. Binaries stay out of git. A version is registered once; freezing
writes versions/vK/frozen.json once. Both append to versions/ledger.jsonl.

A snapshot of the stock jax wheel (snapshot_build.py wheel) has no local source build. It can be
registered only with --allow-wheel, and the manifest then says so: such a version serves
environment checks and the pairing study, not gate comparisons with source-built candidates.
"""
import argparse
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ledger  # noqa: E402

BINARIES = ["lib/xla_cuda_plugin.so", "bin/hlo-opt", "bin/hlo_runner_main", "bin/run_hlo_module"]


def git(src, *args):
    return subprocess.run(["git", "-C", src, *args], check=True, capture_output=True, text=True).stdout.strip()


def register(version, build_dir, src, vdir, allow_wheel=False):
    out = os.path.join(vdir, version)
    if os.path.exists(os.path.join(out, "manifest.json")):
        raise SystemExit(f"{version} is already registered")
    snap_p = os.path.join(build_dir, "snapshot.json")
    if not os.path.exists(snap_p):
        raise SystemExit(f"{build_dir} is not a snapshot (no snapshot.json); make one with tools/snapshot_build.py")
    with open(snap_p) as f:
        snap = json.load(f)
    if snap["kind"] == "wheel":
        if not allow_wheel:
            raise SystemExit("this snapshot is the stock jax wheel; pass --allow-wheel to register it, knowingly")
        sha = snap["xla_source_commit"]
    else:
        sha = git(src, "rev-parse", "HEAD")
        if git(src, "status", "--porcelain", "--untracked-files=no"):
            raise SystemExit(f"{src} has uncommitted changes; a version must be a clean commit")
        if snap.get("source_dirty"):
            raise SystemExit("the snapshot was made from a tree with uncommitted changes; rebuild from a clean commit")
        if snap.get("xla_source_commit") != sha:
            raise SystemExit(f"the snapshot was built from {snap.get('xla_source_commit')}, but {src} is at {sha}")
    bins = {}
    for rel in BINARIES:
        p = os.path.join(build_dir, rel)
        if os.path.exists(p):
            bins[rel] = ledger.sha256_file(p)
    if "lib/xla_cuda_plugin.so" not in bins:
        raise SystemExit(f"no lib/xla_cuda_plugin.so under {build_dir}")
    manifest = {"version": version, "registered_utc": ledger.utc(), "xla_source_commit": sha,
                "build_dir": os.path.abspath(build_dir), "binaries_sha256": bins, "snapshot_kind": snap["kind"],
                "bazel_config": snap.get("bazel_config"), "bazel_flags": snap.get("bazel_flags"), "wheel_versions": snap.get("wheel_versions"),
                "note": ("stock jax wheel, not a local source build: not for gate comparisons with source-built candidates"
                         if snap["kind"] == "wheel" else None)}
    ledger.write_new(os.path.join(out, "manifest.json"), manifest)
    with open(os.path.join(out, "SHA256SUMS"), "w") as f:
        for rel, h in sorted(bins.items()):
            f.write(f"{h}  {rel}\n")
    ledger.append(os.path.join(vdir, "ledger.jsonl"), {"kind": "register_version", "version": version,
                                                      "xla_source_commit": sha, "binaries": len(bins),
                                                      "snapshot_kind": snap["kind"]})
    return manifest


def freeze(version, vdir):
    out = os.path.join(vdir, version)
    if not os.path.exists(os.path.join(out, "manifest.json")):
        raise SystemExit(f"{version} is not registered")
    rec = {"version": version, "frozen": True, "frozen_utc": ledger.utc()}
    ledger.write_new(os.path.join(out, "frozen.json"), rec)
    ledger.append(os.path.join(vdir, "ledger.jsonl"), {"kind": "freeze_version", "version": version})
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("version")
    ap.add_argument("--build-dir")
    ap.add_argument("--xla-source", default="third_party/xla")
    ap.add_argument("--versions-dir", default="versions")
    ap.add_argument("--allow-wheel", action="store_true")
    ap.add_argument("--freeze", action="store_true")
    a = ap.parse_args(argv)
    if not re.fullmatch(r"v[1-9][0-9]*", a.version):
        raise SystemExit("version must look like v1, v2, ...")
    if a.freeze:
        print(freeze(a.version, a.versions_dir))
    else:
        if not a.build_dir:
            raise SystemExit("--build-dir is required to register")
        m = register(a.version, a.build_dir, a.xla_source, a.versions_dir, a.allow_wheel)
        print(f"registered {a.version}: commit {m['xla_source_commit'][:12]}, {len(m['binaries_sha256'])} binaries, {m['snapshot_kind']} snapshot")
    return 0


if __name__ == "__main__":
    sys.exit(main())
