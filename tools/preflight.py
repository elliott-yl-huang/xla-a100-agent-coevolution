#!/usr/bin/env python3
"""Read-only environment probe for S0; makes no performance or support claims.

  preflight.py [--json OUT]

Probes the GPU, CUDA toolkit, ncu, Bazel and git, the two Python environments of
config/environment.json (versions of jax, jaxlib, torchax and torch, and the device each sees),
and the XLA source tree (environment xla_source): its commit and whether that equals
config/experiment.json xla_v1.commit. Lists the snapshots found. Exit code 1 if the source commit
does not match, if the GPU is not the configured target, if a pinned frontend version differs, or if
the installed ncu does not accept the configured timing.ncu_clock_control.
"""
import argparse
import datetime
import json
import os
import pathlib
import platform
import shutil
import subprocess

REPO = pathlib.Path(__file__).resolve().parent.parent


def probe(cmd, timeout=120, env=None):
    exe = cmd[0] if os.path.isabs(cmd[0]) else shutil.which(cmd[0])
    if exe is None or not os.path.exists(exe):
        return {"command": cmd, "status": "NOT_FOUND"}
    try:
        p = subprocess.run([exe] + cmd[1:], text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           timeout=timeout, check=False, env=env)
        return {"command": cmd, "status": "OK" if p.returncode == 0 else "EXIT_NONZERO",
                "exit_code": p.returncode, "stdout": p.stdout[:4000], "stderr": p.stderr[-2000:]}
    except subprocess.TimeoutExpired:
        return {"command": cmd, "status": "TIMEOUT"}


def load(p):
    return json.loads(p.read_text()) if p.exists() else None


def ncu_clock_values(help_text):
    """The values `ncu --help` lists for --clock-control (they follow the option, one word per line)."""
    out, inside = [], False
    for ln in help_text.splitlines():
        if ln.lstrip().startswith("--clock-control"):
            inside = True
        elif inside and ln.lstrip().startswith("--"):
            break
        elif inside and len(ln.split()) == 1 and ln.split()[0].isalpha():
            out.append(ln.split()[0])
    return out


def ncu_clock_check(ncu, configured):
    """(record, problem or None): is the configured timing.ncu_clock_control a value this ncu accepts?"""
    exe = ncu if os.path.isabs(ncu) else shutil.which(ncu)
    if exe is None or not os.path.exists(exe):
        return {"configured": configured, "ncu_allows": None}, None      # a missing ncu is reported by its own probe
    p = subprocess.run([exe, "--help"], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120, check=False)
    allowed = ncu_clock_values(p.stdout)
    rec = {"configured": configured, "ncu_allows": allowed}
    if allowed and configured not in allowed:
        return rec, f"timing.ncu_clock_control is {configured!r}; this ncu allows {allowed}"
    return rec, None


XLA_PY = ("import json, importlib.metadata as md\n"
          "import jax\n"
          "v = {p: md.version(p) for p in ('jax', 'jaxlib', 'torchax', 'torch', 'numpy')}\n"
          "try:\n"
          "    from jax._src import xla_bridge as xb\n"
          "    be = xb.get_backend()\n"
          "    v.update(platform=be.platform, platform_version=be.platform_version, devices=[str(d) for d in be.local_devices()])\n"
          "except Exception as e:\n"
          "    v.update(backend_error=repr(e)[:500])\n"
          "print(json.dumps(v))\n")
MAIN_PY = ("import json, torch\n"
           "print(json.dumps({'torch': torch.__version__, 'cuda_available': torch.cuda.is_available(),\n"
           "                  'cuda_runtime': torch.version.cuda,\n"
           "                  'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}))\n")


def last_json(rec):
    try:
        return json.loads([ln for ln in rec.get("stdout", "").splitlines() if ln.startswith("{")][-1])
    except (IndexError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--json", type=pathlib.Path, dest="output")
    args = ap.parse_args()
    envj = load(REPO / "config" / "environment.json") or {}
    exp = load(REPO / "config" / "experiment.json") or {}
    cuda = envj.get("cuda_home", "/usr/local/cuda")
    pys = envj.get("python_envs", {})
    checks = [probe(["nvidia-smi", "--query-gpu=name,compute_cap,memory.total,driver_version", "--format=csv,noheader"]),
              probe([os.path.join(cuda, "bin", "nvcc"), "--version"]),
              probe([envj.get("ncu", "ncu"), "--version"]),
              probe([envj.get("bazel", "bazel"), "--version"]),
              probe(["git", "--version"])]
    xla_py = probe([pys["xla"], "-I", "-c", XLA_PY]) if pys.get("xla") else {"status": "NOT_CONFIGURED"}
    main_py = probe([pys["main"], "-I", "-c", MAIN_PY]) if pys.get("main") else {"status": "NOT_CONFIGURED"}
    src = envj.get("xla_source")
    if src and not os.path.isabs(src):
        src = str(REPO / src)
    commit = None
    if src and os.path.isdir(src):
        p = subprocess.run(["git", "-C", src, "rev-parse", "HEAD"], capture_output=True, text=True)
        commit = p.stdout.strip() or None
    want = exp.get("xla_v1", {}).get("commit")
    snaps = {}
    sdir = envj.get("snapshots_dir")
    if sdir and os.path.isdir(sdir):
        for name in sorted(os.listdir(sdir)):
            sj = load(pathlib.Path(sdir) / name / "snapshot.json")
            if sj:
                snaps[name] = {"kind": sj.get("kind"), "xla_source_commit": sj.get("xla_source_commit"),
                               "source_dirty": sj.get("source_dirty"), "files": sorted(sj.get("files", {}))}
    xv, fe = last_json(xla_py) or {}, exp.get("frontend", {})
    pins = {k: (xv.get(k), fe.get(k)) for k in ("jax", "jaxlib", "torchax") if fe.get(k)}
    pin_mismatch = {k: v for k, v in pins.items() if v[0] != v[1]}
    gpu_line = checks[0].get("stdout", "").strip().splitlines()[0] if checks[0].get("status") == "OK" else ""
    cap = gpu_line.split(",")[1].strip() if gpu_line.count(",") >= 3 else None
    want_cap = {"sm_80": "8.0"}.get(exp.get("target", {}).get("cuda_target"))
    problems = []
    if commit != want:
        problems.append(f"xla_source is at {commit}, experiment xla_v1.commit is {want}")
    if want_cap and cap != want_cap:
        problems.append(f"GPU compute capability is {cap}, the target needs {want_cap}")
    if pin_mismatch:
        problems.append(f"frontend versions differ from config/experiment.json frontend: {pin_mismatch}")
    clock, clock_problem = (None, None)
    if envj.get("timing_backend", "ncu") == "ncu":
        clock, clock_problem = ncu_clock_check(envj.get("ncu", "ncu"), exp.get("timing", {}).get("ncu_clock_control"))
        if clock_problem:
            problems.append(clock_problem)
    # The graphics clock sets the kernel time on this GPU (references/MEASUREMENT.md section 11); record what it reads now.
    gpu_clocks = probe(["nvidia-smi", "--query-gpu=clocks.current.graphics,clocks.max.graphics,clocks.current.memory,pstate",
                        "--format=csv,noheader"])
    data = {"at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "host": platform.platform(),
            "note": "Read-only probes; successful discovery does not prove target compilation or correctness.",
            "gpu": gpu_line, "gpu_compute_cap": cap, "xla_source": src, "xla_source_commit": commit,
            "xla_v1_commit_expected": want, "xla_source_is_v1": commit == want, "checks": checks,
            "xla_venv": xla_py, "main_venv": main_py, "frontend_pins_found_vs_expected": pins, "snapshots": snaps,
            "timing_backend": envj.get("timing_backend", "ncu"), "ncu_clock_control": clock,
            "gpu_clocks_mhz_graphics_now_max_memory_pstate": gpu_clocks.get("stdout", "").strip() or gpu_clocks.get("status"),
            "problems": problems}
    payload = json.dumps(data, indent=2)
    print(payload)
    if args.output:
        if args.output.exists():
            raise SystemExit(f"{args.output} exists; records are not overwritten")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
