"""Find where a compile stalls: run one side's compile of one workload as tools/run_workload.py does, and
sample the compiling process while it runs.

  python tacc/compile_diag.py <side snapshot> <mlir> <out dir> --tag NAME [--seed-autotune DIR]
         [--timeout S] [--samples 40,120,300] [--env K=V ...]

For a diagnosis after a gate run; nothing here is a gate record. The command, the environment
(harness.common.side_env) and the cap (class "other") are the ones tools/run_workload.py uses, except for
--env overrides, which the summary lists. The program goes to <out dir>/<tag>/program, never into
artifacts/compile, so no compile key is created or reused.

At each sample time, while the compile is still running, <out dir>/<tag>/sample_<t>s.txt gets the
process's state, every thread's state, wchan and current syscall, its open files, the node's /proc/locks,
and eu-stack of all threads. The summary is <out dir>/<tag>/summary.json.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from harness import common as C  # noqa: E402


def read(path):
    try:
        with open(path) as f:
            return f.read()
    except OSError as e:
        return f"<{e.__class__.__name__}: {e}>"


def find_compiler(prog):
    """PID of the python process that runs xla_side.py compile into prog (not capped.sh, time or timeout)."""
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                argv = [x.decode(errors="replace") for x in f.read().split(b"\0") if x]
            exe = os.readlink(f"/proc/{pid}/exe")
        except OSError:
            continue
        if prog in argv and any(x.endswith("xla_side.py") for x in argv) and "python" in os.path.basename(exe):
            return int(pid)
    return None


def sample(pid, path, t):
    out = [f"t={t}s utc={C.utc()} pid={pid} host={os.uname().nodename}"]
    out.append("--- status\n" + read(f"/proc/{pid}/status"))
    rows = []
    for tid in sorted(os.listdir(f"/proc/{pid}/task"), key=int) if os.path.isdir(f"/proc/{pid}/task") else []:
        st = read(f"/proc/{pid}/task/{tid}/stat").rsplit(")", 1)[-1].split()
        rows.append(f"{tid} state={st[0] if st else '?'} wchan={read(f'/proc/{pid}/task/{tid}/wchan').strip()} "
                    f"comm={read(f'/proc/{pid}/task/{tid}/comm').strip()} "
                    f"syscall={read(f'/proc/{pid}/task/{tid}/syscall').strip()[:60]}")
    out.append("--- threads (tid state wchan comm syscall)\n" + "\n".join(rows))
    fds = []
    try:
        for fd in sorted(os.listdir(f"/proc/{pid}/fd"), key=int):
            try:
                fds.append(f"{fd} -> {os.readlink(f'/proc/{pid}/fd/{fd}')}")
            except OSError:
                pass
    except OSError as e:
        fds.append(f"<{e}>")
    out.append("--- open files\n" + "\n".join(fds))
    out.append("--- /proc/locks\n" + read("/proc/locks"))
    try:
        p = subprocess.run(["eu-stack", "-p", str(pid)], capture_output=True, text=True, timeout=150)
        out.append("--- eu-stack\n" + p.stdout + p.stderr)
    except subprocess.TimeoutExpired:
        out.append("--- eu-stack: timed out after 150 s")
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("side")
    ap.add_argument("mlir")
    ap.add_argument("out")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed-autotune", default="")
    ap.add_argument("--timeout", type=int, default=360)
    ap.add_argument("--samples", default="40,120,300")
    ap.add_argument("--env", action="append", default=[])
    a = ap.parse_args(argv)
    tag_dir = os.path.join(os.path.abspath(a.out), a.tag)
    prog = os.path.join(tag_dir, "program")
    if os.path.exists(tag_dir):
        raise SystemExit(f"{tag_dir} exists; every diagnosis run gets a fresh directory")
    os.makedirs(tag_dir)
    cmd = C.side_cmd(a.side, "compile", a.mlir, prog)
    if a.seed_autotune:
        cmd += ["--seed-autotune", a.seed_autotune]
    env = C.side_env(a.side)
    overrides = dict(kv.split("=", 1) for kv in a.env)
    env.update(overrides)
    result = {}
    th = threading.Thread(target=lambda: result.update(
        C.capped("other", os.path.join(tag_dir, "compile.log"), cmd, env_vars=env, timeout=a.timeout)))
    t0 = time.time()
    utc_start = C.utc()
    th.start()
    taken = []
    for s in sorted(int(x) for x in a.samples.split(",") if x):
        while th.is_alive() and time.time() - t0 < s:
            th.join(timeout=1)
        if not th.is_alive():
            break
        pid = find_compiler(prog)
        if pid:
            path = os.path.join(tag_dir, f"sample_{s}s.txt")
            sample(pid, path, s)
            taken.append(path)
    th.join()
    cj = C.load_json(os.path.join(prog, "compile.json"), {})
    summary = {"tag": a.tag, "side": a.side, "mlir": a.mlir, "cmd": cmd, "env_overrides": overrides,
               "host": os.uname().nodename, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
               "utc_start": utc_start, "utc_end": C.utc(), "rc": result.get("rc"),
               "timed_out": result.get("timed_out"), "wall_s": result.get("wall_s"),
               "mem_peak_bytes": result.get("mem_peak_bytes"), "samples": taken,
               "compile_ok": cj.get("ok"), "xla_compile_wall_s": cj.get("compile_wall_s"),
               "compile_error": cj.get("error")}
    with open(os.path.join(tag_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: summary[k] for k in ("tag", "rc", "timed_out", "wall_s", "xla_compile_wall_s", "samples")}),
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
