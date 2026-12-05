"""Shared helpers for the measurement harness. Standard library only, so every venv can import it.

Paths come from config/environment.json (machine) and config/experiment.json (target).
Heavy artifacts (cases, StableHLO, compiled programs, dumps, ncu logs) go under artifacts/, which
git ignores.

A "side" is a read-only snapshot of one XLA build (tools/snapshot_build.py): a directory that
holds lib/xla_cuda_plugin.so, the PJRT GPU plugin with XLA's compiler and runtime. Every program
is compiled and run by its own side's plugin, loaded by the pinned stock jax/jaxlib of the "xla"
venv (references/XLA_INTEGRATION.md section 3). The side "cpu" is XLA's CPU backend; it exists
for local tests of the harness and is never a measurement side.
"""
import contextlib
import csv
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time

TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(TOOLS)
CAPPED = os.path.join(TOOLS, "capped.sh")
ART = os.path.join(REPO, "artifacts")
XLA_SIDE = os.path.join(TOOLS, "harness", "xla_side.py")
PLUGIN = os.path.join("lib", "xla_cuda_plugin.so")
# The frontend definition (references/XLA_INTEGRATION.md section 2): the jax settings every export uses,
# plus the import rules of harness/export.py. The tag names the whole definition and is part of the path
# of every exported module, so modules exported under another definition are never picked up. Change
# the tag whenever a setting or an import rule changes.
FRONTEND = {"jax_enable_x64": True, "jax_default_matmul_precision": "highest"}
FRONTEND_TAG = "x64_prec-highest_sdpa-ref"
WARMUP, CALLS = 3, 10           # references/MEASUREMENT.md section 3
REDUCED_SAMPLES = 3             # references/MEASUREMENT.md section 7: one call per process, no warm-up
REDUCED_POSITIONS = ("before_a", "between", "after_b")


def load_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path) as f:
        return json.load(f)


def env():
    e = load_json(os.path.join(REPO, "config", "environment.json"))
    if e is None:
        raise SystemExit("config/environment.json missing: copy config/environment.example.json and fill it in")
    return e


def experiment():
    return load_json(os.path.join(REPO, "config", "experiment.json"))


def warm_bytes():
    """Data size at or below which the warm protocol is also run: the target GPU's L2 size
    (references/MEASUREMENT.md section 2). 40 MiB on the A100."""
    return int(experiment()["timing"]["warm_also_when_bytes_le"])


def target_flags():
    """XLA DebugOptions that every compile gets, as name=value strings. The compile target is the
    GPU the plugin runs on; XLA has no cross-target flag for a live device (the deviceless
    hlo-opt path uses --xla_gpu_target_config_filename, references/XLA_INTEGRATION.md section 5)."""
    return list(experiment()["target"].get("xla_flags", []))


def timing_backend():
    """'ncu' (kernel time, cold and warm; the protocol of MEASUREMENT.md) or 'wall' (host wall time
    with a device sync, warm only; for machines where ncu may not profile)."""
    return env().get("timing_backend", "ncu")


def py(name):
    return env()["python_envs"][name]


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


def safe(wid):
    return wid.replace("/", "__")


def case_seed(wid):
    """Input seed of a workload: fixed by its id, so every side and round sees the same inputs."""
    return int(sha256_text(wid)[:8], 16)


def parse_wid(wid):
    fam, shape, kind = wid.split("/")
    if fam == "model":
        return fam, shape, kind
    return fam, [int(v) for v in shape.split("x")], kind


def write_json_new(path, obj):
    if os.path.exists(path):
        raise SystemExit(f"{path} exists; records are not overwritten")
    write_json_atomic(path, obj)


def write_json_atomic(path, obj, indent=1):
    """Write through a temporary file whose name no other process uses (jobs on several nodes share
    artifacts/), then rename: a reader sees the old content or the new, never a part."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.{socket.gethostname()}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=indent)
    os.replace(tmp, path)


LOCK_POLL_S = 2.0          # how often a waiting process looks at the lock
LOCK_LIVENESS_S = 30.0     # how often it asks whether the holder still exists (squeue is not polled faster)
LOCK_UNNAMED_S = 120.0     # a lock gets its holder file within milliseconds; one without it for this long is orphaned


def _me():
    return {"host": socket.gethostname(), "pid": os.getpid(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "utc": utc()}


def _holder_file(lock):
    """(path, content) of the lock's holder file, or (None, {}) while there is none."""
    try:
        names = sorted(n for n in os.listdir(lock) if n.startswith("holder.") and n.endswith(".json"))
    except FileNotFoundError:
        return None, {}
    if not names:
        return None, {}
    path = os.path.join(lock, names[0])
    try:
        with open(path) as f:
            return path, json.load(f)
    except (FileNotFoundError, ValueError):
        return None, {}


def holder_alive(h):
    """True or False when it can be told, None when it cannot: the holder's process on this node, or
    else its Slurm job."""
    if h.get("host") == socket.gethostname() and h.get("pid"):
        try:
            os.kill(int(h["pid"]), 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            pass
        return True
    if h.get("slurm_job_id"):
        try:
            p = subprocess.run(["squeue", "-h", "-j", str(h["slurm_job_id"]), "-o", "%t"], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            return None
        if p.returncode == 0:
            return bool(p.stdout.strip())
        return False if "Invalid job id" in p.stderr else None
    return None


@contextlib.contextmanager
def cache_lock(target, wait_s=7200):
    """One writer per entry of artifacts/. Jobs on several nodes share that directory, and two of them
    can reach the same entry at the same moment; their files would then mix, and two autotuned
    compiles of one module need not even agree (references/MEASUREMENT.md section 9). The lock is the
    directory `<target>.lock` (mkdir is atomic on the work file system, whose flock is node-local),
    and it holds a file that names its holder. A caller looks for the finished entry again once it
    has the lock, and treats an entry without its final record as unfinished.

    A lock whose holder is gone (its process on this node, or else its Slurm job) is taken over. A
    lock whose holder cannot be checked is never taken over: the caller waits up to wait_s and then
    stops, naming the lock. A lock that names no holder at all (its process died in the instant after
    creating it) stops the caller after LOCK_UNNAMED_S; it is not taken over either."""
    lock = os.path.abspath(target).rstrip(os.sep) + ".lock"
    os.makedirs(os.path.dirname(lock), exist_ok=True)
    me = _me()
    mine = os.path.join(lock, f"holder.{me['host']}.{me['pid']}.json")
    t0, asked, told, unnamed_since = time.time(), 0.0, False, None
    while True:
        try:
            os.mkdir(lock)
            break
        except FileExistsError:
            pass
        hp, h = _holder_file(lock)
        unnamed_since = None if hp or not os.path.isdir(lock) else (unnamed_since or time.time())
        if unnamed_since and time.time() - unnamed_since > LOCK_UNNAMED_S:
            raise SystemExit(f"{lock} has named no holder for more than {LOCK_UNNAMED_S:.0f} s: its process died while taking "
                             "it; if no job of yours is running, remove the directory")
        if hp and not told:
            told = True
            print(json.dumps({"waiting_for": lock, "holder": h}), file=sys.stderr, flush=True)
        if hp and time.time() - asked >= LOCK_LIVENESS_S:
            asked = time.time()
            if holder_alive(h) is False:
                # Renaming the dead holder's own file is the take-over: it is atomic, and it cannot hit the
                # file of a process that took the lock over in the meantime, whose name differs.
                try:
                    os.rename(hp, mine + ".taking")
                except FileNotFoundError:
                    continue
                os.remove(mine + ".taking")
                break
        if time.time() - t0 > wait_s:
            raise SystemExit(f"{lock} has been held for more than {wait_s} s by {h or 'an unnamed holder'}, and the holder "
                             "cannot be shown to be gone; if no job of yours is running, remove the directory")
        time.sleep(LOCK_POLL_S)
    try:
        write_json_atomic(mine, me)
        yield
    finally:
        shutil.rmtree(lock, ignore_errors=True)


def once(path, make):
    """The record at `path`; when there is none, make() is run by one process and must write it.
    Other processes that want the same record wait and read it."""
    rec = load_json(path)
    if rec is not None:
        return rec
    with cache_lock(path):
        rec = load_json(path)
        return rec if rec is not None else make()


def drop_file_cache(paths):
    """Ask the kernel to drop these files from the page cache, once their data is on disk.

    A step that writes or reads gigabytes of case files (the weights of a model) leaves them cached for
    the rest of the job. On the cluster's work file system that cache does not go away by itself, and
    the memory precheck of the next capped step (MemAvailable >= cap + 8 GiB) then refuses for as long
    as the job runs: the model-suite selection stopped that way on 2026-11-25 (S0 ledger). This is a
    hint to the kernel, not a correctness step: where it is not available (macOS) or fails, nothing
    happens. Returns the number of files it was applied to."""
    if not hasattr(os, "posix_fadvise"):
        return 0
    n = 0
    for p in paths:
        try:
            fd = os.open(p, os.O_RDONLY)
        except OSError:
            continue
        try:
            os.fsync(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            n += 1
        except OSError:
            pass
        finally:
            os.close(fd)
    return n


def append_jsonl(path, rec):
    rec = dict(utc=utc(), **rec)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
    return rec


def cap_value(cap):
    """A cap class ("build" or "other") as the size in config/environment.json memory_caps; a size
    such as 16G is passed through."""
    if re.fullmatch(r"[1-9][0-9]{0,2}G", cap):
        return cap
    caps = env().get("memory_caps", {})
    if cap not in caps:
        raise SystemExit(f"memory cap class {cap!r} is not in config/environment.json memory_caps")
    return caps[cap]


def capped(cap, log, cmd, env_vars=None, timeout=None):
    """Run cmd as one capped step (tools/capped.sh). cap is a class, "build" or "other".
    Returns rc, mem_peak_bytes, wall_s, precheck_failed."""
    os.makedirs(os.path.dirname(os.path.abspath(log)), exist_ok=True)
    cap = cap_value(cap)
    full = [CAPPED, cap, log, "--"]
    if timeout:
        full += ["timeout", "-s", "TERM", "-k", "30", str(int(timeout))]
    p = subprocess.run(full + [str(c) for c in cmd], capture_output=True, text=True, env=env_vars)
    line = (p.stdout.strip().splitlines() or [""])[-1]
    m = dict(re.findall(r"(\w+)=(\S+)", line))
    return dict(rc=p.returncode, cap=cap, log=log,
                mem_peak_bytes=int(m["mem_peak_bytes"]) if m.get("mem_peak_bytes", "").isdigit() else None,
                wall_s=float(m["wall_s"]) if "wall_s" in m else None,
                precheck_failed="precheck_failed" in line,
                timed_out=bool(timeout) and p.returncode in (124, 137))


# ---------------- sides ----------------
def is_cpu_side(side):
    return os.path.basename(str(side).rstrip("/")) == "cpu" and not os.path.exists(os.path.join(str(side), PLUGIN))


def side_plugin(side):
    """Path of a side's PJRT GPU plugin, or None for the cpu test side."""
    if is_cpu_side(side):
        return None
    p = os.path.join(side, PLUGIN)
    if not os.path.exists(p):
        raise SystemExit(f"{side}: no {PLUGIN}; a side is a snapshot made by tools/snapshot_build.py")
    return p


def side_env(side):
    """Environment of every process that compiles or runs with a side. XLA_FLAGS is cleared: flags
    reach XLA only through the recorded compile options, never through the caller's shell."""
    e = dict(os.environ)
    e.pop("XLA_FLAGS", None)
    e["TF_CPP_MIN_LOG_LEVEL"] = e.get("TF_CPP_MIN_LOG_LEVEL", "1")
    if is_cpu_side(side):
        e["JAX_PLATFORMS"] = "cpu"
    else:
        e["JAX_PLATFORMS"] = "cuda"
        e["XLA_SIDE_PLUGIN"] = side_plugin(side)
    return e


def side_cmd(side, *args):
    """Command line of tools/harness/xla_side.py in the xla venv, isolated (-I)."""
    return [py("xla"), "-I", XLA_SIDE] + [str(a) for a in args]


def side_tool(side, name):
    """An inspection binary of a snapshot (bin/hlo-opt, bin/hlo_runner_main, ...), or None."""
    p = os.path.join(side, "bin", name)
    return p if os.path.exists(p) else None


NCU_CLOCK_MODES = ("none", "base")


def ncu_clock():
    """ncu --clock-control of every timing run (config/experiment.json -> timing.ncu_clock_control):
    'base' lets ncu lock the GPU's clocks to the base frequency; 'none' leaves them to the driver.
    One value for the whole experiment: on the A100 the clock sets the kernel time, so times taken
    under different values are not comparable (references/MEASUREMENT.md section 11). There is no
    default: a config without the key is an error, not a silent choice."""
    v = experiment()["timing"].get("ncu_clock_control")
    if v not in NCU_CLOCK_MODES:
        raise SystemExit(f"config/experiment.json timing.ncu_clock_control must be one of {NCU_CLOCK_MODES}, not {v!r}")
    return v


def ncu_cmd(mode, csv_log, extra=()):
    """mode 'cold': --cache-control all; 'warm': --cache-control none (references/MEASUREMENT.md section 1)."""
    cc = {"cold": "all", "warm": "none"}[mode]
    return [env()["ncu"], "--cache-control", cc, "--clock-control", ncu_clock(), "--metrics", "gpu__time_duration.sum",
            "--csv", "--log-file", csv_log] + list(extra)


_UNIT = {"nsecond": 1e-3, "ns": 1e-3, "usecond": 1.0, "us": 1.0, "msecond": 1e3, "ms": 1e3, "second": 1e6, "s": 1e6}


def parse_ncu(csv_log):
    """Rows of {kernel, us}, one per profiled launch, in launch order."""
    out = []
    if not os.path.exists(csv_log):
        return out
    with open(csv_log, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    hdr = next((r for r in rows if "Metric Name" in r and "Kernel Name" in r), None)
    if hdr is None:
        return out
    i_k, i_n, i_u, i_v = hdr.index("Kernel Name"), hdr.index("Metric Name"), hdr.index("Metric Unit"), hdr.index("Metric Value")
    for r in rows:
        if r is hdr or len(r) <= i_v or r[i_n] != "gpu__time_duration.sum":
            continue
        out.append(dict(kernel=r[i_k], us=float(r[i_v].replace(",", "")) * _UNIT[r[i_u]]))
    return out


def median(xs):
    s = sorted(xs)
    n = len(s)
    return None if n == 0 else (s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2]))


def gpu_idle(max_wait_s=120):
    """Wait until GPU utilization is <= 10%. Returns the samples seen (recorded with each timing run)."""
    hist = []
    t0 = time.time()
    while True:
        try:
            p = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True)
            util, mem = (int(v) for v in p.stdout.strip().splitlines()[0].split(","))
        except (ValueError, IndexError, OSError):
            util, mem = -1, -1  # no nvidia-smi (cpu test side): nothing to wait for
        hist.append((util, mem))
        if 0 <= util <= 10 or util < 0 or time.time() - t0 > max_wait_s:
            return hist
        time.sleep(15)
