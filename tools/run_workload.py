#!/usr/bin/env python3
"""Compile, check and time one workload on up to three compiler sides (references/MEASUREMENT.md).

Usage:
  run_workload.py WID --side v1=SNAPSHOT [--side vr=SNAPSHOT] [--side cand=SNAPSHOT] --out DIR
                  [--steps check,count,time] [--remeasure] [--dispatches] [--fresh-autotune] [--aa]
                  [--compile-timeout S] [--run-timeout S] [--time-max-run-s S]
  run_workload.py WID --side v1=SNAPSHOT --side exp=SNAPSHOT ["--exp-flags=FLAGS"] [--exp-input FILE] --out DIR

A side is a read-only snapshot of one XLA build (tools/snapshot_build.py); its
lib/xla_cuda_plugin.so holds XLA's compiler and its runtime, so each program is compiled and run
by its own side. Sides are any subset of v1, vr, cand; the S0 baseline uses v1 only. ABBA order:
half a = v1, vr, cand; half b = the reverse.

Experiment side (triage knobs and discriminating experiments, never a gate side): "exp" compiles
with the target flags plus --exp-flags, a space-separated list of XLA DebugOptions as NAME=VALUE
(for example xla_gpu_autotune_level=0, or xla_gpu_override_triton_configs_file=FILE), from
--exp-input instead of the exported StableHLO when given (for example a hand-edited module). Its
program is checked against the same float64 oracle and timed in the same ABBA runs. "exp" cannot
be combined with "cand", so experiment runs never reach gate_collect.py. Flags and the bytes of
every file a flag or --exp-input names are part of the compile key. Write experiment runs under
rounds/rNN/inspect/.

WID is <family>/<d0>x<d1>.../<kind> (tools/ledger.py workload_id), or model/<name>/<tag> for a
model prepared by tools/models.py.

Steps:
  1. case    inputs and float64 oracle (harness/make_case.py, main venv); kernel workloads only
  2. export  torch -> StableHLO (harness/export.py, xla venv, CPU); kernel workloads only
  3. compile per side, once: harness/xla_side.py compile writes the serialized executable m.xla,
             XLA's optimized HLO, its dumps (PTX) and the autotune cache of that compile. Always
             done; "--steps compile" stops here
  4. check   per side: load m.xla, one call, then harness/check.py against the oracle
  5. count   kernels per call from 1x and 2x ncu runs (step "count"; also done by "time")
  6. time    (not for kind "scaled", which is correctness only), when at least one side passed its
             check. A side that failed is recorded as untimed with its reason. Per passing program,
             by its check-run wall:
             - <= --time-max-run-s (default 60 s): ABBA, cold always; warm when a side launches > 1
               kernel per call or the minimal data bytes are <= the L2 size (MEASUREMENT.md 1-3);
             - longer: the reduced protocol, cold only, 3 samples of one call each in fresh processes
               with no warm-up and no kernel count (MEASUREMENT.md section 7);
             - run limit hit: no time, a lower bound instead (MEASUREMENT.md section 8).

Autotuning (MEASUREMENT.md section 9). XLA times candidate kernels while it compiles, so two
compiles of one module can pick different kernels. Each compile therefore happens once and is
loaded from m.xla afterwards. By default a later side's compile starts from the autotune cache of
the side before it (v1 -> vr -> cand), so instructions that XLA fingerprints as identical keep the
earlier decision and unchanged code stays byte-identical. --fresh-autotune gives every side an
empty cache; a candidate that changes what the autotuner considers must be run that way.
--compile-repeat N (N >= 2, with --fresh-autotune) makes the N-th independent compile of each side:
the repeat number is part of the compile key, so the compile cache cannot hand back the first one.
This is the second pair of fresh compiles of MEASUREMENT.md section 9 rule 5; without the option
the keys are those of every earlier record.

Content-addressed caches under artifacts/ (shared by all rounds; a result is reused only for
byte-identical inputs): cases/, mlir/, compile/<key>/, checks/<wid>/, counts/<wid>/.
Sides whose programs are identical (same optimized HLO and generated kernels) are timed once; the
same samples are recorded under each of them, and the alias is written into the timing record.

A/A test (--aa, MEASUREMENT.md section 11): the sides must have identical programs, and each is
timed in its own processes anyway, so every ratio of the record is pure measurement noise.
tools/noise_floor.py summarizes such records. They go to DIR/aa/, which no gate tool reads; use an
--out directory of its own.

Writes, never overwriting:
  DIR/<wid>/run.json, DIR/<wid>/identity.json, DIR/<wid>/timing_raw.jsonl
  DIR/timing/<wid>__<mode>.json  (DIR/remeasure/ with --remeasure, DIR/aa/ with --aa): evaluate_gate.py records
Every heavy step runs through tools/capped.sh (cap class "other"), one at a time.
"""
import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import common as C  # noqa: E402

SIDE_ORDER = ("v1", "vr", "cand", "exp")
HARNESS = os.path.join(C.TOOLS, "harness")


# ---------------- hashing ----------------
def bin_hash(path):
    """sha256 of a binary, cached by (path, size, mtime)."""
    cache_p = os.path.join(C.ART, "binhash.json")
    cache = C.load_json(cache_p, {})
    st = os.stat(path)
    key = f"{os.path.abspath(path)}|{st.st_size}|{int(st.st_mtime)}"
    if key in cache:
        return cache[key]
    h = C.sha256_file(path)
    with C.cache_lock(cache_p):                 # another job may have added its own entry meanwhile
        cache = C.load_json(cache_p, {})
        cache[key] = h
        C.write_json_atomic(cache_p, cache, indent=0)
    return h


def compiler_hash(side):
    """Identity of a side's compiler and runtime: the sha256 of its PJRT plugin. The cpu test side
    is identified by the jaxlib of the xla venv."""
    plugin = C.side_plugin(side)
    if plugin is None:
        return C.sha256_text("cpu|" + C.py("xla"))
    return bin_hash(plugin)


def _split_ptx(name, text, out):
    ents = re.split(r"(?m)^(?=(?:\.visible\s+)?\.entry\s)", text)
    head, n = ents[0], 0
    for e in ents[1:]:
        m = re.match(r"(?:\.visible\s+)?\.entry\s+([\w$.]+)", e)
        out[f"ptx::{m.group(1) if m else f'{name}#{n}'}"] = C.sha256_text(head + "\n" + e)
        n += 1
    return n


def _hlo_units(hlo):
    """{computation name: text} of an optimized HLO module, the entry computation included. Every
    fusion is one computation and compiles to one kernel; the entry computation lists the fusion
    calls and the library calls (cuBLAS, cuDNN) with their backend_config, the autotuned choice."""
    units, cur, name = {}, [], None
    for ln in hlo.splitlines():
        m = re.match(r"^(ENTRY\s+)?%?([\w.\-]+)\s*\(.*\{\s*$", ln)
        if m and name is None:
            name, cur = ("ENTRY" if m.group(1) else m.group(2)), [ln]
        elif name is not None:
            cur.append(ln)
            if ln.strip() == "}":
                units[name] = "\n".join(cur)
                name = None
    return units


_META = re.compile(r",?\s*metadata=\{[^{}]*\}")


def executables(program_dir):
    """Per-kernel sha256 of what one compile generated (MERGE_GATE section 5):
       hlo::<computation>  every computation of the optimized HLO, source metadata removed;
       ptx::<entry>        every kernel entry of the PTX that XLA dumped (the module header is
                           hashed into every entry).
    Library calls have no PTX; they are covered by the entry computation's text."""
    out = {}
    hp = os.path.join(program_dir, "optimized_hlo.txt")
    if os.path.exists(hp):
        with open(hp, errors="replace") as f:
            hlo = f.read()
        for name, text in _hlo_units(_META.sub("", hlo)).items():
            out[f"hlo::{name}"] = C.sha256_text(text)
    dump = os.path.join(program_dir, "dump")
    if os.path.isdir(dump):
        for fn in sorted(os.listdir(dump)):
            p = os.path.join(dump, fn)
            if not os.path.isfile(p) or not fn.endswith(".ptx"):
                continue
            with open(p, errors="replace") as f:
                text = f.read()
            if _split_ptx(fn, text, out) == 0:
                out[f"ptx::{fn}"] = C.sha256_text(text)
    return out


def program_hash(ex):
    """One hash for the whole generated program: what "identical" means between sides."""
    return C.sha256_text(json.dumps(sorted(ex.items()))) if ex else None


# ---------------- steps ----------------
def prepare(wid):
    """Return (case_dir, mlir) for a workload, creating them once."""
    fam, shape, kind = C.parse_wid(wid)
    if fam == "model":
        d = os.path.join(C.ART, "models", C.FRONTEND_TAG, shape, kind)
        if not os.path.exists(os.path.join(d, "case.json")) or not os.path.exists(os.path.join(d, "w.mlir")):
            raise SystemExit(f"{wid}: not prepared; run tools/models.py prepare first")
        return d, os.path.join(d, "w.mlir")
    stag = "x".join(map(str, shape))
    d = os.path.join(C.ART, "cases", C.safe(wid))
    # Both are made once and shared by every job (C.cache_lock): the second process waits and finds them.
    if not os.path.exists(os.path.join(d, "case.json")):
        with C.cache_lock(d):
            if not os.path.exists(os.path.join(d, "case.json")):
                r = C.capped("other", d + ".make.log", [C.py("main"), "-I", os.path.join(HARNESS, "make_case.py"), fam, kind,
                                                        str(C.case_seed(wid)), d] + [str(v) for v in shape])
                if r["rc"] != 0:
                    raise SystemExit(f"{wid}: make_case failed rc={r['rc']} (log {r['log']})")
    mdir = os.path.join(C.ART, "mlir", C.FRONTEND_TAG, fam, stag)
    mlir = os.path.join(mdir, "w.mlir")
    if not os.path.exists(mlir):
        with C.cache_lock(mlir):
            if not os.path.exists(mlir):
                r = C.capped("other", os.path.join(mdir, "export.log"), [C.py("xla"), "-I", os.path.join(HARNESS, "export.py"),
                                                                     fam, mlir] + [str(v) for v in shape],
                             env_vars=dict(os.environ, JAX_PLATFORMS="cpu"))
                if r["rc"] != 0:
                    raise SystemExit(f"{wid}: export failed rc={r['rc']} (log {r['log']})")
    return d, mlir


def flag_files(flags):
    """sha256 of every existing file named by a flag value (NAME=FILE)."""
    out = {}
    for f in flags:
        v = f.split("=", 1)[1] if "=" in f else f
        if os.path.isfile(v):
            out[v] = C.sha256_file(v)
    return out


def compile_side(side, mlir, timeout, extra=(), seed=None, repeat=1):
    """Compile once per (compiler, module, flags, autotune seed). `seed` is the meta of the side
    compiled just before, whose autotune cache this compile starts from, or None."""
    flags = C.target_flags() + list(extra)
    bad = [f for f in flags if "=" not in f]
    if bad:
        raise SystemExit(f"XLA flags are NAME=VALUE (DebugOptions fields of xla/xla.proto): {bad}")
    kd = {"compiler": compiler_hash(side), "mlir": C.sha256_file(mlir), "flags": flags,
          "autotune_seed": seed["key"] if seed else None}
    if seed:
        # How the seed is copied is part of a seeded compile's key. Until 2026-11-25 only the top-level
        # files were copied, which seeded nothing on the GPU (XLA keeps its entries one directory
        # down); compiles cached from then must not be taken for seeded ones.
        kd["seed_copy"] = "tree"
    if extra:
        kd["flag_files"] = flag_files(extra)
    if repeat > 1:
        # an independent repeat compile (MEASUREMENT.md section 9 rule 5); absent for repeat 1, so
        # the keys of all earlier compiles are unchanged
        kd["repeat"] = repeat
    key = C.sha256_text(json.dumps(kd))
    d = os.path.join(C.ART, "compile", key[:32])
    # One compile per key, whatever number of jobs ask for it: a second autotuned compile need not
    # produce the same program (references/MEASUREMENT.md section 9).
    return C.once(os.path.join(d, "meta.json"), lambda: _compile(d, key, side, mlir, flags, seed, timeout))


def _compile(d, key, side, mlir, flags, seed, timeout):
    os.makedirs(d, exist_ok=True)
    prog = os.path.join(d, "program")
    if os.path.exists(prog):
        # No meta.json, so an earlier compile into this directory never finished (its job was killed).
        # Its dumps must not be hashed into this program's identity.
        shutil.rmtree(prog)
        print(json.dumps({"unfinished_compile_removed": prog}), file=sys.stderr, flush=True)
    cmd = C.side_cmd(side, "compile", mlir, prog) + [a for f in flags for a in ("--flag", f)]
    if seed and seed.get("program"):
        cmd += ["--seed-autotune", os.path.join(seed["program"], "autotune")]
    r = C.capped("other", os.path.join(d, "compile.log"), cmd, env_vars=C.side_env(side), timeout=timeout)
    if r["precheck_failed"]:
        raise SystemExit(f"capped precheck failed for compile ({r['log']}); nothing recorded, retry later")
    cj = C.load_json(os.path.join(prog, "compile.json"), {})
    xla = os.path.join(prog, "m.xla")
    ok = r["rc"] == 0 and bool(cj.get("ok")) and os.path.exists(xla)
    ex = executables(prog) if ok else {}
    meta = {"key": key, "side": side, "compiler_sha256": compiler_hash(side), "mlir": mlir, "cmd": cmd, "rc": r["rc"],
            "timed_out": r["timed_out"], "wall_s": r["wall_s"], "mem_peak_bytes": r["mem_peak_bytes"], "log": r["log"],
            "program": prog if ok else None, "xla_sha256": C.sha256_file(xla) if ok else None,
            "program_sha256": program_hash(ex), "executables": ex, "flags": flags,
            "autotune_seed": seed["key"] if seed else None, "compile_error": cj.get("error"),
            "autotune": {k: cj.get(k) for k in ("autotune_seeded_files", "autotune_cache_files", "autotune_tuned_here",
                                                "autotune_kept_entries")},
            "xla_compile_wall_s": cj.get("compile_wall_s"), "platform_version": cj.get("platform_version")}
    C.write_json_new(os.path.join(d, "meta.json"), meta)
    return meta


class GpuPeak(threading.Thread):
    """Polls nvidia-smi memory.used while a run is active; records the peak above the start value (MiB).
    The value is the memory the run's process held on the device, so it is the program's need only when
    the process does not reserve memory ahead of use (check_env)."""

    def __init__(self):
        super().__init__(daemon=True)
        self.stop, self.base, self.peak = threading.Event(), None, 0

    def read(self):
        try:
            p = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True)
            return int(p.stdout.strip().splitlines()[0])
        except (ValueError, IndexError, OSError):
            return None

    def run(self):
        self.base = self.read()
        while not self.stop.is_set():
            v = self.read()
            if v is not None and self.base is not None:
                self.peak = max(self.peak, v - self.base)
            time.sleep(0.25)


def check_side(wid, case_dir, meta, timeout):
    p = os.path.join(C.ART, "checks", C.safe(wid), f"{meta['xla_sha256'][:32]}_{meta['compiler_sha256'][:12]}.json")
    return C.once(p, lambda: _check(p, wid, case_dir, meta, timeout))


def _check(p, wid, case_dir, meta, timeout):
    with open(os.path.join(case_dir, "case.json")) as f:
        case = json.load(f)
    d = os.path.dirname(p)
    os.makedirs(d, exist_ok=True)
    prefix = os.path.join(d, f"{meta['xla_sha256'][:16]}_out")
    outs = [f"{prefix}{i}.bin" for i in range(len(case["outputs"]))]
    cmd = C.side_cmd(meta["side"], "run", meta["program"], case_dir, prefix)
    log = p[:-5] + ".run.log"
    poll = GpuPeak()
    poll.start()
    r = C.capped("other", log, cmd, env_vars=check_env(meta), timeout=timeout)
    poll.stop.set()
    poll.join()
    if r["precheck_failed"]:
        raise SystemExit(f"capped precheck failed for run ({log}); nothing recorded, retry later")
    if r["timed_out"]:
        chk = {"passed": False, "error": f"run wall-time limit {timeout} s reached", "needs_evidence": True}
    elif r["rc"] != 0:
        chk = {"passed": False, "error": f"xla_side.py run rc={r['rc']} (log {log})"}
    else:
        clog = p[:-5] + ".check.log"
        r2 = C.capped("other", clog, [C.py("main"), "-I", os.path.join(HARNESS, "check.py"), case_dir] + outs)
        try:
            with open(clog) as f:
                lines = [ln for ln in f.read().splitlines() if ln.startswith("{")]
            chk = json.loads(lines[-1])
        except (ValueError, IndexError):
            chk = {"passed": False, "error": f"check.py failed rc={r2['rc']} (log {clog})"}
    for o in outs:
        if os.path.exists(o):
            os.remove(o)
    rec = {"wid": wid, "xla_sha256": meta["xla_sha256"], "compiler_sha256": meta["compiler_sha256"], "cmd": cmd, "rc": r["rc"],
           "timed_out": r["timed_out"], "run_wall_s": r["wall_s"], "mem_peak_bytes": r["mem_peak_bytes"],
           "device_peak_mib": poll.peak, "device_peak_preallocation": PREALLOCATION_OFF.get(meta.get("env") is None),
           "log": log, "check": chk, "passed": bool(chk.get("passed"))}
    C.write_json_new(p, rec)
    return rec


def compare(c, r_):
    """Identity of the candidate's program against a reference side (MERGE_GATE section 5).

    A side whose compile failed has no program. When both sides fail to compile, no code was
    generated on either side, so the workload is unchanged (it cannot count toward M3 reach)."""
    both_failed = c["program_sha256"] is None and r_["program_sha256"] is None
    same = c["program_sha256"] is not None and c["program_sha256"] == r_["program_sha256"]
    return {"program_identical": same, "both_failed_compile": both_failed,
            "executables_identical": bool(c["executables"]) and c["executables"] == r_["executables"],
            "changed": not (same or both_failed),
            "changed_dispatches": sorted(k for k in set(c["executables"]) | set(r_["executables"])
                                         if c["executables"].get(k) != r_["executables"].get(k))}


def bench_cmd(meta, case_dir, iters, wall_json=None):
    """The process that loads one program and calls it `iters` times. An XLA side runs
    harness/xla_side.py; a reference or expert side of tools/pair.py brings its own command
    (meta["bench_argv"], harness/ref_side.py), with the same --iters and --wall-json interface."""
    if meta.get("bench_argv"):
        cmd = [str(a) for a in meta["bench_argv"]] + ["--iters", str(iters)]
    else:
        cmd = C.side_cmd(meta["side"], "bench", meta["program"], case_dir, "--iters", iters)
    return cmd + (["--wall-json", wall_json] if wall_json else [])


def env_of(meta):
    """Environment of a side's processes: the XLA side's plugin selection, or a reference side's own."""
    return meta["env"] if meta.get("env") is not None else C.side_env(meta["side"])


# What a check record says about its device_peak_mib (key: is the side an XLA side?).
PREALLOCATION_OFF = {True: "off (XLA_PYTHON_CLIENT_PREALLOCATE=false): the peak is what the program needed",
                     False: "the reference side's own allocator: the peak includes whatever it caches"}


def check_env(meta):
    """Environment of a check run. For an XLA side the client's GPU memory preallocation is switched off.
    By default jax reserves three quarters of the device's memory when its backend starts, so nvidia-smi
    showed about 30.8 GiB on the 40 GiB A100 for every program, whatever it needed, and the model
    suite's E4 check (device <= 8 GiB, references/MODEL_SUITE.md section 2), which reads device_peak_mib,
    refused every model (harness_fix of 2026-11-25 in versions/ledger.jsonl). The allocator then grows
    in steps, so the value is an upper bound of the need, never below it. A check run is one call whose
    output goes to the oracle; its time is not a measurement, and timing runs keep the default."""
    e = dict(env_of(meta))
    if meta.get("env") is None:
        e["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    return e


def count_side(wid, case_dir, meta):
    """Kernels per call (k) and setup launches, from one run with 1 call and one with 2 calls."""
    p = os.path.join(C.ART, "counts", C.safe(wid), f"{meta['xla_sha256'][:32]}_{meta['compiler_sha256'][:12]}.json")
    return C.once(p, lambda: _count(p, wid, case_dir, meta))


def _count(p, wid, case_dir, meta):
    if C.timing_backend() == "wall":  # no profiler: the number of launches is not observable
        rec = {"wid": wid, "xla_sha256": meta["xla_sha256"], "ok": True, "k": None, "setup": None, "backend": "wall"}
        C.write_json_new(p, rec)
        return rec
    L = {}
    for n in (1, 2):
        csvf = p[:-5] + f"_{n}x.csv"
        if os.path.exists(csvf):
            os.remove(csvf)
        r = C.capped("other", p[:-5] + f"_{n}x.log", C.ncu_cmd("cold", csvf) + bench_cmd(meta, case_dir, n),
                     env_vars=env_of(meta))
        if r["precheck_failed"]:
            raise SystemExit("capped precheck failed for kernel count; nothing recorded, retry later")
        L[n] = len(C.parse_ncu(csvf)) if r["rc"] == 0 else None
    ok = L[1] is not None and L[2] is not None and L[2] - L[1] >= 1 and 2 * L[1] - L[2] >= 0
    rec = {"wid": wid, "xla_sha256": meta["xla_sha256"], "compiler_sha256": meta["compiler_sha256"], "launches_1x": L[1],
           "launches_2x": L[2], "ok": ok, "k": L[2] - L[1] if ok else None, "setup": 2 * L[1] - L[2] if ok else None,
           "backend": "ncu"}
    C.write_json_new(p, rec)
    return rec


def time_program(case_dir, meta, k, setup, mode, logbase):
    gpu = C.gpu_idle()
    if C.timing_backend() == "wall":
        wj = logbase + ".wall.json"
        r = C.capped("other", logbase + ".log", bench_cmd(meta, case_dir, C.WARMUP + C.CALLS, wj), env_vars=env_of(meta))
        if r["precheck_failed"]:
            raise SystemExit("capped precheck failed for timing; nothing recorded, retry later")
        walls = (C.load_json(wj, {}) or {}).get("per_call_wall_us", [])[C.WARMUP:]
        ok = r["rc"] == 0 and len(walls) == C.CALLS
        return {"ok": ok, "rc": r["rc"], "n_rows": len(walls), "per_call_us": walls if ok else [], "per_kernel_us": [{} for _ in walls],
                "gpu_before": gpu, "csv": wj, "cmd": bench_cmd(meta, case_dir, C.WARMUP + C.CALLS, wj),
                "mem_peak_bytes": r["mem_peak_bytes"], "backend": "wall"}
    csvf = logbase + ".csv"
    extra = ["--launch-skip", str(setup + C.WARMUP * k), "--launch-count", str(C.CALLS * k)]
    cmd = C.ncu_cmd(mode, csvf, extra) + bench_cmd(meta, case_dir, C.WARMUP + C.CALLS)
    r = C.capped("other", logbase + ".log", cmd, env_vars=env_of(meta))
    if r["precheck_failed"]:
        raise SystemExit("capped precheck failed for timing; nothing recorded, retry later")
    rows = C.parse_ncu(csvf) if r["rc"] == 0 else []
    ok = len(rows) == C.CALLS * k
    per_call, per_kernel = [], []
    if ok:
        for i in range(C.CALLS):
            call = rows[i * k:(i + 1) * k]
            per_call.append(sum(x["us"] for x in call))
            d = {}
            for x in call:
                d[x["kernel"]] = d.get(x["kernel"], 0.0) + x["us"]
            per_kernel.append(d)
    return {"ok": ok, "rc": r["rc"], "n_rows": len(rows), "per_call_us": per_call, "per_kernel_us": per_kernel,
            "gpu_before": gpu, "csv": csvf, "cmd": cmd, "mem_peak_bytes": r["mem_peak_bytes"], "backend": "ncu"}


def time_once(case_dir, meta, logbase):
    """One sample of the reduced protocol (MEASUREMENT.md section 7): a fresh process, no warm-up, one
    call, every launch profiled cold. The sample is the sum of all its kernels, setup launches
    included, so no kernel count is needed."""
    gpu = C.gpu_idle()
    if C.timing_backend() == "wall":
        wj = logbase + ".wall.json"
        r = C.capped("other", logbase + ".log", bench_cmd(meta, case_dir, 1, wj), env_vars=env_of(meta))
        if r["precheck_failed"]:
            raise SystemExit("capped precheck failed for timing; nothing recorded, retry later")
        walls = (C.load_json(wj, {}) or {}).get("per_call_wall_us", [])
        return {"ok": r["rc"] == 0 and len(walls) == 1, "rc": r["rc"], "n_rows": len(walls), "us": sum(walls), "per_kernel_us": {},
                "gpu_before": gpu, "csv": wj, "cmd": bench_cmd(meta, case_dir, 1, wj), "mem_peak_bytes": r["mem_peak_bytes"],
                "wall_s": r["wall_s"], "backend": "wall"}
    csvf = logbase + ".csv"
    cmd = C.ncu_cmd("cold", csvf) + bench_cmd(meta, case_dir, 1)
    r = C.capped("other", logbase + ".log", cmd, env_vars=env_of(meta))
    if r["precheck_failed"]:
        raise SystemExit("capped precheck failed for timing; nothing recorded, retry later")
    rows = C.parse_ncu(csvf) if r["rc"] == 0 else []
    per_kernel = {}
    for x in rows:
        per_kernel[x["kernel"]] = per_kernel.get(x["kernel"], 0.0) + x["us"]
    return {"ok": r["rc"] == 0 and len(rows) > 0, "rc": r["rc"], "n_rows": len(rows), "us": sum(x["us"] for x in rows),
            "per_kernel_us": per_kernel, "gpu_before": gpu, "csv": csvf, "cmd": cmd, "mem_peak_bytes": r["mem_peak_bytes"],
            "wall_s": r["wall_s"], "backend": "ncu"}


# HP-7 (IREE run): ncu's kernel duration wraps for a kernel longer than about 1099.5 s (consistent with a
# 2^40 ns counter), so each reduced sample's kernel sum is compared with its process wall (MEASUREMENT.md 7).
WALL_CHECK_MIN_S, WALL_CHECK_FRAC = 30.0, 0.10


def wall_check(samples):
    """Per reduced sample: process wall, and wall minus kernel sum (s). wall_mismatch is true when a gap
    exceeds max(WALL_CHECK_MIN_S, WALL_CHECK_FRAC * wall): the kernel sum then misses time the process
    spent, and the decision must discuss the record (MEASUREMENT.md section 7). Recorded, never corrected."""
    gaps = [round(t["wall_s"] - t["us"] / 1e6, 3) for t in samples]
    flag = any(g > max(WALL_CHECK_MIN_S, WALL_CHECK_FRAC * t["wall_s"]) for g, t in zip(gaps, samples))
    return {"sample_wall_s": [t["wall_s"] for t in samples], "unaccounted_s": gaps, "wall_mismatch": flag}


def reduced_plan(slow, n=None):
    """Where the reduced samples go: sample j at REDUCED_POSITIONS[j % 3] (before half a, between the
    halves, after half b), with the slow programs in forward order, then reversed, then forward again."""
    n = C.REDUCED_SAMPLES if n is None else n
    plan = {pos: [] for pos in C.REDUCED_POSITIONS}
    for j in range(n):
        plan[C.REDUCED_POSITIONS[j % len(C.REDUCED_POSITIONS)]].append(list(slow) if j % 2 == 0 else list(reversed(slow)))
    return plan


def lower_bounds(chk, passed, timed_out):
    """MEASUREMENT.md section 8. A side whose check run hit the run limit has no time, only a lower bound:
    its run wall minus the longest check-run wall among the sides that passed. Each of those walls
    covers process start, loading the executable, input and output and its own kernels, so it bounds
    the timed-out side's non-kernel time from above (same harness, same inputs and outputs)."""
    over = max(chk[s]["run_wall_s"] for s in passed)
    src = [s for s in passed if chk[s]["run_wall_s"] == over]
    bounds, none = {}, {}
    for s in timed_out:
        lb_s = chk[s]["run_wall_s"] - over
        if lb_s > 0:
            bounds[s] = {"us": lb_s * 1e6, "run_wall_s": chk[s]["run_wall_s"], "overhead_bound_s": over, "overhead_from": src,
                         "rule": "check run hit the run limit: time per call >= its run wall - the longest check-run wall "
                                 "of the sides that passed (MEASUREMENT.md section 8)"}
        else:
            none[s] = f"run timeout, but no positive lower bound ({chk[s]['run_wall_s']} s - {over} s)"
    return bounds, none


def group_programs(side_programs, aa=False):
    """Programs to time, from [(side, program_sha256)] of the sides that passed their check. Sides
    whose programs are identical share one entry and are timed once. aa=True (the A/A test) gives
    every side its own entry, so identical programs are timed against each other."""
    progs = []
    for s, v in side_programs:
        hit = None if aa else next((p for p in progs if p["program_sha256"] == v), None)
        if hit is None:
            progs.append({"program_sha256": v, "key": f"{v}@{s}" if aa else v, "sides": [s]})
        else:
            hit["sides"].append(s)
    return progs


def run(a):
    sides = {}
    for s in a.side:
        name, _, build = s.partition("=")
        if name not in SIDE_ORDER or not build:
            raise SystemExit(f"bad --side {s!r}: use v1=SNAPSHOT, vr=SNAPSHOT, cand=SNAPSHOT or exp=SNAPSHOT")
        sides[name] = build if C.is_cpu_side(build) else os.path.abspath(build)
    if "exp" in sides and "cand" in sides:
        raise SystemExit("--side exp is for triage experiments and cannot be combined with --side cand")
    if (a.exp_flags or a.exp_input) and "exp" not in sides:
        raise SystemExit("--exp-flags and --exp-input need --side exp=SNAPSHOT")
    if a.compile_repeat < 1 or (a.compile_repeat > 1 and not a.fresh_autotune):
        raise SystemExit("--compile-repeat N needs N >= 1, and N > 1 needs --fresh-autotune (a seeded compile is not independent)")
    if a.aa and (len(sides) < 2 or a.remeasure or a.fresh_autotune or "exp" in sides):
        raise SystemExit("--aa needs at least two of the sides v1, vr, cand with the same compiler, "
                         "and cannot be combined with --remeasure, --fresh-autotune or --side exp")
    exp_extra = shlex.split(a.exp_flags or "")
    exp_input = os.path.abspath(a.exp_input) if a.exp_input else None
    order = [s for s in SIDE_ORDER if s in sides]
    wdir = os.path.join(a.out, C.safe(a.wid))
    run_p = os.path.join(wdir, "run.json")
    if os.path.exists(run_p) and not a.remeasure:
        print(f"{run_p} exists; nothing to do (use --remeasure for a fresh timing run)")
        return 0
    case_dir, mlir = prepare(a.wid)
    with open(os.path.join(case_dir, "case.json")) as f:
        case = json.load(f)
    backend = C.timing_backend()
    res = {"wid": a.wid, "utc_start": C.utc(), "sides": {}, "case_dir": case_dir, "mlir": mlir, "mlir_sha256": C.sha256_file(mlir),
           "target_flags": C.target_flags(), "timing_backend": backend, "fresh_autotune": bool(a.fresh_autotune)}
    prev = None
    for s in order:
        src, extra = (exp_input or mlir, exp_extra) if s == "exp" else (mlir, [])
        seed = None if (a.fresh_autotune or s == "exp") else prev
        meta = compile_side(sides[s], src, a.compile_timeout, extra, seed, a.compile_repeat)
        res["sides"][s] = {"build": sides[s], "compile_key": meta["key"], "compile_rc": meta["rc"], "compile_timed_out": meta["timed_out"],
                           "compile_wall_s": meta["wall_s"], "xla_sha256": meta["xla_sha256"], "program_sha256": meta["program_sha256"],
                           "compile_error": meta.get("compile_error"), "autotune_seed": meta.get("autotune_seed"),
                           "autotune": meta.get("autotune"), "_meta": meta}
        if s == "exp":
            res["sides"][s].update(extra_flags=extra, input=src, input_sha256=C.sha256_file(src))
        elif meta["program"]:
            prev = meta
    if "check" in a.steps:
        for s in order:
            m = res["sides"][s]["_meta"]
            res["sides"][s]["check"] = check_side(a.wid, case_dir, m, a.run_timeout) if m["program"] else \
                {"passed": False, "error": "compile failed" + (" (timeout)" if m["timed_out"] else "")}
    if "count" in a.steps:
        for s in order:
            m = res["sides"][s]["_meta"]
            if res["sides"][s].get("check", {}).get("passed"):
                res["sides"][s]["count"] = count_side(a.wid, case_dir, m)
    # identity (MERGE_GATE section 5)
    ident = {"wid": a.wid, "sides": {s: {"program_sha256": res["sides"][s]["program_sha256"], "xla_sha256": res["sides"][s]["xla_sha256"],
                                         "executables": res["sides"][s]["_meta"]["executables"]} for s in order}}
    for ref in ("vr", "v1"):
        if "cand" in sides and ref in sides:
            ident.update({f"{k}_vs_{ref}": v for k, v in compare(ident["sides"]["cand"], ident["sides"][ref]).items()})
        if "exp" in sides and ref in sides:
            ident.update({f"exp_{k}_vs_{ref}": v for k, v in compare(ident["sides"]["exp"], ident["sides"][ref]).items()})
    # timing (MEASUREMENT.md sections 1-3, 7 and 8)
    res["timing"] = {"done": False}
    chk = {s: res["sides"][s].get("check", {}) for s in order}
    passed = [s for s in order if chk[s].get("passed")]
    timed_out = [s for s in order if not chk[s].get("passed") and chk[s].get("timed_out")]
    other_failed = [s for s in order if s not in passed and s not in timed_out]
    if C.parse_wid(a.wid)[2] == "scaled":
        a.steps.discard("time")
        res["timing"]["skipped"] = "correctness-only kind (scaled adverse inputs)"
    tested = [s for s in ("cand", "exp") if s in sides]
    if "time" in a.steps and not passed:
        res["timing"]["skipped"] = "no side passed its check"
    elif "time" in a.steps and tested and tested[0] not in passed:
        res["timing"]["skipped"] = f"the {tested[0]} side failed its check (a correctness matter, M2); nothing to compare"
    elif "time" in a.steps and a.aa and (passed != order or len({res["sides"][s]["program_sha256"] for s in order}) != 1):
        res["timing"]["skipped"] = "--aa: the sides do not all pass with one identical program, so this is not an A/A test"
    elif "time" in a.steps:
        progs = group_programs([(s, res["sides"][s]["program_sha256"]) for s in passed], aa=a.aa)
        for p in progs:
            p["meta"] = res["sides"][p["sides"][0]]["_meta"]
            p["slow"] = chk[p["sides"][0]]["run_wall_s"] > a.time_max_run_s
        fast = [p for p in progs if not p["slow"]]
        slow = [p for p in progs if p["slow"]]
        for p in fast:
            p["count"] = count_side(a.wid, case_dir, p["meta"])
        bounds, unbounded = lower_bounds(chk, passed, timed_out)
        unbounded.update({s: "check failed: " + str(chk[s].get("error") or chk[s].get("check", {}).get("error") or "oracle")
                          for s in other_failed})
        if not all(p["count"]["ok"] for p in fast):
            res["timing"]["skipped"] = "kernel count failed"
        else:
            if backend == "wall":   # host wall time only: caches are never flushed, so this is the warm protocol
                modes = ["warm"]
            else:
                modes = ["cold"]
                if fast and (max(p["count"]["k"] for p in fast) > 1 or case.get("bytes_min", 0) <= C.warm_bytes()):
                    modes.append("warm")
            sub = "aa" if a.aa else "remeasure" if a.remeasure else "timing"
            tag = C.utc().replace(":", "") if a.remeasure else "t"
            raw_p = os.path.join(wdir, "timing_raw.jsonl")
            if a.aa:
                res["timing"]["aa_test"] = True
            res["timing"].update({"modes": modes, "aliases": [p["sides"] for p in progs], "records": {},
                                  "reduced": [s for p in slow for s in p["sides"]], "lower_bounds": sorted(bounds),
                                  "untimed": unbounded})
            first = modes[0]
            for mode in modes:
                out_p = os.path.join(a.out, sub, f"{C.safe(a.wid)}__{mode}.json")
                if os.path.exists(out_p):
                    res["timing"]["records"][mode] = out_p + " (existing, kept)"
                    continue
                plan = reduced_plan(slow) if mode == first else {pos: [] for pos in C.REDUCED_POSITIONS}
                got, red = {}, ({p["key"]: [] for p in slow} if mode == first else {})

                def sample(pos, seq):
                    for p in seq:
                        lb = os.path.join(wdir, f"{tag}_{mode}_reduced{len(red[p['key']]) + 1}_{'+'.join(p['sides'])}")
                        t = time_once(case_dir, p["meta"], lb)
                        t["position"] = pos
                        C.append_jsonl(raw_p, {"mode": mode, "reduced": True, "position": pos, "sides": p["sides"],
                                               **{k: v for k, v in t.items() if k != "per_kernel_us"}})
                        red[p["key"]].append(t)

                for pos, half in zip(C.REDUCED_POSITIONS, ("a", "b", None)):
                    for seq in plan[pos]:
                        sample(pos, seq)
                    if half is None:
                        continue
                    for p in (fast if half == "a" else list(reversed(fast))):
                        lb = os.path.join(wdir, f"{tag}_{mode}_{half}_{'+'.join(p['sides'])}")
                        t = time_program(case_dir, p["meta"], p["count"]["k"], p["count"]["setup"], mode, lb)
                        C.append_jsonl(raw_p, {"mode": mode, "half": half, "sides": p["sides"], "k": p["count"]["k"],
                                               **{k: v for k, v in t.items() if k != "per_kernel_us"}})
                        got[(half, p["key"])] = t
                if not all(t["ok"] for t in got.values()):
                    res["timing"]["records"][mode] = "FAILED: a timing run returned the wrong number of samples"
                    continue
                if not all(ts and all(t["ok"] for t in ts) and len({t["n_rows"] for t in ts}) == 1 for ts in red.values()):
                    res["timing"]["records"][mode] = "FAILED: a reduced sample failed or the launch count differed between samples"
                    continue
                halves = {h: {s: got[(h, p["key"])]["per_call_us"] for p in fast for s in p["sides"]} for h in ("a", "b")}
                rec = {"workload": a.wid, "mode": mode, "halves": halves, "aliases": [p["sides"] for p in progs],
                       "k": {s: p["count"]["k"] for p in fast for s in p["sides"]}, "timing_backend": backend, "utc": C.utc()}
                if backend == "ncu":
                    rec["ncu_clock_control"] = C.ncu_clock()
                if a.aa:
                    rec["aa_test"] = True
                if mode == first:
                    rec["reduced"] = {s: {"samples_us": [t["us"] for t in red[p["key"]]],
                                          "positions": [t["position"] for t in red[p["key"]]],
                                          "launches_per_sample": red[p["key"]][0]["n_rows"], "warmup_calls": 0,
                                          "check_run_wall_s": chk[s]["run_wall_s"], "protocol": "MEASUREMENT.md section 7",
                                          **wall_check(red[p["key"]]),
                                          **({"per_kernel_us": [t["per_kernel_us"] for t in red[p["key"]]]}
                                             if a.dispatches else {})}
                                      for p in slow for s in p["sides"]}
                    rec["lower_bounds"] = bounds
                    rec["untimed"] = unbounded
                else:  # the second mode (warm): fast programs only (MEASUREMENT.md section 7)
                    rec["reduced"], rec["lower_bounds"] = {}, {}
                    rec["untimed"] = {**{s: "reduced protocol: cold only" for p in slow for s in p["sides"]},
                                      **{s: "run timeout: no time" for s in timed_out},
                                      **{s: unbounded[s] for s in other_failed}}
                if a.dispatches and backend == "ncu" and fast and not slow and not timed_out and not other_failed:
                    names = set.intersection(*[set().union(*[set(d) for d in got[("a", p["key"])]["per_kernel_us"]])
                                               for p in fast])
                    rec["dispatches"] = {n: {h: {s: [d.get(n, 0.0) for d in got[(h, p["key"])]["per_kernel_us"]]
                                                 for p in fast for s in p["sides"]} for h in ("a", "b")} for n in sorted(names)}
                C.write_json_new(out_p, rec)
                res["timing"]["records"][mode] = out_p
            res["timing"]["done"] = all(not str(v).startswith("FAILED") for v in res["timing"]["records"].values())
    for s in order:
        res["sides"][s].pop("_meta")
    res["utc_end"] = C.utc()
    if a.remeasure and os.path.exists(run_p):
        C.append_jsonl(os.path.join(wdir, "remeasure.jsonl"), {"timing": res["timing"]})
    else:
        C.write_json_new(os.path.join(wdir, "identity.json"), ident)
        C.write_json_new(run_p, res)
    C.append_jsonl(a.ledger or os.path.join(a.out, "ledger.jsonl"),
                   {"kind": "run_workload", "wid": a.wid, "sides": order, "remeasure": a.remeasure,
                    "checks": {s: res["sides"][s].get("check", {}).get("passed") for s in order},
                    "changed_vs_vr": ident.get("changed_vs_vr"), "timing": res["timing"].get("records"),
                    "timing_skipped": res["timing"].get("skipped")})
    print(json.dumps({"wid": a.wid, "checks": {s: res["sides"][s].get("check", {}).get("passed") for s in order},
                      "changed_vs_vr": ident.get("changed_vs_vr"), "timing": res["timing"]}))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("wid")
    ap.add_argument("--side", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", default="check,time")
    ap.add_argument("--remeasure", action="store_true")
    ap.add_argument("--dispatches", action="store_true", help="record per-kernel samples (models)")
    ap.add_argument("--fresh-autotune", action="store_true",
                    help="every side autotunes from an empty cache (required for a candidate that changes autotuning)")
    ap.add_argument("--compile-repeat", type=int, default=1, metavar="N",
                    help="with --fresh-autotune: make the N-th independent compile of each side (rule 5 confirmation)")
    ap.add_argument("--aa", action="store_true",
                    help="A/A test: time sides with identical programs separately; records go to DIR/aa/, never to a gate")
    ap.add_argument("--exp-flags", help="extra XLA DebugOptions for the exp side, NAME=VALUE separated by spaces")
    ap.add_argument("--exp-input", help="input file for the exp side instead of the exported StableHLO")
    ap.add_argument("--ledger")
    cfg = C.experiment()["model_suite"]["eligibility"]
    ap.add_argument("--compile-timeout", type=int, default=cfg["compile_timeout_s"])
    ap.add_argument("--run-timeout", type=int, default=1800)
    ap.add_argument("--time-max-run-s", type=float, default=60.0,
                    help="longest check run timed with the full protocol; longer passing runs get the reduced protocol")
    a = ap.parse_args(argv)
    a.steps = set(a.steps.split(","))
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
