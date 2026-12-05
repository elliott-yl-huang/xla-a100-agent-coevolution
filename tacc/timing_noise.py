#!/usr/bin/env python3
"""Timing-noise probe for one GPU node (references/MEASUREMENT.md section 11). Run inside a GPU job
(tacc/timing_noise.slurm), with the xla venv's python.

  timing_noise.py SNAPSHOT OUT WID [WID ...] [--reps N] [--skip trace,spread,aa]

Each workload is compiled once with SNAPSHOT and checked against its oracle. Then, for both values of
ncu --clock-control (none: clocks free; base: ncu locks them to the base frequency):

  trace   one long timed process while nvidia-smi samples the GPU clocks: does the kernel time change
          level when the clock does?
  spread  N timed processes per value, interleaved, with the protocol's 3 warm-up and 10 timed calls:
          how far apart are the medians of identical processes, and does the time change level
          inside a process?
  aa      the real protocol with SNAPSHOT as two sides (run_workload.py --aa), summarized by
          tools/noise_floor.py: what would the gate have concluded from two identical programs?

config/experiment.json is not changed: the probe overrides timing.ncu_clock_control in its own
process only, and every record names the value it ran under. Everything is written under OUT (in
S0: versions/v1/timing_noise); no gate tool reads it. Results: OUT/timing_noise.json (rewritten after every stage; "complete" says whether the
probe reached its end), and one line per finding on stdout. If the job ends before the A/A part is
summarized, its records are still in OUT/aa_<value>/aa/: tools/noise_floor.py OUT/aa_<value>.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "tools"))
import evaluate_gate as G  # noqa: E402
import noise_floor as NF  # noqa: E402
import run_workload as RW  # noqa: E402
from harness import common as C  # noqa: E402

MODES = C.NCU_CLOCK_MODES
SMI_FIELDS = ["clocks.current.graphics", "clocks.current.sm", "clocks.current.memory", "clocks.max.graphics",
              "pstate", "power.draw", "temperature.gpu", "utilization.gpu"]
TRACE_CALLS = 150


def set_clock(mode):
    C.ncu_clock = lambda: mode   # harness/common.py ncu_cmd reads it at call time; this process only


def smi_fields():
    """The nvidia-smi fields this GPU answers with a value (a VM hides some)."""
    ok = {}
    for f in SMI_FIELDS:
        p = subprocess.run(["nvidia-smi", f"--query-gpu={f}", "--format=csv,noheader,nounits"], capture_output=True, text=True)
        v = (p.stdout.strip().splitlines() or [""])[0].strip()
        if p.returncode == 0 and v and "N/A" not in v and "Not Supported" not in v and "not a valid" not in v:
            ok[f] = v
    return ok


class Sampler:
    """nvidia-smi in loop mode, one line per period, while a timed process runs."""

    def __init__(self, fields, path, ms=100):
        self.fields, self.path, self.ms = ["timestamp"] + list(fields), path, ms

    def __enter__(self):
        self.f = open(self.path, "w")
        self.p = subprocess.Popen(["nvidia-smi", "--query-gpu=" + ",".join(self.fields), "--format=csv,noheader,nounits",
                                   "-lms", str(self.ms)], stdout=self.f, stderr=subprocess.DEVNULL)
        time.sleep(0.5)
        return self

    def __exit__(self, *exc):
        self.p.terminate()
        self.p.wait()
        self.f.close()

    def column(self, name):
        i = self.fields.index(name)
        out = []
        with open(self.path) as f:
            for ln in f:
                parts = [x.strip() for x in ln.split(",")]
                if len(parts) == len(self.fields):
                    out.append(parts[i])
        return out


def runs(values):
    """Run-length encoding: [[value, count], ...]."""
    out = []
    for v in values:
        if out and out[-1][0] == v:
            out[-1][1] += 1
        else:
            out.append([v, 1])
    return out


def min_max(strings):
    vals = []
    for x in strings:
        try:
            vals.append(float(x))
        except ValueError:
            pass
    return [min(vals), max(vals)] if vals else None


def levels(us, tol=0.12):
    """Kernel-time levels along one process: consecutive calls within `tol` of the running level
    form one level. Returns [[level median, calls], ...]."""
    out = []
    for x in us:
        if out and abs(x - G.median(out[-1])) <= tol * G.median(out[-1]):
            out[-1].append(x)
        else:
            out.append([x])
    return [[round(G.median(g), 2), len(g)] for g in out]


def trace(wid, case_dir, meta, cnt, out, fields):
    """One process of TRACE_CALLS calls per clock value, every launch profiled, the clocks sampled."""
    res = {}
    k, setup = cnt["k"], cnt["setup"]
    for mode in MODES:
        set_clock(mode)
        base = os.path.join(out, "trace", f"{C.safe(wid)}__{mode}")
        os.makedirs(os.path.dirname(base), exist_ok=True)
        C.gpu_idle()
        cmd = C.ncu_cmd("cold", base + ".csv") + RW.bench_cmd(meta, case_dir, TRACE_CALLS)
        with Sampler(fields, base + ".smi.csv") as s:
            r = C.capped("other", base + ".log", cmd, env_vars=RW.env_of(meta))
        rows = C.parse_ncu(base + ".csv") if r["rc"] == 0 else []
        rows = rows[setup:]
        per_call = [sum(x["us"] for x in rows[i * k:(i + 1) * k]) for i in range(len(rows) // k)] if k else []
        rec = {"rc": r["rc"], "calls": len(per_call), "kernel_time_levels_us": levels(per_call),
               "clock": {f: runs(s.column(f)) for f in fields if f.startswith("clocks.current") or f == "pstate"},
               "power_w_min_max": min_max(s.column("power.draw")) if "power.draw" in fields else None,
               "log": base + ".log", "smi": base + ".smi.csv"}
        if r["rc"] != 0:
            with open(base + ".log", errors="replace") as f:
                rec["log_tail"] = f.read()[-600:]
        res[mode] = rec
        print(json.dumps({"trace": wid, "ncu_clock_control": mode, **{a: b for a, b in rec.items() if a not in ("log", "smi")}}), flush=True)
    return res


def spread(wid, case_dir, meta, cnt, out, reps):
    samples = {m: [] for m in MODES}
    fails = {m: [] for m in MODES}
    for rep in range(reps):
        for mode in (MODES if rep % 2 == 0 else tuple(reversed(MODES))):
            set_clock(mode)
            lb = os.path.join(out, "spread", C.safe(wid), f"{mode}_{rep}")
            os.makedirs(os.path.dirname(lb), exist_ok=True)
            t = RW.time_program(case_dir, meta, cnt["k"], cnt["setup"], "cold", lb)
            if t["ok"]:
                samples[mode].append([round(x, 3) for x in t["per_call_us"]])
            else:
                with open(lb + ".log", errors="replace") as f:
                    fails[mode].append({"rep": rep, "rc": t["rc"], "rows": t["n_rows"], "log_tail": f.read()[-400:]})
    res = {}
    for mode in MODES:
        meds = [G.median(s) for s in samples[mode]]
        res[mode] = {"processes": len(meds), "failed": fails[mode], "process_medians_us": [round(m, 2) for m in meds],
                     "spread_of_medians": round(max(meds) / min(meds), 4) if meds else None,
                     "step_within_process": [round(max(s) / min(s), 3) for s in samples[mode]],
                     "levels_per_process": [levels(s) for s in samples[mode]], "samples_us": samples[mode]}
        print(json.dumps({"spread": wid, "ncu_clock_control": mode,
                          **{a: b for a, b in res[mode].items() if a not in ("samples_us", "levels_per_process")}}), flush=True)
    return res


def aa(wids, snap, out):
    cfg = C.experiment()["merge_gate"]
    thr, gain = cfg["max_slowdown_vs_previous"], cfg["aggregate_geomean_min"]
    res = {}
    for mode in MODES:
        set_clock(mode)
        d = os.path.join(out, f"aa_{mode}")
        for wid in wids:
            try:
                RW.main([wid, f"--side=v1={snap}", f"--side=vr={snap}", "--aa", "--out", d])
            except SystemExit as e:   # one workload's failure must not lose the others
                print(json.dumps({"aa_failed": wid, "ncu_clock_control": mode, "error": str(e)}), flush=True)
        rows = [NF.record_noise(G.load(os.path.join(d, "aa", p)), thr) for p in sorted(os.listdir(os.path.join(d, "aa")))] \
            if os.path.isdir(os.path.join(d, "aa")) else []
        res[mode] = {"records": rows, "summary": NF.summarize(rows, thr, gain) if rows else None}
        for r in rows:
            print(json.dumps({"aa": r["workload"], "mode": r["mode"], "ncu_clock_control": mode, "step": r["step"], "pairs": r["pairs"]}), flush=True)
        print(json.dumps({"aa_summary": mode, **(res[mode]["summary"] or {})}), flush=True)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("snapshot")
    ap.add_argument("out")
    ap.add_argument("wids", nargs="+")
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--skip", default="")
    a = ap.parse_args(argv)
    skip = set(filter(None, a.skip.split(",")))
    if C.timing_backend() != "ncu":
        raise SystemExit("the probe needs ncu (config/environment.json timing_backend)")
    snap, out = os.path.abspath(a.snapshot), os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    configured = C.ncu_clock()
    fields = smi_fields()
    res = {"utc": C.utc(), "snapshot": snap, "configured_ncu_clock_control": configured, "nvidia_smi": fields,
           "complete": False, "workloads": {}}
    print(json.dumps({"configured_ncu_clock_control": configured, "nvidia_smi": fields}), flush=True)

    def save():   # after every stage: a job that runs into its time limit keeps what it measured
        with open(os.path.join(out, "timing_noise.json"), "w") as f:
            json.dump(res, f, indent=1)
    ready = []
    for wid in a.wids:
        set_clock(configured)
        case_dir, mlir = RW.prepare(wid)
        meta = RW.compile_side(snap, mlir, 1800)
        chk = RW.check_side(wid, case_dir, meta, 1800) if meta["program"] else {"passed": False}
        cnt = RW.count_side(wid, case_dir, meta) if chk.get("passed") else {"ok": False}
        w = res["workloads"][wid] = {"program_sha256": meta["program_sha256"], "check": chk.get("passed"), "count": cnt}
        if not cnt.get("ok"):
            print(json.dumps({"skipped": wid, "check": chk.get("passed"), "count": cnt}), flush=True)
            continue
        ready.append(wid)
        if "trace" not in skip:
            w["trace"] = trace(wid, case_dir, meta, cnt, out, list(fields))
            save()
        if "spread" not in skip:
            w["spread"] = spread(wid, case_dir, meta, cnt, out, a.reps)
            save()
    if "aa" not in skip and ready:
        res["aa"] = aa(ready, snap, out)
    res["complete"] = True
    save()
    print(json.dumps({"written": os.path.join(out, "timing_noise.json")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
