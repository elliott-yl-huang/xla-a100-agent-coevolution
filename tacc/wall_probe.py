#!/usr/bin/env python3
"""Which of several compiled programs is faster when it simply runs, and does the profiler's clock setting
change the answer?

  python tacc/wall_probe.py <out.json> <label>=<runs dir>:<wid>:<side> ... [--iters N] [--rounds R] [--ncu-clocks none,base]

Why: the gate times kernels under ncu with the clocks locked to base (references/MEASUREMENT.md section 11).
XLA's autotuner times its candidates inside the compile, without ncu, at whatever clock the driver sets. When
the two disagree about a configuration, this script asks a third witness that uses neither: the host wall
time of synchronised calls of the whole program in a plain process (tools/harness/xla_side.py bench
--wall-json), programs interleaved, with the GPU's clock sampled while each runs. Then, optionally, the
per-kernel times of the same programs under ncu with each clock setting named in --ncu-clocks.

Wall time per call holds host overhead (a constant per kernel launch), so read differences between programs
that have the same number of kernels, not absolute values. Every program must have been compiled and checked
before (run.json names it); nothing is compiled, and no record of the harness is written. Never a gate run."""
import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from harness import common as C  # noqa: E402

SKIP = 20  # calls dropped at the start of a plain run (start-up and clock ramp)


def resolve(spec):
    label, rest = spec.split("=", 1)
    runs, wid, side = rest.rsplit(":", 2)
    with open(os.path.join(runs, C.safe(wid), "run.json")) as f:
        run = json.load(f)
    s = run["sides"][side]
    return {"label": label, "wid": wid, "side": side, "runs": runs, "build": s["build"], "case_dir": run["case_dir"],
            "program": os.path.join(C.ART, "compile", s["compile_key"][:32], "program"), "xla_sha256": s.get("xla_sha256")}


class Clock:
    """Samples nvidia-smi's graphics clock every 100 ms while a step runs."""

    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.f = open(self.path, "w")
        self.p = subprocess.Popen(["nvidia-smi", "--query-gpu=clocks.current.graphics", "--format=csv,noheader,nounits", "-lms", "100"],
                                  stdout=self.f, stderr=subprocess.DEVNULL)
        time.sleep(0.3)
        return self

    def __exit__(self, *exc):
        self.p.terminate()
        self.p.wait()
        self.f.close()

    def levels(self):
        vals = [l.strip() for l in open(self.path) if l.strip().isdigit()]
        out = {}
        for v in vals:
            out[v] = out.get(v, 0) + 1
        return out


def kernel_rows(path):
    with open(path, newline="") as f:
        lines = [l for l in f if l.startswith('"')]
    return [(r["Kernel Name"], r["Block Size"].replace(" ", ""), r["Grid Size"].replace(" ", ""),
             float(r["Metric Value"].replace(",", "")) / 1000.0) for r in csv.DictReader(lines)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("programs", nargs="+")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--ncu-clocks", default="")
    ap.add_argument("--ncu-calls", type=int, default=10)
    a = ap.parse_args(argv)
    progs = [resolve(s) for s in a.programs]
    work = os.path.splitext(os.path.abspath(a.out))[0] + "_work"
    os.makedirs(work, exist_ok=True)
    res = {"utc": C.utc(), "iters": a.iters, "rounds": a.rounds, "calls_dropped_at_the_start": SKIP, "programs": progs, "plain": [], "ncu": []}
    for rnd in range(a.rounds):
        for p in progs:
            tag = f"{p['label']}_r{rnd}"
            wj = os.path.join(work, tag + ".wall.json")
            with Clock(os.path.join(work, tag + ".smi.txt")) as ck:
                r = C.capped("other", os.path.join(work, tag + ".log"),
                             C.side_cmd(p["build"], "bench", p["program"], p["case_dir"], "--iters", a.iters, "--wall-json", wj),
                             env_vars=C.side_env(p["build"]))
            row = {"label": p["label"], "round": rnd, "rc": r["rc"], "clock_mhz_samples": ck.levels()}
            if r["rc"] == 0 and os.path.exists(wj):
                w = json.load(open(wj))["per_call_wall_us"][SKIP:]
                ws = sorted(w)
                row.update(calls=len(w), median_us=round(statistics.median(w), 1), p10_us=round(ws[len(ws) // 10], 1), p90_us=round(ws[-len(ws) // 10], 1),
                           first_half_median_us=round(statistics.median(w[:len(w) // 2]), 1), second_half_median_us=round(statistics.median(w[len(w) // 2:]), 1))
            res["plain"].append(row)
            print(json.dumps(row), flush=True)
    for mode in [m for m in a.ncu_clocks.split(",") if m]:
        if mode not in C.NCU_CLOCK_MODES:
            raise SystemExit(f"--ncu-clocks: {mode!r} is not one of {C.NCU_CLOCK_MODES}")
        for p in progs:
            tag = f"{p['label']}_ncu_{mode}"
            cf = os.path.join(work, tag + ".csv")
            n = C.WARMUP + a.ncu_calls
            cmd = [C.env()["ncu"], "--cache-control", "all", "--clock-control", mode, "--metrics", "gpu__time_duration.sum", "--csv", "--log-file", cf] \
                + C.side_cmd(p["build"], "bench", p["program"], p["case_dir"], "--iters", n)
            with Clock(os.path.join(work, tag + ".smi.txt")) as ck:
                r = C.capped("other", os.path.join(work, tag + ".log"), cmd, env_vars=C.side_env(p["build"]))
            row = {"label": p["label"], "ncu_clock_control": mode, "rc": r["rc"], "clock_mhz_samples": ck.levels()}
            if r["rc"] == 0 and os.path.exists(cf):
                rs = kernel_rows(cf)
                if rs and len(rs) % n == 0:
                    k = len(rs) // n
                    per = [[rs[c * k + i][3] for c in range(C.WARMUP, n)] for i in range(k)]
                    row["kernels"] = [[rs[i][0], rs[i][1], rs[i][2], round(statistics.median(per[i]), 1), round(min(per[i]), 1), round(max(per[i]), 1)] for i in range(k)]
                    row["sum_of_kernel_medians_us"] = round(sum(x[3] for x in row["kernels"]), 1)
                    calls = [sum(rs[c * k + i][3] for i in range(k)) for c in range(C.WARMUP, n)]
                    row["per_call_sum_us"] = [round(x, 1) for x in calls]
                else:
                    row["error"] = f"{len(rs)} kernel rows for {n} calls"
            res["ncu"].append(row)
            print(json.dumps(row), flush=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
