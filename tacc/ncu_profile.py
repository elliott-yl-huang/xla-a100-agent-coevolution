#!/usr/bin/env python3
"""Hardware view of compiled programs: one call of each program under ncu with its hardware sections
(launch statistics, occupancy, speed of light, memory and compute workload, scheduler and warp states).

  python tacc/ncu_profile.py <out dir> <label>=<runs dir>:<wid>:<side> ... [--sections A,B,...]

A side that is not in the run record is taken as a reference or expert side of the workload's family
(tools/harness/ref_side.py, as tools/pair.py runs it), for example E1_fa2_fwdbwd; the workload's case comes
from the run record.

Why: the gate's timing says how long a kernel takes, not why. Occupancy (how many warps a multiprocessor can
hold, and what limits it: registers, shared memory, blocks), memory throughput against the device's peak,
DRAM bytes, cache hit rates, tensor-core use and the reasons warps stall are what a diagnosis that names a
hardware mechanism has to cite (xla-expert-triage). Every program must have been compiled and checked before;
nothing is compiled, no harness record is written, and no time of this script is a gate time (the sections
change how ncu runs the kernel). Kept per program: <label>.ncu-rep, <label>.raw.csv, <label>.details.csv;
the summary of all programs is <out dir>/profile.json."""
import argparse
import csv
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from harness import common as C  # noqa: E402

SECTIONS = "LaunchStats,Occupancy,SpeedOfLight,MemoryWorkloadAnalysis,ComputeWorkloadAnalysis,SchedulerStats,WarpStateStats"
REF_SIDE = os.path.join(C.TOOLS, "harness", "ref_side.py")

# short name -> regular expression on the raw metric name (first match wins)
KEEP = [
    ("time_us", r"^gpu__time_duration\.sum$"),
    ("registers_per_thread", r"^launch__registers_per_thread$"),
    ("smem_static_bytes", r"^launch__shared_mem_per_block_static$"),
    ("smem_dynamic_bytes", r"^launch__shared_mem_per_block_dynamic$"),
    ("smem_driver_bytes", r"^launch__shared_mem_per_block_driver$"),
    ("threads", r"^launch__thread_count$"),
    ("sm_count", r"^launch__sm_count$"),
    ("waves_per_sm", r"^launch__waves_per_multiprocessor$"),
    ("occ_limit_blocks", r"^launch__occupancy_limit_blocks$"),
    ("occ_limit_registers", r"^launch__occupancy_limit_registers$"),
    ("occ_limit_smem", r"^launch__occupancy_limit_shared_mem$"),
    ("occ_limit_warps", r"^launch__occupancy_limit_warps$"),
    ("occupancy_theoretical_pct", r"^sm__maximum_warps_per_active_cycle_pct$"),
    ("occupancy_achieved_pct", r"^sm__warps_active\.avg\.pct_of_peak_sustained_active$"),
    ("compute_throughput_pct", r"^sm__throughput\.avg\.pct_of_peak_sustained_elapsed$"),
    ("memory_throughput_pct", r"^gpu__compute_memory_throughput\.avg\.pct_of_peak_sustained_elapsed$"),
    ("dram_throughput_pct", r"^gpu__dram_throughput\.avg\.pct_of_peak_sustained_elapsed$"),
    ("l1_throughput_pct", r"^l1tex__throughput\.avg\.pct_of_peak_sustained_active$"),
    ("l2_throughput_pct", r"^lts__throughput\.avg\.pct_of_peak_sustained_elapsed$"),
    ("dram_read_bytes", r"^dram__bytes_read\.sum$"),
    ("dram_write_bytes", r"^dram__bytes_write\.sum$"),
    ("l1_hit_pct", r"^l1tex__t_sector_hit_rate\.pct$"),
    ("l2_hit_pct", r"^lts__t_sector_hit_rate\.pct$"),
    ("instructions", r"^smsp__inst_executed\.sum$"),
    ("ipc_active", r"^sm__inst_executed\.avg\.per_cycle_active$"),
    ("issue_slot_util_pct", r"^smsp__issue_active\.avg\.pct_of_peak_sustained_active$"),
    ("tensor_pipe_pct", r"^sm__inst_executed_pipe_tensor.*pct_of_peak_sustained_active$"),
    ("fp16_pipe_pct", r"^sm__inst_executed_pipe_fp16.*pct_of_peak_sustained_active$"),
    ("fma_pipe_pct", r"^sm__inst_executed_pipe_fma.*pct_of_peak_sustained_active$"),
    ("alu_pipe_pct", r"^sm__inst_executed_pipe_alu.*pct_of_peak_sustained_active$"),
    ("lsu_pipe_pct", r"^sm__inst_executed_pipe_lsu.*pct_of_peak_sustained_active$"),
    ("xu_pipe_pct", r"^sm__inst_executed_pipe_xu.*pct_of_peak_sustained_active$"),
]


def num(x):
    try:
        return float(str(x).replace(",", ""))
    except ValueError:
        return None


def resolve(spec):
    label, rest = spec.split("=", 1)
    runs, wid, side = rest.rsplit(":", 2)
    with open(os.path.join(runs, C.safe(wid), "run.json")) as f:
        run = json.load(f)
    p = {"label": label, "wid": wid, "side": side, "runs": runs, "case_dir": run["case_dir"]}
    if side in run["sides"]:
        s = run["sides"][side]
        p.update(kind="xla", build=s["build"], program=os.path.join(C.ART, "compile", s["compile_key"][:32], "program"))
        p["cmd"] = C.side_cmd(s["build"], "bench", p["program"], run["case_dir"], "--iters", 1)
        p["env"] = C.side_env(s["build"])
    else:
        eb = C.env().get("expert_builds")
        p.update(kind="reference")
        p["cmd"] = [C.py("main"), "-I", REF_SIDE, "bench", wid.split("/")[0], side, run["case_dir"]] + (["--expert-builds", eb] if eb else []) + ["--iters", "1"]
        e = dict(os.environ)
        e.pop("XLA_FLAGS", None)
        p["env"] = e
    return p


def table(path):
    """Rows of ncu's raw page as dictionaries; the line of units under the header is returned separately."""
    with open(path, newline="") as f:
        lines = [l for l in f if l.startswith('"')]
    rows = list(csv.DictReader(lines))
    units = {}
    if rows and "Metric Name" in rows[0]:
        # the long form (one line per kernel and metric): turned into one row per kernel
        by, order = {}, []
        for r in rows:
            i = r.get("ID")
            if i not in by:
                by[i] = {k: r.get(k) for k in ("ID", "Kernel Name", "Block Size", "Grid Size")}
                order.append(i)
            by[i][r["Metric Name"]] = r.get("Metric Value")
            units[r["Metric Name"]] = r.get("Metric Unit")
        return [by[i] for i in order], units
    if rows and not str(rows[0].get("ID", "")).strip().isdigit():
        units, rows = rows[0], rows[1:]
    return rows, units


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("programs", nargs="+")
    ap.add_argument("--sections", default=SECTIONS)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    ncu = C.env()["ncu"]
    res = {"utc": C.utc(), "sections": a.sections.split(","), "ncu_clock_control": C.ncu_clock(), "cache_control": "all", "programs": []}
    for spec in a.programs:
        p = resolve(spec)
        base = os.path.join(a.out, p["label"])
        rep = base + ".ncu-rep"
        if not os.path.exists(rep):
            cmd = [ncu, "--cache-control", "all", "--clock-control", C.ncu_clock()]
            for s in a.sections.split(","):
                cmd += ["--section", s]
            cmd += ["-o", base] + [str(c) for c in p["cmd"]]
            r = C.capped("other", base + ".log", cmd, env_vars=p["env"])
            p["rc"], p["wall_s"] = r["rc"], r["wall_s"]
        row = {k: p.get(k) for k in ("label", "wid", "side", "kind", "rc", "wall_s")}
        if os.path.exists(rep):
            for page in ("raw", "details"):
                with open(f"{base}.{page}.csv", "w") as f:
                    subprocess.run([ncu, "--import", rep, "--csv", "--page", page], stdout=f, stderr=subprocess.DEVNULL)
            rows, units = table(base + ".raw.csv")
            cols = list(rows[0].keys()) if rows else []
            pick = {}
            for short, pat in KEEP:
                m = [c for c in cols if re.search(pat, c)]
                if m:
                    pick[short] = m[0]
            row["metric_columns"] = len(cols)
            row["kernels"] = []
            for r_ in rows:
                k = {"name": r_.get("Kernel Name"), "block": (r_.get("Block Size") or "").replace(" ", ""), "grid": (r_.get("Grid Size") or "").replace(" ", "")}
                for short, col in pick.items():
                    v = num(r_.get(col))
                    if short == "time_us" and v is not None:
                        u = (units.get(col) or "").lower()
                        v = v / 1000.0 if u.startswith("n") else (v * 1000.0 if u.startswith("m") else (v * 1e6 if u in ("s", "second") else v))
                    k[short] = v
                row["kernels"].append(k)
            row["units"] = {short: units.get(col) for short, col in pick.items()} if units else None
        res["programs"].append(row)
        print(json.dumps({"label": row["label"], "rc": row.get("rc"), "wall_s": row.get("wall_s"), "kernels": len(row.get("kernels") or []), "metric_columns": row.get("metric_columns")}), flush=True)
        for k in row.get("kernels") or []:
            print("   " + json.dumps({x: k.get(x) for x in ("name", "block", "grid", "time_us", "registers_per_thread", "smem_dynamic_bytes", "occupancy_theoretical_pct", "occupancy_achieved_pct",
                                                           "memory_throughput_pct", "dram_throughput_pct", "compute_throughput_pct", "dram_read_bytes", "dram_write_bytes", "l2_hit_pct", "tensor_pipe_pct")}), flush=True)
    with open(os.path.join(a.out, "profile.json"), "w") as f:
        json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
