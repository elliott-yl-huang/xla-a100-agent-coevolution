#!/usr/bin/env python3
"""Probe of the cache lock across nodes (validation step 12).

harness/common.py cache_lock takes over a lock whose holder is gone. A holder on this node is judged
by its pid. A holder on another node can only be judged through its Slurm job, with `squeue`, so that
path needs the Slurm client on the node where the tools run. This probe plants two locks in a
directory of its own, each with a holder that names another node:
  - one whose job has ended: it must be judged gone and the lock taken over;
  - one whose job is running (this job): it must be judged alive and the lock left alone.

It prints one JSON line and exits 0 when every result is the expected one.

  python tacc/lock_check.py <new or empty directory> --old-job <id of a job that has ended> [--wait 40]
"""
import argparse
import json
import os
import shutil
import socket
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "tools"))
from harness import common as C  # noqa: E402

OTHER_NODE = "another-node.invalid"   # never this node's name, so the pid test cannot apply


def plant(target, job):
    """A lock on `target` held by a process of `job` on another node."""
    lock = target + ".lock"
    os.makedirs(lock)
    holder = os.path.join(lock, f"holder.{OTHER_NODE}.1.json")
    C.write_json_atomic(holder, {"host": OTHER_NODE, "pid": 1, "slurm_job_id": str(job), "utc": C.utc(),
                                 "planted_by": "tacc/lock_check.py"})
    return lock, holder


def probe(directory, old_job, own_job, wait_s):
    res = {"node": socket.gethostname(), "squeue": shutil.which("squeue"), "ended_job": str(old_job), "running_job": str(own_job)}
    res["ended_job_judged_alive"] = C.holder_alive({"host": OTHER_NODE, "pid": 1, "slurm_job_id": str(old_job)})
    res["running_job_judged_alive"] = C.holder_alive({"host": OTHER_NODE, "pid": 1, "slurm_job_id": str(own_job)})

    # Both waits are bounded by wait_s: where the holder cannot be judged (no squeue on the node), the
    # caller must stop after that time, and the probe must say so instead of waiting out the job.
    def attempt(target, job):
        lock, holder = plant(target, job)
        t0, entered, stopped = time.time(), False, ""
        try:
            with C.cache_lock(target, wait_s=wait_s):
                entered = True
                C.write_json_atomic(target, {"made_by_job": str(own_job)})
        except SystemExit as e:
            stopped = str(e)
        out = {"taken_over": entered, "caller_stopped_naming_the_lock": lock in stopped,
               "planted_holder_file_kept": os.path.exists(holder), "lock_left": os.path.exists(lock),
               "seconds": round(time.time() - t0, 1)}
        shutil.rmtree(lock, ignore_errors=True)   # the probe's own planted lock, when it was left
        return out

    e = res["ended_holder"] = attempt(os.path.join(directory, "taken.json"), old_job)
    r = res["running_holder"] = attempt(os.path.join(directory, "kept.json"), own_job)
    res["lock_ok"] = (res["ended_job_judged_alive"] is False and res["running_job_judged_alive"] is True
                      and e["taken_over"] and not e["lock_left"]
                      and not r["taken_over"] and r["caller_stopped_naming_the_lock"] and r["planted_holder_file_kept"])
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="Probe of the cache lock across nodes (validation step 12)")
    ap.add_argument("directory", help="a new or empty directory for the planted locks")
    ap.add_argument("--old-job", required=True, help="id of a Slurm job that has ended")
    ap.add_argument("--own-job", default=os.environ.get("SLURM_JOB_ID"), help="id of a running job (default: this job)")
    ap.add_argument("--wait", type=float, default=40.0, help="how long the caller waits for the running job's lock, s")
    a = ap.parse_args(argv)
    if not a.own_job:
        raise SystemExit("no running job id: run inside a Slurm job, or pass --own-job")
    if os.path.isdir(a.directory) and os.listdir(a.directory):
        raise SystemExit(f"{a.directory} is not empty")
    os.makedirs(a.directory, exist_ok=True)
    res = probe(os.path.abspath(a.directory), a.old_job, a.own_job, a.wait)
    print(json.dumps(res), flush=True)
    return 0 if res["lock_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
