"""Round r04 S7, candidate c1: diagnostic re-run (NOT a gate step; it changes no gate record or result).

In the gate (shard 4, node c303-003, node job 3618424), two candidate check runs hit the 1800 s run limit:
  v2d_depthwise2d_f16/6x28x28x96x3x3x1x1/normal  (09:32:42Z-10:02:43Z)
  model/L3_25/h1                                 (10:06:54Z-10:36:54Z)
Both programs are identical to v3's and v1's (identity.json: program and executables identical). The v3 and v1 check
records of both workloads, reused from earlier gate runs, passed in 6-13 s. tools/evaluate_gate.py counts both as new
M2 failures (decision REJECT).

This re-runs, on the node where the step lands, each workload's v3 check and then its candidate check, with the gate
record's program, case and snapshot, through tools/run_workload.py's own check function (_check: tools/capped.sh around
tools/harness/xla_side.py run, then tools/harness/check.py on the outputs): nothing here times or judges outputs itself.
Records go to rounds/r04/candidates/c1/m2_diag/<host>_job<id>/<workload>/<side>.json (new files only; the gate's records
and the check cache under artifacts/checks/ are not touched). Run limit: argv[1] seconds (the gate's was 1800).
"""
import importlib.util
import json
import os
import socket
import sys

REPO = os.getcwd()
spec = importlib.util.spec_from_file_location("run_workload", os.path.join(REPO, "tools", "run_workload.py"))
rw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rw)
C = rw.C

CD = "rounds/r04/candidates/c1"
WIDS = ["v2d_depthwise2d_f16/6x28x28x96x3x3x1x1/normal", "model/L3_25/h1"]
timeout = int(sys.argv[1])
host = socket.gethostname()
out_root = os.path.join(CD, "m2_diag", f"{host}_job{os.environ.get('NODE_JOB_ID', 'none')}")
for wid in WIDS:
    run = json.load(open(os.path.join(CD, "runs", C.safe(wid), "run.json")))
    for side in ("vr", "cand"):
        s = run["sides"][side]
        chk = s["check"]
        cmd = chk["cmd"]  # [python, -I, xla_side.py, run, <program dir>, <case dir>, <output prefix>]
        assert cmd[3] == "run", cmd
        meta = {"side": s["build"], "program": cmd[4], "xla_sha256": s["xla_sha256"],
                "compiler_sha256": chk["compiler_sha256"], "env": None}
        p = os.path.join(out_root, C.safe(wid), side + ".json")
        if os.path.exists(p):
            print(json.dumps({"wid": wid, "side": side, "host": host, "skipped": "record exists", "path": p}))
            continue
        os.makedirs(os.path.dirname(p), exist_ok=True)
        rec = rw._check(p, wid, cmd[5], meta, timeout)
        print(json.dumps({"wid": wid, "side": side, "host": host, "gate_run_wall_s": chk["run_wall_s"],
                          "rc": rec["rc"], "timed_out": rec["timed_out"], "run_wall_s": rec["run_wall_s"],
                          "device_peak_mib": rec["device_peak_mib"], "passed": rec["passed"],
                          "check": rec["check"]}), flush=True)
