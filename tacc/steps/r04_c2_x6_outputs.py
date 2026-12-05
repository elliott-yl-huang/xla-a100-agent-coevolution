"""Round r04, triage addendum for c2, experiment x6 (diagnostic, NOT a gate step; it changes no check record or result).

x6a (v3, the direct s8 dot module, forced block_k 16 at autotune level 1 without cuBLAS fallback) and x6d (c1, the
widened module, same forced configuration) failed the exact integer rule: 16,777,196 of 16,777,216 elements wrong,
max_abs_err 1,813,586 (tools/harness/check.py). The reference has exactly 20 zeros and max |ref| = 1,813,586, which fits
an output of exactly twice the reference, but also an all-zero output. The harness removes run outputs after the check,
so this re-runs each recorded program once, with tools/run_workload.py's own run command and environment
(C.side_cmd "run" through tools/capped.sh, run_workload.check_env), keeps the outputs in scratch space on $WORK, and
records the elementwise ratio output / reference on the nonzero reference elements, and the output on the zero ones.
The oracle's verdict is check.py's (recorded in the runs); this only says what the wrong values are.
Record: rounds/r04/inspect/experiments/x6/outputs.json. Outputs are deleted afterwards (64 MiB each).
"""
import glob
import importlib.util
import json
import os
import socket

import numpy as np

REPO = os.getcwd()
spec = importlib.util.spec_from_file_location("run_workload", os.path.join(REPO, "tools", "run_workload.py"))
rw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rw)
C = rw.C

X = "rounds/r04/inspect/experiments/x6"
scratch = os.path.join(os.environ["ROOT"], "scratch", "x6_outputs")
os.makedirs(scratch, exist_ok=True)
rec = {"host": socket.gethostname(), "node_job": os.environ.get("NODE_JOB_ID"), "runs": {}}
for name in ("x6a", "x6d", "x6b"):
    run = json.load(open(glob.glob(os.path.join(X, name, "*", "run.json"))[0]))
    s = run["sides"]["exp"]
    chk = s["check"]
    cmd = chk["cmd"]  # [python, -I, xla_side.py, run, <program dir>, <case dir>, <output prefix>]
    assert cmd[3] == "run", cmd
    meta = {"side": s["build"], "program": cmd[4], "xla_sha256": s["xla_sha256"],
            "compiler_sha256": chk["compiler_sha256"], "env": None}
    prefix = os.path.join(scratch, f"{name}_out")
    log = os.path.join(scratch, f"{name}.run.log")
    r = C.capped("other", log, C.side_cmd(meta["side"], "run", meta["program"], cmd[5], prefix),
                 env_vars=rw.check_env(meta), timeout=600)
    out_path = prefix + "0.bin"
    entry = {"program": meta["program"], "rc": r["rc"], "timed_out": r["timed_out"],
             "recorded_check": chk.get("check")}
    if r["rc"] == 0 and os.path.exists(out_path):
        case = json.load(open(os.path.join(cmd[5], "case.json")))
        ref = np.fromfile(os.path.join(cmd[5], "ref0.f64.bin"), dtype=np.float64)
        out = np.fromfile(out_path, dtype=np.int32).astype(np.float64)
        nz = ref != 0
        ratio = out[nz] / ref[nz]
        entry.update({
            "output_dtype_in_case": case["outputs"][0].get("dtype") if isinstance(case["outputs"][0], dict) else None,
            "elements": int(ref.size), "ref_zeros": int((~nz).sum()),
            "ratio_on_nonzero": {"min": float(ratio.min()), "max": float(ratio.max()),
                                 "all_exactly_2": bool(np.all(out[nz] == 2 * ref[nz])),
                                 "all_exactly_1": bool(np.all(out[nz] == ref[nz]))},
            "output_on_ref_zeros": sorted(set(out[~nz].tolist()))[:10],
            "sample": [[float(ref[i]), float(out[i])] for i in range(5)],
        })
        os.remove(out_path)
    rec["runs"][name] = entry
    print(json.dumps({name: entry})[:600], flush=True)
json.dump(rec, open(os.path.join(X, "outputs.json"), "w"), indent=1)
print("wrote", os.path.join(X, "outputs.json"))
