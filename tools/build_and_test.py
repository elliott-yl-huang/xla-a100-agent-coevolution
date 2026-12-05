#!/usr/bin/env python3
"""Run one named build or test step in a capped scope and record it.

  build_and_test.py CANDIDATE_DIR NAME [--phase gate|dev] [--cap build|other] [--timeout S] -- COMMAND [ARGS...]

Two phases (MERGE_GATE section 1):
  dev   S6, before the freeze: CANDIDATE_DIR/s6_dev/build_and_tests/. Build-fix attempts are counted
        here. Refused once the candidate is frozen.
  gate  S7, after the freeze (default): CANDIDATE_DIR/build_and_tests/, read by merge-gate M1. Refused
        before the freeze. Every gate step must pass; a failed one stays in the summary.
Appends {"name", "phase", "command", "exit_code", "log", "mem_peak_bytes", "wall_s", "utc"} to the
phase's summary.json; the log is NAME.log next to it. A step name is used once: a retry is a new name
(for example build_attempt2). Use --cap build for Bazel builds and tests that build, --cap other for everything
else; the sizes are in config/environment.json memory_caps.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import common as C  # noqa: E402


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    if "--" not in argv:
        raise SystemExit("usage: build_and_test.py CANDIDATE_DIR NAME [--phase gate|dev] [--cap build] [--timeout S] -- COMMAND ...")
    i = argv.index("--")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("candidate_dir")
    ap.add_argument("name")
    ap.add_argument("--phase", default="gate", choices=["gate", "dev"])
    ap.add_argument("--cap", default="other", choices=["other", "build"])
    ap.add_argument("--timeout", type=int)
    a = ap.parse_args(argv[:i])
    cmd = argv[i + 1:]
    frozen = os.path.exists(os.path.join(a.candidate_dir, "freeze.json"))
    if a.phase == "gate" and not frozen:
        raise SystemExit("gate steps run after the freeze (freeze.json missing); use --phase dev during S6")
    if a.phase == "dev" and frozen:
        raise SystemExit("the candidate is frozen: no more development steps; a fix is a new candidate")
    d = os.path.join(a.candidate_dir, *(["s6_dev"] if a.phase == "dev" else []), "build_and_tests")
    p = os.path.join(d, "summary.json")
    doc = C.load_json(p, {"steps": []})
    if any(s["name"] == a.name for s in doc["steps"]):
        raise SystemExit(f"step {a.name!r} already recorded; a retry needs a new name")
    log = os.path.join(d, f"{a.name}.log")
    env = dict(os.environ)
    r = C.capped(a.cap, log, cmd, env_vars=env, timeout=a.timeout)
    if r["precheck_failed"]:
        raise SystemExit(f"capped precheck failed ({log}); nothing recorded, retry later")
    doc["steps"].append({"name": a.name, "phase": a.phase, "command": cmd, "exit_code": r["rc"], "log": log, "mem_cap": C.cap_value(a.cap), "mem_cap_class": a.cap,
                         "mem_peak_bytes": r["mem_peak_bytes"], "wall_s": r["wall_s"], "timed_out": r["timed_out"],
                         "utc": C.utc()})
    os.makedirs(d, exist_ok=True)
    with open(p + ".tmp", "w") as f:
        json.dump(doc, f, indent=1)
    os.replace(p + ".tmp", p)
    print(json.dumps(doc["steps"][-1]))
    return 0 if r["rc"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
