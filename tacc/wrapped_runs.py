"""Run compiled programs once each under a wrapper tool (compute-sanitizer, nsys) in fresh processes.

  python tacc/wrapped_runs.py <runs dir of tools/run_workload.py> <side> <out dir> --tag NAME
         --wrap '<tool and its flags>' [--post '<command>'] [--timeout S] <wid>...

For the checks of a candidate that the harness does not make (a design's test plan, gate G6): the side's
compiled program of each workload (named by run.json in the runs directory) runs once, exactly as
tools/harness/xla_side.py runs it for a check, with the wrapper's command line in front. In --wrap and
--post, {stem} is replaced by <out dir>/<tag>/<workload> (for example nsys's -o {stem}); --post runs after
the wrapped run (for example nsys stats on {stem}.nsys-rep).

Nothing is compiled, no harness record is written, and no time from here is a measurement of the
protocol: a wrapper slows the program down. The result is the tool's own report in <stem>.log, and a
summary in <out dir>/<tag>.json with each run's exit code.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from harness import common as C  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs")
    ap.add_argument("side")
    ap.add_argument("out")
    ap.add_argument("wids", nargs="+")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--wrap", required=True)
    ap.add_argument("--post", default="")
    ap.add_argument("--timeout", type=int, default=1800)
    a = ap.parse_args(argv)
    tag_dir = os.path.join(os.path.abspath(a.out), a.tag)
    os.makedirs(tag_dir, exist_ok=True)
    res = {"runs": os.path.abspath(a.runs), "side": a.side, "tag": a.tag, "wrap": a.wrap, "post": a.post,
           "utc": C.utc(), "workloads": []}
    for wid in a.wids:
        with open(os.path.join(a.runs, C.safe(wid), "run.json")) as f:
            run = json.load(f)
        side = run["sides"][a.side]
        program = os.path.join(C.ART, "compile", side["compile_key"][:32], "program")
        stem = os.path.join(tag_dir, C.safe(wid))
        prefix = stem + "_out"
        wrap = shlex.split(a.wrap.replace("{stem}", stem))
        r = C.capped("other", stem + ".log", wrap + C.side_cmd(side["build"], "run", program, run["case_dir"], prefix),
                     env_vars=C.side_env(side["build"]), timeout=a.timeout)
        for fn in os.listdir(tag_dir):
            if fn.startswith(os.path.basename(prefix)) and fn.endswith(".bin"):
                os.remove(os.path.join(tag_dir, fn))
        row = {"wid": wid, "program": program, "xla_sha256": side["xla_sha256"], "rc": r["rc"],
               "timed_out": r["timed_out"], "wall_s": r["wall_s"], "log": stem + ".log"}
        if a.post:
            p = subprocess.run(shlex.split(a.post.replace("{stem}", stem)), capture_output=True, text=True)
            with open(stem + ".post.txt", "w") as f:
                f.write(p.stdout + p.stderr)
            row["post_rc"] = p.returncode
        res["workloads"].append(row)
        print(json.dumps({k: row[k] for k in ("wid", "rc", "timed_out", "wall_s")}), flush=True)
    with open(os.path.join(os.path.abspath(a.out), a.tag + ".json"), "w") as f:
        json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
