"""Run one compiled program several times in fresh processes and compare the outputs bit for bit.

  python tacc/repeat_runs.py <runs dir of tools/run_workload.py> <side> <out.json> [--n 3] <wid>...

Hardware-safety check of a candidate (a design's test plan, gate G6): a kernel that races, or reads
shared memory before it is written, can give outputs that differ from run to run and still pass the
oracle once. Each workload must have been run before (run.json in the runs directory names the side's
compiled program); nothing is compiled or timed here, and no record of the harness is written.
"""
import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from harness import common as C  # noqa: E402


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs")
    ap.add_argument("side")
    ap.add_argument("out")
    ap.add_argument("wids", nargs="+")
    ap.add_argument("--n", type=int, default=3)
    a = ap.parse_args(argv)
    res = {"runs": os.path.abspath(a.runs), "side": a.side, "n": a.n, "utc": C.utc(), "workloads": []}
    work = os.path.splitext(os.path.abspath(a.out))[0] + "_work"
    os.makedirs(work, exist_ok=True)
    for wid in a.wids:
        with open(os.path.join(a.runs, C.safe(wid), "run.json")) as f:
            run = json.load(f)
        side = run["sides"][a.side]
        program = os.path.join(C.ART, "compile", side["compile_key"][:32], "program")
        with open(os.path.join(run["case_dir"], "case.json")) as f:
            n_out = len(json.load(f)["outputs"])
        row = {"wid": wid, "program": program, "xla_sha256": side["xla_sha256"], "runs": []}
        for i in range(a.n):
            prefix = os.path.join(work, f"{C.safe(wid)}_{i}_out")
            log = os.path.join(work, f"{C.safe(wid)}_{i}.log")
            r = C.capped("other", log, C.side_cmd(side["build"], "run", program, run["case_dir"], prefix), env_vars=C.side_env(side["build"]))
            outs = [f"{prefix}{k}.bin" for k in range(n_out)]
            row["runs"].append({"rc": r["rc"], "sha256": [sha(o) if os.path.exists(o) else None for o in outs]})
            for o in outs:
                if os.path.exists(o):
                    os.remove(o)
        hashes = [tuple(x["sha256"]) for x in row["runs"]]
        row["all_ran"] = all(x["rc"] == 0 and None not in x["sha256"] for x in row["runs"])
        row["bit_identical"] = row["all_ran"] and len(set(hashes)) == 1
        res["workloads"].append(row)
        print(json.dumps({"wid": wid, "all_ran": row["all_ran"], "bit_identical": row["bit_identical"],
                          "first_output_sha256": [h[0][:12] if h and h[0] else None for h in hashes]}), flush=True)
    res["all_bit_identical"] = all(w["bit_identical"] for w in res["workloads"])
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    return 0 if res["all_bit_identical"] else 1


if __name__ == "__main__":
    sys.exit(main())
