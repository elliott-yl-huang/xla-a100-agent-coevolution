#!/usr/bin/env python3
"""Autotune noise floor of one compiler (references/MEASUREMENT.md section 9; S0 step 6).

XLA autotunes while it compiles, so two compiles of one module need not give one program. For each
workload this probe compiles the exported module three times from empty autotune caches, with the
command, flags and memory cap of a real compile, and once more seeded with the first compile's
cache. It reports whether the three programs are identical, which units differ, and whether the
seeded compile reproduces its seed's program with nothing tuned by itself (decision reuse works).

  python tacc/autotune_noise.py <snapshot> <work dir> <out.json> <wid> [<wid> ...]

<work dir> holds the compiles (heavy: put it under artifacts/). <out.json> is the record; it is
rewritten after every workload, and "complete" says whether all are done. A compile whose directory
already holds its record is not run again, so an interrupted probe can be continued.
Exit code 1 if a compile failed or a seeded compile did not reproduce its seed.
"""
import argparse
import json
import os
import re
import shutil
import sys

TOOLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "tools")
sys.path.insert(0, TOOLS)
from harness import common as C  # noqa: E402
import run_workload as RW  # noqa: E402

AT_KEYS = ("autotune_seeded_files", "autotune_cache_files", "autotune_tuned_here", "autotune_kept_entries")


def compile_once(side, mlir, out, seed=None, timeout=1800):
    """One compile into `out`, as tools/run_workload.py makes it, but never shared or cached by key."""
    if not os.path.exists(os.path.join(out, "compile.json")):
        if os.path.exists(out):
            shutil.rmtree(out)                 # an earlier run was stopped inside this compile
        cmd = C.side_cmd(side, "compile", mlir, out) + [a for f in C.target_flags() for a in ("--flag", f)]
        if seed:
            cmd += ["--seed-autotune", os.path.join(seed, "autotune")]
        r = C.capped("other", out + ".log", cmd, env_vars=C.side_env(side), timeout=timeout)
        if r["precheck_failed"]:
            raise SystemExit(f"capped precheck failed for {out} ({r['log']}); nothing recorded, retry later")
    cj = C.load_json(os.path.join(out, "compile.json"), {})
    ok = bool(cj.get("ok")) and os.path.exists(os.path.join(out, "m.xla"))
    ex = RW.executables(out) if ok else {}
    calls = []
    hp = os.path.join(out, "optimized_hlo.txt")
    if ok and os.path.exists(hp):
        with open(hp, errors="replace") as f:
            calls = sorted(set(re.findall(r'custom_call_target="([^"]+)"', f.read())))
    return {"ok": ok, "error": cj.get("error"), "compile_wall_s": cj.get("compile_wall_s"), "program_sha256": RW.program_hash(ex),
            "units": len(ex), "library_calls": calls, **{k: cj.get(k) for k in AT_KEYS}}, ex


def probe(side, work, wid, timeout):
    _, mlir = RW.prepare(wid)
    d = os.path.join(work, C.safe(wid))
    fresh, exs = [], []
    for i in (1, 2, 3):
        rec, ex = compile_once(side, mlir, os.path.join(d, f"c{i}"), timeout=timeout)
        fresh.append(rec)
        exs.append(ex)
    seeded, _ = compile_once(side, mlir, os.path.join(d, "s1"), seed=os.path.join(d, "c1"), timeout=timeout)
    all_ok = all(r["ok"] for r in fresh) and seeded["ok"]
    differing = {f"c1_vs_c{i}": sorted(k for k in set(exs[0]) | set(exs[i - 1]) if exs[0].get(k) != exs[i - 1].get(k))[:40]
                 for i in (2, 3)}
    return {"wid": wid, "mlir_sha256": C.sha256_file(mlir), "fresh": fresh, "compiles_ok": all_ok,
            "fresh_identical": all_ok and len({r["program_sha256"] for r in fresh}) == 1,
            "units_differing": differing,
            "seeded_from_c1": seeded,
            # the seed must decide the program: same program as c1, every entry of c1's cache received, nothing tuned here
            "seeded_reproduces_seed": all_ok and seeded["program_sha256"] == fresh[0]["program_sha256"]
                                      and seeded["autotune_tuned_here"] == 0
                                      and seeded["autotune_seeded_files"] == fresh[0]["autotune_cache_files"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Autotune noise floor of one compiler (MEASUREMENT.md section 9)")
    ap.add_argument("snapshot")
    ap.add_argument("work")
    ap.add_argument("out")
    ap.add_argument("wids", nargs="+")
    ap.add_argument("--compile-timeout", type=int, default=1800)
    a = ap.parse_args(argv)
    side = os.path.abspath(a.snapshot)
    doc = {"written_by": "tacc/autotune_noise.py", "utc_start": C.utc(), "snapshot": side, "compiler_sha256": RW.compiler_hash(side),
           "flags": C.target_flags(), "wids": a.wids, "workloads": {}, "complete": False}
    for wid in a.wids:
        rec = probe(side, os.path.abspath(a.work), wid, a.compile_timeout)
        doc["workloads"][wid] = rec
        C.write_json_atomic(a.out, doc)
        print(json.dumps({"wid": wid, "fresh_programs": [(r["program_sha256"] or "none")[:12] for r in rec["fresh"]],
                          "fresh_identical": rec["fresh_identical"], "library_calls": [r["library_calls"] for r in rec["fresh"]],
                          "cache_files": [r["autotune_cache_files"] for r in rec["fresh"]],
                          "seeded": {k: rec["seeded_from_c1"][k] for k in ("autotune_seeded_files", "autotune_tuned_here")},
                          "seeded_reproduces_seed": rec["seeded_reproduces_seed"]}), flush=True)
    ws = doc["workloads"].values()
    doc.update(complete=True, utc_end=C.utc(),
               summary={"workloads": len(doc["workloads"]),
                        "compiles_ok": sum(w["compiles_ok"] for w in ws),
                        "fresh_identical": sum(w["fresh_identical"] for w in ws),
                        "fresh_differing": sorted(w["wid"] for w in ws if w["compiles_ok"] and not w["fresh_identical"]),
                        "seeded_reproduce": sum(w["seeded_reproduces_seed"] for w in ws),
                        "seeded_not_reproducing": sorted(w["wid"] for w in ws if not w["seeded_reproduces_seed"])})
    C.write_json_atomic(a.out, doc)
    print(json.dumps(doc["summary"]), flush=True)
    return 0 if all(w["compiles_ok"] and w["seeded_reproduces_seed"] for w in ws) else 1


if __name__ == "__main__":
    sys.exit(main())
