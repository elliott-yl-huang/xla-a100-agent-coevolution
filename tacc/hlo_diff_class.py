#!/usr/bin/env python3
"""How two compiled programs of one workload differ, from their optimized HLO (records only, no GPU).

    python3 tacc/hlo_diff_class.py RUN_JSON SIDE_A SIDE_B          one run record, two of its sides
    python3 tacc/hlo_diff_class.py --keys KEY_A KEY_B              two compile keys (artifacts/compile/<key[:32]>)

Classes (written for run v2, 2026-11-27, after experiment X2 compared two independent fresh compiles; MEASUREMENT.md
section 9):
  identical       same program_sha256 (only with RUN_JSON) or the same optimized HLO text
  config_only     the HLO is the same once metadata, backend_config and the module header are removed: only autotuned
                  choices stored in backend_config differ (Triton tile configurations, split-k, ...)
  backend_choice  the same number of GEMMs, counted as dot instructions plus cuBLAS custom calls, but other HLO
                  differences (for example one GEMM as a cuBLAS call on one side and a Triton GEMM fusion on the other,
                  which the autotuner decides, or other autotuned emitter choices)
  gemm_count      a different number of GEMMs: one side computes a contraction as multiply + reduce (strength
                  reduction) or has a GEMM the other has not
Printed as JSON: class, GEMM counts (dots, cuBLAS calls) per side."""
import json
import os
import re
import sys

ART = "artifacts/compile"
_MD = re.compile(r", metadata=\{[^}]*\}")


def hlo_text(key):
    with open(os.path.join(ART, key[:32], "program", "optimized_hlo.txt")) as f:
        return f.read()


def _norm(t):
    out = []
    for ln in t.splitlines():
        if ln.startswith("HloModule"):
            continue
        ln = _MD.sub("", ln)
        ln = re.sub(r", backend_config=.*$", "", ln)
        out.append(ln)
    return "\n".join(out)


def gemms(t):
    return {"dots": len(re.findall(r"= \S+ dot\(", t)), "cublas": len(re.findall(r'custom_call_target="__cublas', t))}


def classify_keys(ka, kb):
    a, b = hlo_text(ka), hlo_text(kb)
    ga, gb = gemms(a), gemms(b)
    if a == b:
        c = "identical"
    elif _norm(a) == _norm(b):
        c = "config_only"
    elif sum(ga.values()) == sum(gb.values()):
        c = "backend_choice"
    else:
        c = "gemm_count"
    return {"class": c, "gemms": {"a": ga, "b": gb}}


def classify_run(run_json, sa, sb):
    with open(run_json) as f:
        r = json.load(f)
    A, B = r["sides"][sa], r["sides"][sb]
    res = classify_keys(A["compile_key"], B["compile_key"])
    if A.get("program_sha256") and A.get("program_sha256") == B.get("program_sha256"):
        res["class"] = "identical"
    res["sides"] = [sa, sb]
    return res


def main(argv):
    if len(argv) == 3 and argv[0] == "--keys":
        print(json.dumps(classify_keys(argv[1], argv[2])))
    elif len(argv) == 3:
        print(json.dumps(classify_run(*argv)))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
