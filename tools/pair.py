#!/usr/bin/env python3
"""Pair one workload: XLA's output, the family's expert kernel and its fast references, under one
contract, on the target GPU (references/EXPERT_EVIDENCE.md sections 3 and 4).

  pair.py run WID --xla SNAPSHOT --out rounds/rNN/pairing [--compile-timeout S] [--run-timeout S]
  pair.py table rNN

run    1. case and StableHLO of the workload (the same files every gate run uses);
       2. XLA side: compile once with SNAPSHOT, check against the float64 oracle (G3, G4);
       3. every other side of the family (tools/harness/references.py): the expert configurations
          whose wrapper library is built (G1) and the vendor or torch references; each is run
          once and checked against the same oracle (G2);
       4. kind "normal" only: kernels per call of every side that passed, then one ABBA session
          over all of them, half a = [xla, experts..., references...], half b reversed, cold
          always and warm when the rule of MEASUREMENT.md section 2 asks for it (G5);
       5. ratios and the per-shape label, written to OUT/records/<wid>.json (never overwritten).
       A side that fails its check is recorded with the failure and is not timed.
table  Collects rounds/rNN/pairing/records/*.json into rounds/rNN/pairing/pairing_table.json: per
       family the gates, per-shape times and ratios, the weak-expert flag and the outcome label.

Labels rank where to look next. They are hypotheses from a few shapes and one 20-call run per
side, not diagnoses and not merge evidence. XLA autotunes while compiling: the XLA program
measured here is the one this compile chose (MEASUREMENT.md section 9), and the record keeps what
it chose.
"""
import argparse
import glob
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_workload as RW  # noqa: E402
from harness import common as C  # noqa: E402

REF_SIDE = os.path.join(C.TOOLS, "harness", "ref_side.py")
GAP, WEAK, FASTEST = 1.25, 1.25, 0.8


def clean_env():
    e = dict(os.environ)
    e.pop("XLA_FLAGS", None)
    return e


def ref_argv(cmd, family, side, case_dir, eb):
    return [C.py("main"), "-I", REF_SIDE, cmd, family] + ([side, case_dir] if side else []) + (["--expert-builds", eb] if eb else [])


def list_sides(family, eb):
    import subprocess
    p = subprocess.run(ref_argv("list", family, None, None, eb), capture_output=True, text=True, env=clean_env())
    try:
        return json.loads([ln for ln in p.stdout.splitlines() if ln.startswith("{")][-1])
    except (IndexError, ValueError):
        raise SystemExit(f"ref_side.py list {family} failed:\n{p.stderr[-2000:]}")


def ref_meta(family, side, info, case_dir, eb):
    lib = info.get("lib_path")
    ident = C.sha256_text(f"ref|{family}|{side}|{C.sha256_file(lib) if lib else ''}")
    return {"side": None, "name": side, "program": None, "env": clean_env(), "xla_sha256": ident,
            "compiler_sha256": C.sha256_text("main|" + C.py("main")), "bench_argv": ref_argv("bench", family, side, case_dir, eb)}


def check_ref(wid, family, side, case_dir, meta, eb, timeout):
    p = os.path.join(C.ART, "checks", C.safe(wid), f"ref_{side}_{meta['xla_sha256'][:16]}.json")
    return C.once(p, lambda: _check_ref(p, wid, family, side, case_dir, eb, timeout))


def _check_ref(p, wid, family, side, case_dir, eb, timeout):
    with open(os.path.join(case_dir, "case.json")) as f:
        case = json.load(f)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    prefix = p[:-5] + "_out"
    outs = [f"{prefix}{i}.bin" for i in range(len(case["outputs"]))]
    log = p[:-5] + ".run.log"
    cmd = ref_argv("run", family, side, case_dir, eb)
    cmd = cmd[:-2] + [prefix] + cmd[-2:] if eb else cmd + [prefix]
    r = C.capped("other", log, cmd, env_vars=clean_env(), timeout=timeout)
    if r["precheck_failed"]:
        raise SystemExit(f"capped precheck failed for {side} ({log}); nothing recorded, retry later")
    if r["rc"] != 0:
        with open(log, errors="replace") as f:
            tail = [ln for ln in f.read().splitlines() if ln.strip() and not ln.startswith("CAPPED")][-1:]
        chk = {"passed": False, "error": f"side failed rc={r['rc']}: {(tail or [''])[0][:300]}"}
    else:
        clog = p[:-5] + ".check.log"
        C.capped("other", clog, [C.py("main"), "-I", os.path.join(C.TOOLS, "harness", "check.py"), case_dir] + outs)
        try:
            with open(clog) as f:
                chk = json.loads([ln for ln in f.read().splitlines() if ln.startswith("{")][-1])
        except (ValueError, IndexError):
            chk = {"passed": False, "error": f"check.py produced no result (log {clog})"}
    for o in outs:
        if os.path.exists(o):
            os.remove(o)
    rec = {"wid": wid, "side": side, "rc": r["rc"], "run_wall_s": r["wall_s"], "log": log, "check": chk, "passed": bool(chk.get("passed"))}
    C.write_json_new(p, rec)
    return rec


def xla_summary(prog):
    """What XLA chose for this module, read from the optimized HLO (no measurement)."""
    try:
        with open(os.path.join(prog, "optimized_hlo.txt"), errors="replace") as f:
            hlo = f.read()
    except OSError:
        return {}
    return {"library_calls": sorted(set(re.findall(r'custom_call_target="([^"]+)"', hlo))),
            "fusion_kinds": sorted(set(re.findall(r"\bkind=(k\w+)", hlo))),
            "n_fusions": len(re.findall(r"=\s*\S+\s+fusion\(", hlo)),
            "backend_configs": sorted(set(re.findall(r"backend_config=(\{[^\n]{0,300}?\})(?:,|$|\s)", hlo)))[:8]}


def med(xs):
    return C.median(list(xs))


def label_shape(times, kinds):
    """Ratios and the label of one shape from cold medians. times: side -> {"a": [...], "b": [...]}."""
    t = {s: med(v["a"] + v["b"]) for s, v in times.items()}
    others = {s: v for s, v in t.items() if s != "xla"}
    out = {"t_us": t}
    if "xla" not in t or not others:
        return dict(out, label="not paired: " + ("XLA side missing" if "xla" not in t else "no other side was timed"))
    fast = min(others, key=others.get)
    experts = {s: v for s, v in others.items() if kinds.get(s) == "expert"}
    r_fast = t["xla"] / others[fast]
    halves = [med(times["xla"][h]) / med(times[fast][h]) for h in ("a", "b")]
    out.update(t_fast_ref=fast, t_fast_us=others[fast], r_fast_cold=r_fast, r_fast_cold_halves=halves)
    weak = None
    if experts:
        eb = min(experts, key=experts.get)
        weak = experts[eb] > WEAK * others[fast]
        out.update(t_expert_best_ref=eb, t_expert_best_us=experts[eb], r_expert_cold=t["xla"] / experts[eb],
                   expert_weak=weak, xla_beats_expert=t["xla"] / experts[eb] <= FASTEST)
    gap = r_fast >= GAP and min(halves) >= GAP
    if gap:
        lab = "gap, readable" if experts and not weak else "gap, unreadable"
    elif r_fast <= FASTEST:
        lab = "XLA fastest"
    elif r_fast >= GAP:
        lab = "parity (the ABBA halves disagree about a gap)"
    else:
        lab = "parity"
    return dict(out, gap=gap, label=lab)


def run(a):
    fam, shape, kind = C.parse_wid(a.wid)
    if fam == "model":
        raise SystemExit("models have no expert reference; pairing is for kernel workloads")
    dest = os.path.join(a.out, "records", C.safe(a.wid) + ".json")
    if os.path.exists(dest):
        print(f"{dest} exists; records are not overwritten")
        return 0
    snap = a.xla if C.is_cpu_side(a.xla) else os.path.abspath(a.xla)
    eb = C.env().get("expert_builds")
    case_dir, mlir = RW.prepare(a.wid)
    with open(os.path.join(case_dir, "case.json")) as f:
        case = json.load(f)
    rec = {"wid": a.wid, "family": fam, "shape": shape, "kind": kind, "utc_start": C.utc(), "xla_snapshot": snap,
           "gpu_timing_backend": C.timing_backend(),
           "ncu_clock_control": C.ncu_clock() if C.timing_backend() == "ncu" else None, "bytes_min": case.get("bytes_min")}
    # XLA side (G3, G4)
    meta = RW.compile_side(snap, mlir, a.compile_timeout)
    xchk = RW.check_side(a.wid, case_dir, meta, a.run_timeout) if meta["program"] else {"passed": False, "error": "compile failed"}
    rec["xla"] = {"compiler_sha256": meta["compiler_sha256"], "program_sha256": meta["program_sha256"], "compile_key": meta["key"],
                  "G3_compile": bool(meta["program"]), "compile_error": meta.get("compile_error"), "compile_wall_s": meta["wall_s"],
                  "G4_oracle": bool(xchk.get("passed")), "check": xchk.get("check") or {"error": xchk.get("error")},
                  "chose": xla_summary(meta["program"]) if meta["program"] else {}}
    metas = {"xla": meta} if xchk.get("passed") else {}
    # the family's other sides (G1 is the wrapper build; G2 the oracle)
    listed = list_sides(fam, eb)
    rec["not_built"] = listed["not_built"]
    kinds, rec["sides"] = {"xla": "compiler"}, {}
    for name, info in listed["sides"].items():
        m = ref_meta(fam, name, info, case_dir, eb)
        chk = check_ref(a.wid, fam, name, case_dir, m, eb, a.run_timeout)
        rec["sides"][name] = dict(info, oracle_passed=chk["passed"], check=chk["check"])
        kinds[name] = info["kind"]
        if chk["passed"]:
            metas[name] = m
    order = [s for s in ["xla"] + sorted(n for n, k in kinds.items() if k == "expert") + sorted(n for n, k in kinds.items() if k not in ("expert", "compiler")) if s in metas]
    rec["timing"] = {}
    if kind == "scaled":
        rec["timing_skipped"] = "correctness-only kind (scaled adverse inputs)"
    elif len(order) < 2:
        rec["timing_skipped"] = "fewer than two sides passed the oracle"
    else:
        counts = {s: RW.count_side(a.wid + "#" + s, case_dir, metas[s]) for s in order}
        rec["kernels_per_call"] = {s: counts[s].get("k") for s in order}
        bad = [s for s in order if not counts[s]["ok"]]
        order = [s for s in order if s not in bad]
        if bad:
            rec["count_failed"] = bad
        if C.timing_backend() == "wall":
            modes = ["warm"]
        else:
            modes = ["cold"] + (["warm"] if max((counts[s]["k"] or 1) for s in order) > 1 or case.get("bytes_min", 0) <= C.warm_bytes() else [])
        wdir = os.path.join(a.out, "runs", C.safe(a.wid))
        for mode in modes:
            got = {}
            for half, seq in (("a", order), ("b", list(reversed(order)))):
                for s in seq:
                    t = RW.time_program(case_dir, metas[s], counts[s]["k"], counts[s]["setup"], mode, os.path.join(wdir, f"{mode}_{half}_{s}"))
                    C.append_jsonl(os.path.join(wdir, "timing_raw.jsonl"), {"mode": mode, "half": half, "side": s,
                                                                            **{k: v for k, v in t.items() if k != "per_kernel_us"}})
                    got[(half, s)] = t
            ok = [s for s in order if got[("a", s)]["ok"] and got[("b", s)]["ok"]]
            rec["timing"][mode] = {"halves": {s: {h: got[(h, s)]["per_call_us"] for h in ("a", "b")} for s in ok},
                                   "failed": [s for s in order if s not in ok], "order_a": order}
        first = modes[0]
        rec["ratios_" + first] = label_shape(rec["timing"][first]["halves"], kinds)
        if "warm" in rec["timing"] and first != "warm":
            w = label_shape(rec["timing"]["warm"]["halves"], kinds)
            rec["ratios_warm"] = w
            if w.get("label") != rec["ratios_cold"].get("label"):
                rec["label_depends_on_cache_state"] = True
    rec["utc_end"] = C.utc()
    C.write_json_new(dest, rec)
    C.append_jsonl(os.path.join(a.out, "ledger.jsonl"), {"kind": "pair", "wid": a.wid, "sides": order, "xla_G3": rec["xla"]["G3_compile"],
                                                        "xla_G4": rec["xla"]["G4_oracle"], "label": (rec.get("ratios_cold") or rec.get("ratios_warm") or {}).get("label")})
    r = rec.get("ratios_cold") or rec.get("ratios_warm") or {}
    print(json.dumps({"wid": a.wid, "xla": {"G3": rec["xla"]["G3_compile"], "G4": rec["xla"]["G4_oracle"], "chose": rec["xla"]["chose"]},
                      "sides": {k: v["oracle_passed"] for k, v in rec["sides"].items()}, "not_built": [x["side"] for x in rec["not_built"]],
                      "t_us": {k: round(v, 2) for k, v in (r.get("t_us") or {}).items()},
                      "r_fast": r.get("r_fast_cold"), "r_expert": r.get("r_expert_cold"), "label": r.get("label"),
                      "timing_skipped": rec.get("timing_skipped")}))
    return 0


def geomean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def table(a):
    pdir = os.path.join("rounds", a.round, "pairing")
    recs = [C.load_json(p) for p in sorted(glob.glob(os.path.join(pdir, "records", "*.json")))]
    fams = {}
    for r in recs:
        fams.setdefault(r["family"], []).append(r)
    out = []
    for fam, rs in sorted(fams.items()):
        timed = [r for r in rs if r["kind"] == "normal" and (r.get("ratios_cold") or {}).get("r_fast_cold")]
        labels = [r["ratios_cold"]["label"] for r in timed]
        xla_ok = [r for r in rs if r["xla"]["G4_oracle"]]
        experts = sorted({s for r in rs for s, v in r["sides"].items() if v["kind"] == "expert"})
        e_ok = {s: sum(1 for r in rs if r["kind"] == "normal" and r["sides"].get(s, {}).get("oracle_passed")) for s in experts}
        if not xla_ok:
            status, outcome = "capability_gap", None
        elif len(timed) >= 3 and experts and max(e_ok.values()) >= 3:
            status = "paired"
            outcome = ("gap, readable" if "gap, readable" in labels else "gap, unreadable" if "gap, unreadable" in labels
                       else "XLA fastest" if all(x == "XLA fastest" for x in labels) else "parity")
        else:
            status, outcome = "incomplete", None
        out.append({"family": fam, "status": status, "outcome": outcome,
                    "status_note": None if status == "paired" else ("XLA fails the compile or the oracle on every shape" if status == "capability_gap"
                                                                   else "fewer than 3 timed shapes, or no expert passed G1 and G2 on 3 shapes"),
                    "experts_G2_shapes": e_ok, "not_built": sorted({x["side"] for r in rs for x in r["not_built"]}),
                    "geomean_r_fast_cold": geomean([r["ratios_cold"]["r_fast_cold"] for r in timed]),
                    "geomean_r_expert_cold": geomean([r["ratios_cold"].get("r_expert_cold") for r in timed]),
                    "label_depends_on_cache_state": any(r.get("label_depends_on_cache_state") for r in rs),
                    "shapes": [{"wid": r["wid"], "shape": r["shape"], "kind": r["kind"], "G3_xla_compile": r["xla"]["G3_compile"],
                                "G4_xla_oracle": r["xla"]["G4_oracle"], "xla_chose": r["xla"]["chose"],
                                "refs_oracle": {s: v["oracle_passed"] for s, v in r["sides"].items()},
                                "kernels_per_call": r.get("kernels_per_call"), **{k: r[k] for k in ("ratios_cold", "ratios_warm") if k in r}}
                               for r in rs]})
    doc = {"written_by": "tools/pair.py table", "round": a.round, "utc": C.utc(), "gpu": C.experiment()["target"]["gpu"],
           "definitions": "references/EXPERT_EVIDENCE.md section 3", "families": out}
    dest = os.path.join(pdir, "pairing_table.json")
    with open(dest + ".tmp", "w") as f:
        json.dump(doc, f, indent=1)
    os.replace(dest + ".tmp", dest)
    print(json.dumps({"families": {x["family"]: [x["status"], x["outcome"]] for x in out}, "table": dest}))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("wid")
    r.add_argument("--xla", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--compile-timeout", type=int, default=C.experiment()["model_suite"]["eligibility"]["compile_timeout_s"])
    r.add_argument("--run-timeout", type=int, default=1800)
    t = sub.add_parser("table")
    t.add_argument("round")
    a = ap.parse_args(argv)
    return run(a) if a.cmd == "run" else table(a)


if __name__ == "__main__":
    sys.exit(main())
