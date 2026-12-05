#!/usr/bin/env python3
"""Evaluate merge-gate conditions M1-M6 for one candidate (references/MERGE_GATE.md).

M7 (user approval) is never decided here. The script checks numbers and record
completeness only; it cannot prove that tests really ran or that an oracle is right.

Usage:
  evaluate_gate.py CANDIDATE_DIR --config config/experiment.json [--gate-run N] \
      [--known-regressions known_regressions.json] [--json OUT]

Gate run N > 1 re-evaluates an unchanged candidate after a recorded rule change (PROTOCOL section 2):
freeze.json and build_and_tests/ still come from CANDIDATE_DIR, everything else from
CANDIDATE_DIR/gate_runN/, which must hold gate_run.json.

Files read from CANDIDATE_DIR:
  freeze.json                    required; written when the candidate is frozen
  build_and_tests/summary.json   {"steps": [{"name", "command", "exit_code", "log", "utc"}]}  (M1: gate
                                 steps, run after the freeze; s6_dev/build_and_tests/ holds the dev steps)
Files read from CANDIDATE_DIR, or from CANDIDATE_DIR/gate_runN/ for gate run N > 1:
  workloads.json                 {"<wid>": {"family", "tier": "train|eval|validation|cumulative|model",
                                            "kind": "kernel|model", "changed": bool,
                                            "timed": bool}}   (identity check; timed defaults to true,
                                                               false for correctness-only kinds)
  correctness.json               {"<wid>": {"passed": bool, "known_failure_at_vr": bool,
                                            "failed_at_vr": bool}}                      (M2)
  timing/*.json                  one record per workload and mode (format below)
  remeasure/*.json               same format: fresh runs of flagged workloads             (M5 noise rule)
  review.json                    optional {"<key>": {"explained": bool, "evidence": [...]}}  (M6)

M4 computes both conditions every time (MERGE_GATE sections 2 and 7): the speed condition and the
capability condition (eval workloads that fail at v_r and pass now). It passes when either holds.
A capability.json from earlier rules is ignored and reported.

Timing record:
  {"workload": "<wid>", "mode": "cold" | "warm",
   "halves": {"a": {"v1": [us, ...], "vr": [...], "cand": [...]}, "b": {...}},
   "reduced": {"<side>": {"samples_us": [us, us, us], ...}},      # optional, MEASUREMENT.md section 7
   "lower_bounds": {"<side>": {"us": us, ...}},                    # optional, MEASUREMENT.md section 8
   "untimed": {"<side>": "<reason>"},                              # optional
   "dispatches": {"<name>": {"a": {"v1": [...], "vr": [...], "cand": [...]}, "b": {...}}},  # models, optional
   "timing_backend": "ncu" | "wall", "ncu_clock_control": "none" | "base"}   # written by run_workload.py
  Every side appears in both halves, or in exactly one of reduced, lower_bounds or untimed.
  All timing and remeasure records of one gate run must name the same timing_backend and
  ncu_clock_control (MEASUREMENT.md section 11); the result reports them as timing_conditions.
  A side with reduced samples is estimated by their median; a side with a lower bound only gives
  a ratio bound (MERGE_GATE sections 2 and 3).

known_regressions.json:
  {"entries": [{"key": "<wid>" or "<wid>::<dispatch>", "ratio_vs_v1": float, ...}]}
"""
import argparse
import glob
import json
import math
import os
import random
import sys

SIDES = ("v1", "vr", "cand")
PASS, FAIL, NEED, TUNING = "PASS", "FAIL", "NEEDS_EVIDENCE", "TUNING_ONLY"


def load(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path) as f:
        return json.load(f)


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        raise ValueError("median of empty list")
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def geomean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def bootstrap_ci(values, level, resamples, seed):
    rng = random.Random(seed)
    n = len(values)
    stats = sorted(geomean([values[rng.randrange(n)] for _ in range(n)]) for _ in range(resamples))
    lo_i = int(math.floor((1 - level) / 2 * resamples))
    hi_i = min(resamples - 1, int(math.ceil((1 - (1 - level) / 2) * resamples)) - 1)
    return stats[lo_i], stats[hi_i]


def check_halves(h, where):
    for half in ("a", "b"):
        for s in SIDES:
            if not h.get(half, {}).get(s):
                raise ValueError(f"{where}: half {half} side {s} has no samples")


def side_samples(rec, s):
    """How side s is timed in a record: full (both ABBA halves), reduced (median of the reduced
    samples), lower_bound (the value is a lower bound, not an estimate), or None (untimed)."""
    h = rec.get("halves", {})
    if h.get("a", {}).get(s) and h.get("b", {}).get(s):
        return {"kind": "full", "a": h["a"][s], "b": h["b"][s], "value": median(h["a"][s] + h["b"][s])}
    r = rec.get("reduced", {}).get(s)
    if r and r.get("samples_us"):
        return {"kind": "reduced", "value": median(r["samples_us"])}
    lb = rec.get("lower_bounds", {}).get(s)
    if lb and lb.get("us", 0) > 0:
        return {"kind": "lower_bound", "value": lb["us"]}
    return None


def check_record(rec, where):
    for s in SIDES:
        in_halves = bool(rec.get("halves", {}).get("a", {}).get(s)) + bool(rec.get("halves", {}).get("b", {}).get(s))
        other = [k for k in ("reduced", "lower_bounds", "untimed") if s in rec.get(k, {})]
        if in_halves == 1:
            raise ValueError(f"{where}: side {s} has samples in one ABBA half only")
        if in_halves + len(other) == 0:
            raise ValueError(f"{where}: side {s} has no samples, no lower bound and no untimed reason")
        if in_halves and other or len(other) > 1:
            raise ValueError(f"{where}: side {s} is recorded more than once ({['halves'] * bool(in_halves) + other})")


def load_timing(directory):
    out = {}
    for p in sorted(glob.glob(os.path.join(directory, "*.json"))):
        rec = load(p)
        key = (rec["workload"], rec["mode"])
        if key in out:
            raise ValueError(f"duplicate timing record for {key} in {directory}")
        check_record(rec, p)
        for name, h in rec.get("dispatches", {}).items():
            check_halves(h, f"{p} dispatch {name}")
        rec["_path"] = p
        out[key] = rec
    return out


def timing_conditions(*record_sets):
    """What the times of one gate run were taken under: the timing backend and ncu's clock control.
    One gate run has one condition. On the A100 the GPU clock sets the kernel time (references/
    MEASUREMENT.md section 11), so ratios taken under different clock settings do not belong in one
    geomean, and a re-measurement under another setting does not repeat the first measurement."""
    seen = {}
    for recs in record_sets:
        for rec in recs.values():
            seen.setdefault((rec.get("timing_backend"), rec.get("ncu_clock_control")), []).append(rec["_path"])
    if len(seen) > 1:
        raise ValueError("the timing records of one gate run were taken under different conditions "
                         "(timing_backend, ncu_clock_control): "
                         + "; ".join(f"{c}: {len(ps)} records, for example {ps[0]}" for c, ps in sorted(seen.items(), key=str)))
    backend, clock = next(iter(seen), (None, None))
    return {"timing_backend": backend, "ncu_clock_control": clock, "records": sum(len(ps) for ps in seen.values())}


class Ratios:
    """cand/ref for one timing record, or for one dispatch's halves.

    kind "full": both sides in both halves; per-half ratios kept for the noise rule.
    kind "reduced": a side was timed with the reduced protocol; one overall ratio of medians.
    kind "upper_bound": ref has only a lower bound, so `overall` is an upper bound on cand/ref.
    Raises ValueError when cand or ref is untimed, or cand has only a lower bound."""

    def __init__(self, rec, ref):
        rec = rec if "halves" in rec else {"halves": rec}
        c, r = side_samples(rec, "cand"), side_samples(rec, ref)
        if c is None or r is None or c["kind"] == "lower_bound":
            raise ValueError(f"no usable cand/{ref} times")
        self.cand_med, self.ref_med = c["value"], r["value"]
        self.overall = self.cand_med / self.ref_med
        full = [side_samples(rec, s) for s in SIDES]
        self.spread = max([abs(median(x["a"]) - median(x["b"])) for x in full if x and x["kind"] == "full"] or [0.0])
        if c["kind"] == r["kind"] == "full":
            self.kind = "full"
            self.half = [median(c["a"]) / median(r["a"]), median(c["b"]) / median(r["b"])]
        elif r["kind"] == "lower_bound":
            self.kind, self.half = "upper_bound", None
        else:
            self.kind, self.half = "reduced", [self.overall]


def why_untimed(rec, ref):
    """Why a record gives no cand/ref ratio: "cand" (cand failed or timed out: an M2 matter),
    "ref_failed" (ref failed its check, so it has no time and no claim is made against it,
    MERGE_GATE section 7), or "unknown"."""
    c = side_samples(rec, "cand")
    if c is None or c["kind"] == "lower_bound":
        return "cand"
    if str(rec.get("untimed", {}).get(ref, "")).startswith("check failed"):
        return "ref_failed"
    return "unknown"


def flagged(rec, ref, thr):
    """Noise rule, MERGE_GATE section 3: above thr in both halves (with a reduced side: the overall
    ratio), plus a resolution floor under 10 us. A ratio that is only an upper bound is never
    flagged here; m5 handles it."""
    r = Ratios(rec, ref)
    if r.kind == "upper_bound" or not all(x > thr for x in r.half):
        return False, r
    if r.ref_med < 10.0:
        floor = max(0.5, 2.0 * r.spread)
        if r.cand_med - r.ref_med <= floor:
            return False, r
    return True, r


def m1(cdir):
    """Gate steps only, all run after the freeze; a failed gate step stays a failure (MERGE_GATE section 1).
    Development steps in s6_dev/build_and_tests/ are reported, never gated."""
    s = load(os.path.join(cdir, "build_and_tests", "summary.json"))
    dev = load(os.path.join(cdir, "s6_dev", "build_and_tests", "summary.json"), {"steps": []})
    info = {"dev_steps": len(dev["steps"]), "dev_failed_steps": [st["name"] for st in dev["steps"] if st.get("exit_code") != 0]}
    if not s or not s.get("steps"):
        return {"status": NEED, "reason": "build_and_tests/summary.json missing or empty", **info}
    frozen = (load(os.path.join(cdir, "freeze.json")) or {}).get("frozen_utc")
    early = [st["name"] for st in s["steps"] if frozen and st.get("utc") and st["utc"] < frozen]
    bad = [st["name"] for st in s["steps"] if st.get("exit_code") != 0]
    st = FAIL if bad else (NEED if early else PASS)
    return {"status": st, "steps": len(s["steps"]), "failed_steps": bad, "before_freeze": early, **info}


def m2(workloads, corr):
    missing, failed, known, also_vr = [], [], [], []
    for wid in workloads:
        c = corr.get(wid)
        if c is None:
            missing.append(wid)
        elif not c.get("passed"):
            if c.get("known_failure_at_vr"):
                known.append(wid)
            elif c.get("failed_at_vr"):  # also fails at v_r in this gate run, e.g. a newly opened eval shape
                also_vr.append(wid)
            else:
                failed.append(wid)
    st = FAIL if failed else (NEED if missing else PASS)
    return {"status": st, "n": len(workloads), "new_failures": failed, "known_failures_excluded": known,
            "failing_at_vr_excluded": also_vr, "missing": missing}


def m3(workloads, cfg):
    changed = {w: v for w, v in workloads.items() if v.get("changed")}
    fams = sorted({v["family"] for v in changed.values() if v.get("kind") == "kernel"})
    eval_shapes = sorted(w for w, v in changed.items() if v.get("tier") == "eval" and v.get("kind") == "kernel")
    ok = len(fams) >= cfg["reach_min_families"] or len(eval_shapes) >= cfg["reach_min_eval_shapes"]
    return {"status": PASS if ok else TUNING, "changed_families": fams, "changed_eval_shapes": len(eval_shapes),
            "changed_workloads": len(changed), "unchanged_workloads": len(workloads) - len(changed)}


def m4(workloads, corr, cold, cfg):
    """Both conditions by a fixed rule (MERGE_GATE sections 2 and 7): PASS when either holds; otherwise FAIL
    when the speed condition was measured (n >= 5) and failed, else NEEDS_EVIDENCE."""
    need = cfg["capability_path_min_new_passing_eval_workloads"]
    new = sorted(w for w, v in workloads.items() if v.get("tier") == "eval" and v.get("kind") == "kernel"
                 and corr.get(w, {}).get("passed") and corr.get(w, {}).get("failed_at_vr"))
    cap = {"status": PASS if len(new) >= need else FAIL, "new_passing_eval": new, "required": need}
    speed = speed_condition(workloads, corr, cold, cfg)
    st = PASS if PASS in (cap["status"], speed["status"]) else (FAIL if speed["status"] == FAIL else NEED)
    out = {"status": st, "passed_by": [n for n, c in (("speed", speed), ("capability", cap)) if c["status"] == PASS],
           "speed_status": speed["status"], "capability": cap}
    out.update({k: v for k, v in speed.items() if k != "status"})
    return out


def speed_condition(workloads, corr, cold, cfg):
    targets = sorted(w for w, v in workloads.items()
                     if v.get("changed") and v.get("timed", True) and v.get("tier") == "eval" and v.get("kind") == "kernel")
    ratios, no_claim = {}, {w: "cand" for w in targets if corr.get(w, {}).get("passed") is False}  # cand failed: M2
    for w in [t for t in targets if t not in no_claim]:
        try:
            ratios[w] = Ratios(cold[(w, "cold")], "vr") if (w, "cold") in cold else None
        except ValueError:
            ratios[w] = None
            why = why_untimed(cold[(w, "cold")], "vr")
            if why != "unknown":
                no_claim[w] = why  # no speed claim either way: M2 or the capability record covers it
    targets = [w for w in targets if w not in no_claim]
    untimed = [w for w in targets if ratios[w] is None]
    if untimed:
        return {"status": NEED, "reason": "changed eval workloads without usable cold timing", "untimed": untimed}
    if len(targets) < 5:
        return {"status": NEED, "reason": f"only {len(targets)} changed eval workloads; CI not meaningful", "n": len(targets)}
    sp = {w: 1.0 / ratios[w].overall for w in targets}
    vals = list(sp.values())
    g = geomean(vals)
    lo, hi = bootstrap_ci(vals, cfg["aggregate_ci_level"], cfg["bootstrap_resamples"], cfg["bootstrap_seed"])
    ok = g >= cfg["aggregate_geomean_min"] and lo > cfg["aggregate_ci_lower_min"]
    # A v_r lower bound makes that speedup a lower bound, so G and its CI are conservative (MERGE_GATE section 2).
    return {"status": PASS if ok else FAIL, "n": len(vals), "geomean": g, "ci": [lo, hi],
            "speedup_vs_vr": sp, "speedup_lower_bounds": [w for w in targets if ratios[w].kind == "upper_bound"],
            "reduced_protocol": [w for w in targets if ratios[w].kind == "reduced"], "no_speed_claim": no_claim}


def m5(workloads, cold, warm, remeasure, cfg, corr=None):
    thr = {"vr": cfg["max_slowdown_vs_previous"], "v1": cfg["max_slowdown_vs_v1"]}
    corr = corr or {}
    targets = sorted(w for w, v in workloads.items() if v.get("changed") and v.get("timed", True))
    exempt = [f"{w} (cand failed: M2)" for w in targets if corr.get(w, {}).get("passed") is False]
    targets = [w for w in targets if corr.get(w, {}).get("passed") is not False]
    missing = [w for w in targets if (w, "cold") not in cold]
    reproduced, cleared, pending, warm_review = [], [], [], []
    bounded_ok, bounded_open, no_times = [], [], []
    worst = {"vr": (0.0, None), "v1": (0.0, None)}
    for w in targets:
        if (w, "cold") not in cold:
            continue
        rec = cold[(w, "cold")]
        cold_flag = False
        for ref in ("vr", "v1"):
            try:
                f, r = flagged(rec, ref, thr[ref])
            except ValueError:
                why = why_untimed(rec, ref)
                (exempt if why != "unknown" else no_times).append(f"{w} vs {ref}" + (f" ({why})" if why != "unknown" else ""))
                continue
            if r.kind == "upper_bound":
                # ref timed out: the ratio is at most r.overall (MERGE_GATE section 3)
                (bounded_ok if r.overall <= thr[ref] else bounded_open).append(f"{w} vs {ref}")
                continue
            if r.overall > worst[ref][0]:
                worst[ref] = (r.overall, w)
            if not f:
                continue
            cold_flag = True
            again = remeasure.get((w, "cold"))
            if again is None:
                pending.append(f"{w} vs {ref}")
            elif flagged(again, ref, thr[ref])[0]:
                reproduced.append(f"{w} vs {ref}")
            else:
                cleared.append(f"{w} vs {ref}")
        wrec = warm.get((w, "warm"))
        if wrec is not None and not cold_flag:
            for ref in ("vr", "v1"):
                try:
                    if flagged(wrec, ref, thr[ref])[0]:
                        warm_review.append(f"{w}::warm vs {ref}")
                except ValueError:
                    pass  # a side without warm samples (reduced protocol or run timeout): cold only
    # A cand that failed or timed out is an M2 matter; a ref without times cannot bound the ratio.
    st = FAIL if reproduced else (NEED if (pending or missing or bounded_open or no_times) else PASS)
    return {"status": st, "timed": len(targets) - len(missing), "untimed_changed": missing,
            "reproduced": reproduced, "cleared_by_remeasure": cleared, "pending_remeasure": pending,
            "warm_only_for_review": warm_review, "bounded_by_lower_bound_ok": bounded_ok,
            "bounded_by_lower_bound_open": bounded_open, "no_usable_times": no_times, "no_claim_failed_side": exempt,
            "worst_vs_vr": {"ratio": worst["vr"][0], "workload": worst["vr"][1]},
            "worst_vs_v1": {"ratio": worst["v1"][0], "workload": worst["v1"][1]}}


def m6(workloads, cold, m5res, review, known, cfg):
    thr = cfg["max_slowdown_vs_previous"]
    slow_models = {x.split(" vs ")[0] for x in m5res["reproduced"]}
    needs, ok = [], []
    for (w, mode), rec in cold.items():
        if workloads.get(w, {}).get("kind") != "model" or w in slow_models:
            continue
        for name, h in rec.get("dispatches", {}).items():
            if all(x > thr for x in Ratios(h, "vr").half):
                key = f"{w}::{name}"
                (ok if review.get(key, {}).get("explained") else needs).append(key)
    for key in m5res["warm_only_for_review"]:
        k = key.split(" vs ")[0]
        (ok if review.get(k, {}).get("explained") else needs).append(k)
    worsened, unmeasured = [], []
    for e in known.get("entries", []):
        key, limit = e["key"], e["ratio_vs_v1"] * cfg["known_regression_max_worsening"]
        wid, _, disp = key.partition("::")
        if not workloads.get(wid, {}).get("changed"):
            continue  # identical code: the recorded ratio carries over
        rec = cold.get((wid, "cold"))
        h = (rec or {}).get("dispatches", {}).get(disp) if disp else rec
        try:
            r = Ratios(h, "v1") if h is not None else None
        except ValueError:
            r = None
        if r is None or (r.kind == "upper_bound" and r.overall > limit):
            unmeasured.append(key)  # an upper bound above the limit decides nothing
        elif r.overall > limit:
            worsened.append(key)
    st = FAIL if worsened else (NEED if (needs or unmeasured) else PASS)
    return {"status": st, "reviewed_ok": sorted(set(ok)), "needs_review": sorted(set(needs)),
            "known_regressions_worsened": worsened, "known_regressions_unmeasured": unmeasured}


def gate_dir(cdir, gate_run):
    if gate_run == 1:
        return cdir
    g = os.path.join(cdir, f"gate_run{gate_run}")
    if not os.path.exists(os.path.join(g, "gate_run.json")):
        raise SystemExit(f"{g}/gate_run.json missing: a repeated gate run must record why (PROTOCOL section 2)")
    return g


def evaluate(cdir, cfg_all, known_path=None, gate_run=1):
    cfg = cfg_all["merge_gate"]
    if not os.path.exists(os.path.join(cdir, "freeze.json")):
        raise SystemExit(f"{cdir}/freeze.json missing: the candidate must be frozen before evaluation")
    gdir = gate_dir(cdir, gate_run)
    workloads = load(os.path.join(gdir, "workloads.json"), {})
    corr = load(os.path.join(gdir, "correctness.json"), {})
    timing = load_timing(os.path.join(gdir, "timing"))
    remeasure = load_timing(os.path.join(gdir, "remeasure"))
    conditions = timing_conditions(timing, remeasure)
    cold = {k: v for k, v in timing.items() if k[1] == "cold"}
    warm = {k: v for k, v in timing.items() if k[1] == "warm"}
    review = load(os.path.join(gdir, "review.json"), {})
    known = load(known_path, {"entries": []}) if known_path else {"entries": []}
    res = {"candidate": cdir, "gate_run": gate_run, "gate_dir": gdir, "freeze": load(os.path.join(cdir, "freeze.json"))}
    if os.path.exists(os.path.join(gdir, "capability.json")):
        res["capability_json_ignored"] = "M4 computes both conditions by a fixed rule (MERGE_GATE section 7)"
    res["M1"] = m1(cdir)
    res["M2"] = m2(workloads, corr) if workloads else {"status": NEED, "reason": "workloads.json missing"}
    res["M3"] = m3(workloads, cfg)
    res["M4"] = m4(workloads, corr, cold, cfg)
    res["M5"] = m5(workloads, cold, warm, remeasure, cfg, corr)
    res["M6"] = m6(workloads, cold, res["M5"], review, known, cfg)
    res["M7"] = {"status": "PENDING_USER"}
    res["timing_conditions"] = conditions
    # HP-7 (MEASUREMENT.md section 7): reduced samples whose process wall exceeds the kernel sum. Reported for the
    # decision, never gated.
    res["timing_warnings"] = sorted(f"{w} {s}: reduced samples miss {max(r['unaccounted_s']):.1f} s of process wall"
                                    for (w, _), rec in cold.items() for s, r in rec.get("reduced", {}).items()
                                    if r.get("wall_mismatch"))
    sts = [res[m]["status"] for m in ("M1", "M2", "M3", "M4", "M5", "M6")]
    # FAIL first; a reach below M3 makes the candidate tuning, whatever else is missing.
    if FAIL in sts:
        res["decision"] = "REJECT"
    elif TUNING in sts:
        res["decision"] = "TUNING_ONLY"
    elif NEED in sts:
        res["decision"] = "NEEDS_EVIDENCE"
    else:
        res["decision"] = "ELIGIBLE_FOR_HUMAN_REVIEW"
    return res


def timing_taken(c):
    if not c or not c["records"]:
        return "no timing records"
    clock = f", ncu --clock-control {c['ncu_clock_control']}" if c["ncu_clock_control"] else ""
    return f"{c['records']} records, backend {c['timing_backend'] or 'not recorded'}{clock}"


def summary(res):
    m4r = res["M4"]
    if "geomean" in m4r:
        m4s = f"speed {m4r['speed_status']}: G = {m4r['geomean']:.3f} (95% CI {m4r['ci'][0]:.3f}-{m4r['ci'][1]:.3f}, n = {m4r['n']}) vs v_r"
        if m4r.get("speedup_lower_bounds") or m4r.get("reduced_protocol"):
            m4s += (f"; {len(m4r['reduced_protocol'])} reduced-protocol, "
                    f"{len(m4r['speedup_lower_bounds'])} lower-bound speedups (G is then conservative)")
    else:
        m4s = f"speed {m4r['speed_status']}: {m4r.get('reason', '')}"
    cap = m4r["capability"]
    m4s += f"; capability {cap['status']}: {len(cap['new_passing_eval'])} of {cap['required']} eval workloads newly pass"
    m5r = res["M5"]
    return "\n".join([
        f"M1 build/tests:  {res['M1']['status']}",
        f"M2 correctness:  {res['M2']['status']}  new failures {len(res['M2'].get('new_failures', []))}, "
        f"excluded: known at v_r {len(res['M2'].get('known_failures_excluded', []))}, "
        f"failing at v_r in this run {len(res['M2'].get('failing_at_vr_excluded', []))}",
        f"M3 reach:        {res['M3']['status']}  families {res['M3']['changed_families']}, eval shapes {res['M3']['changed_eval_shapes']}",
        f"M4 aggregate:    {m4r['status']}  {m4s}",
        f"M5 hard limit:   {m5r['status']}  worst vs v_r {m5r['worst_vs_vr']['ratio']:.3f} ({m5r['worst_vs_vr']['workload']}), "
        f"worst vs v1 {m5r['worst_vs_v1']['ratio']:.3f} ({m5r['worst_vs_v1']['workload']}); "
        f"reproduced {len(m5r['reproduced'])}, pending {len(m5r['pending_remeasure'])}, "
        f"bounded ok {len(m5r['bounded_by_lower_bound_ok'])}, bounded open {len(m5r['bounded_by_lower_bound_open'])}",
        f"M6 review:       {res['M6']['status']}  needs review {len(res['M6']['needs_review'])}, "
        f"known regressions worsened {len(res['M6']['known_regressions_worsened'])}",
        f"Timing taken:    {timing_taken(res.get('timing_conditions'))}",
        f"Timing warnings: {len(res.get('timing_warnings', []))}"
        + "".join(f"\n  {x}" for x in res.get("timing_warnings", [])),
        f"Decision:        {res['decision']}  (M7: the user decides)"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("candidate_dir")
    ap.add_argument("--config", required=True)
    ap.add_argument("--gate-run", type=int, default=1)
    ap.add_argument("--known-regressions")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    res = evaluate(a.candidate_dir, load(a.config), a.known_regressions, a.gate_run)
    if a.json:
        if os.path.exists(a.json):
            raise SystemExit(f"{a.json} exists; gate results are not overwritten (write a new file)")
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)
    print(summary(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
