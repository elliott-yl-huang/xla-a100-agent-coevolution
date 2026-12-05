"""Unit tests for evaluate_gate.py, suite.py and register_version.py. Standard library only.

Run: python3 -m unittest discover -s tools/tests -v
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TOOLS)
import build_and_test as BT  # noqa: E402
import evaluate_gate as G  # noqa: E402
import register_version as RV  # noqa: E402
import score_ir_change as SC  # noqa: E402
import suite as S  # noqa: E402

with open(os.path.join(os.path.dirname(TOOLS), "config", "experiment.json")) as _f:
    CFG = json.load(_f)


def wjson(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f)


def wtext(path, text):
    with open(path, "w") as f:
        f.write(text)


def samples(base, n=10, eps=0.002):
    # deterministic small spread around base
    return [base * (1 + eps * ((i % 5) - 2)) for i in range(n)]


def rec(w, v1, vr, cand, mode="cold", dispatches=None):
    r = {"workload": w, "mode": mode,
         "halves": {h: {"v1": samples(v1), "vr": samples(vr), "cand": samples(cand)} for h in ("a", "b")}}
    if dispatches:
        r["dispatches"] = {k: {h: {"v1": samples(a), "vr": samples(b), "cand": samples(c)} for h in ("a", "b")}
                           for k, (a, b, c) in dispatches.items()}
    return r


def mixed(w, spec, mode="cold"):
    """A record with sides timed in different ways. spec: side -> ("full", base) | ("reduced", [us, ...])
    | ("lb", us) | ("untimed", reason)."""
    r = {"workload": w, "mode": mode, "halves": {"a": {}, "b": {}}, "reduced": {}, "lower_bounds": {}, "untimed": {}}
    for s, (kind, v) in spec.items():
        if kind == "full":
            for h in ("a", "b"):
                r["halves"][h][s] = samples(v)
        elif kind == "reduced":
            r["reduced"][s] = {"samples_us": v}
        elif kind == "lb":
            r["lower_bounds"][s] = {"us": v}
        else:
            r["untimed"][s] = v
    return r


class Cand:
    def __init__(self, tmp):
        self.d = os.path.join(tmp, "c1")
        for sub in ("timing", "remeasure", "build_and_tests"):
            os.makedirs(os.path.join(self.d, sub), exist_ok=True)
        self.w, self.c, self.n = {}, {}, 0
        self.put("freeze.json", {"candidate": "c1"})
        self.put("build_and_tests/summary.json", {"steps": [{"name": "build", "exit_code": 0, "log": "x"},
                                                            {"name": "lit", "exit_code": 0, "log": "y"}]})

    def put(self, rel, obj):
        with open(os.path.join(self.d, rel), "w") as f:
            json.dump(obj, f)

    def add(self, w, family, tier, kind="kernel", changed=True, passed=True, known=False, failed_at_vr=False,
            t=None, remeasure=None, warm=None, dispatches=None, raw=None, raw_remeasure=None):
        self.w[w] = {"family": family, "tier": tier, "kind": kind, "changed": changed}
        self.c[w] = {"passed": passed, "known_failure_at_vr": known, "failed_at_vr": failed_at_vr}
        for sub, r in (("timing", raw), ("remeasure", raw_remeasure)):
            if r:
                self.n += 1
                self.put(f"{sub}/{self.n}.json", mixed(w, r))
        if t:
            self.n += 1
            self.put(f"timing/{self.n}.json", rec(w, *t, dispatches=dispatches))
        if warm:
            self.n += 1
            self.put(f"timing/{self.n}.json", rec(w, *warm, mode="warm"))
        if remeasure:
            self.n += 1
            self.put(f"remeasure/{self.n}.json", rec(w, *remeasure))

    def run(self, known=None):
        self.put("workloads.json", self.w)
        self.put("correctness.json", self.c)
        kp = None
        if known is not None:
            kp = os.path.join(self.d, "known.json")
            with open(kp, "w") as f:
                json.dump({"entries": known}, f)
        return G.evaluate(self.d, CFG, kp)


def good_eval(c, n=6, gain=1.25):
    for i in range(n):
        fam = "famA" if i % 2 else "famB"
        c.add(f"{fam}/{100 + i}x64/normal", fam, "eval", t=(100, 100, 100 / gain))


class GateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.c = Cand(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_eligible(self):
        good_eval(self.c)
        r = self.c.run()
        self.assertEqual(r["M3"]["status"], "PASS")
        self.assertEqual(r["M4"]["status"], "PASS")
        self.assertGreater(r["M4"]["ci"][0], 1.0)
        self.assertEqual(r["decision"], "ELIGIBLE_FOR_HUMAN_REVIEW")

    def test_small_gain_rejected(self):
        good_eval(self.c, gain=1.01)
        r = self.c.run()
        self.assertEqual(r["M4"]["status"], "FAIL")
        self.assertEqual(r["decision"], "REJECT")

    def test_too_few_eval_workloads(self):
        good_eval(self.c, n=3)
        r = self.c.run()
        self.assertEqual(r["M3"]["status"], "PASS")  # two families
        self.assertEqual(r["M4"]["status"], "NEEDS_EVIDENCE")
        self.assertEqual(r["decision"], "NEEDS_EVIDENCE")

    def test_reach_below_bar_is_tuning(self):
        self.c.add("famA/100x64/normal", "famA", "eval", t=(100, 100, 50))
        self.c.add("famA/101x64/normal", "famA", "eval", t=(100, 100, 50))
        self.c.add("famB/9x9/normal", "famB", "train", changed=False)
        r = self.c.run()
        self.assertEqual(r["M3"]["status"], "TUNING_ONLY")
        self.assertEqual(r["decision"], "TUNING_ONLY")

    def test_regression_reproduced(self):
        good_eval(self.c)
        self.c.add("famC/7x7/normal", "famC", "cumulative", t=(100, 100, 108), remeasure=(100, 100, 108))
        r = self.c.run()
        self.assertEqual(r["M5"]["status"], "FAIL")
        self.assertEqual(r["decision"], "REJECT")

    def test_regression_cleared_by_remeasure(self):
        good_eval(self.c)
        self.c.add("famC/7x7/normal", "famC", "cumulative", t=(100, 100, 108), remeasure=(100, 100, 100.5))
        r = self.c.run()
        self.assertEqual(r["M5"]["status"], "PASS")
        # +8% exceeds both limits (v_r and v1 are equal here), so both comparisons are cleared
        self.assertEqual(r["M5"]["cleared_by_remeasure"], ["famC/7x7/normal vs vr", "famC/7x7/normal vs v1"])
        self.assertEqual(r["decision"], "ELIGIBLE_FOR_HUMAN_REVIEW")

    def test_flag_without_remeasure_needs_evidence(self):
        good_eval(self.c)
        self.c.add("famC/7x7/normal", "famC", "cumulative", t=(100, 100, 108))
        r = self.c.run()
        self.assertEqual(r["M5"]["status"], "NEEDS_EVIDENCE")
        self.assertEqual(r["decision"], "NEEDS_EVIDENCE")

    def test_resolution_floor_for_tiny_kernels(self):
        good_eval(self.c)
        self.c.add("famC/7x7/normal", "famC", "cumulative", t=(2.0, 2.0, 2.2))  # +10% but only 0.2 us
        r = self.c.run()
        self.assertEqual(r["M5"]["status"], "PASS")

    def test_slower_than_v1_but_not_vr(self):
        good_eval(self.c)
        self.c.add("famC/7x7/normal", "famC", "cumulative", t=(100, 104, 107), remeasure=(100, 104, 107))
        r = self.c.run()
        self.assertIn("famC/7x7/normal vs v1", r["M5"]["reproduced"])
        self.assertEqual(r["decision"], "REJECT")

    def test_warm_only_regression_goes_to_review(self):
        good_eval(self.c)
        self.c.add("famC/7x7/normal", "famC", "cumulative", t=(100, 100, 100), warm=(50, 50, 60))
        r = self.c.run()
        self.assertEqual(r["M5"]["status"], "PASS")
        self.assertIn("famC/7x7/normal::warm", r["M6"]["needs_review"])
        self.assertEqual(r["decision"], "NEEDS_EVIDENCE")

    def test_capability_path(self):
        for i in range(2):
            self.c.add(f"famD/{i + 1}x128/normal", "famD", "eval", failed_at_vr=True)
        self.c.add("famD/9x128/normal", "famD", "eval", changed=False)
        self.c.add("famA/5x5/normal", "famA", "cumulative", t=(100, 100, 100))
        self.c.put("capability.json", {"capability_path": False})  # earlier rules: ignored now
        r = self.c.run()
        self.assertEqual(r["M4"]["status"], "PASS")
        self.assertEqual(r["M4"]["passed_by"], ["capability"])
        self.assertEqual(r["M4"]["speed_status"], "NEEDS_EVIDENCE")
        self.assertIn("capability_json_ignored", r)

    # MERGE_GATE section 7: both conditions, fixed rule
    def test_m4_either_condition(self):
        good_eval(self.c, gain=1.01)  # speed measured on 6 workloads and failed
        self.assertEqual(self.c.run()["M4"]["status"], "FAIL")
        for i in range(2):
            self.c.add(f"famD/{i + 1}x128/normal", "famD", "eval", failed_at_vr=True,
                       raw={"v1": ("untimed", "check failed: x"), "vr": ("untimed", "check failed: x"), "cand": ("full", 50.0)})
        r = self.c.run()
        self.assertEqual((r["M4"]["status"], r["M4"]["passed_by"]), ("PASS", ["capability"]))
        self.assertEqual(r["M4"]["speed_status"], "FAIL")

    def test_training_failures_do_not_count_for_capability(self):
        good_eval(self.c, n=3)
        for i in range(3):
            self.c.add(f"famD/{i + 1}x128/normal", "famD", "train", failed_at_vr=True)
        r = self.c.run()
        self.assertEqual(r["M4"]["capability"]["new_passing_eval"], [])
        self.assertEqual(r["M4"]["status"], "NEEDS_EVIDENCE")

    def test_repeated_gate_run(self):
        good_eval(self.c)
        self.c.run()
        with self.assertRaises(SystemExit):  # gate_run2/gate_run.json missing
            G.evaluate(self.c.d, CFG, None, 2)
        g = os.path.join(self.c.d, "gate_run2")
        os.makedirs(os.path.join(g, "timing"))
        wjson(os.path.join(g, "gate_run.json"), {"reason": "rule change"})
        wjson(os.path.join(g, "workloads.json"), {"famA/1x1/normal": {"family": "famA", "tier": "eval", "kind": "kernel",
                                                                      "changed": True}})
        wjson(os.path.join(g, "correctness.json"), {"famA/1x1/normal": {"passed": True}})
        r = G.evaluate(self.c.d, CFG, None, 2)
        self.assertEqual(r["M1"]["status"], "PASS")  # build records of the unchanged candidate
        self.assertEqual(r["M3"]["changed_eval_shapes"], 1)  # everything else from gate_run2
        self.assertEqual(r["gate_dir"], g)

    def test_m1_gate_steps_only(self):
        good_eval(self.c)
        self.c.put("freeze.json", {"frozen_utc": "2026-11-24T01:00:00Z"})
        os.makedirs(os.path.join(self.c.d, "s6_dev", "build_and_tests"))
        self.c.put("s6_dev/build_and_tests/summary.json", {"steps": [{"name": "build_attempt1", "exit_code": 1}]})
        self.c.put("build_and_tests/summary.json", {"steps": [{"name": "build", "exit_code": 0, "utc": "2026-11-24T01:10:00Z"}]})
        r = self.c.run()
        self.assertEqual(r["M1"]["status"], "PASS")
        self.assertEqual(r["M1"]["dev_failed_steps"], ["build_attempt1"])
        self.c.put("build_and_tests/summary.json", {"steps": [{"name": "build", "exit_code": 0, "utc": "2026-11-24T00:10:00Z"}]})
        self.assertEqual(self.c.run()["M1"]["status"], "NEEDS_EVIDENCE")  # recorded before the freeze

    def test_dispatch_review_and_known_regressions(self):
        good_eval(self.c)
        self.c.add("model/Net", "model", "model", kind="model", t=(1000, 1000, 950),
                   dispatches={"d1": (100, 100, 115), "d2": (900, 900, 835)})
        r = self.c.run()
        self.assertEqual(r["M6"]["needs_review"], ["model/Net::d1"])
        self.assertEqual(r["decision"], "NEEDS_EVIDENCE")
        self.c.put("review.json", {"model/Net::d1": {"explained": True, "evidence": ["sweep.md"]}})
        self.assertEqual(self.c.run()["M6"]["status"], "PASS")
        r = self.c.run(known=[{"key": "model/Net::d1", "ratio_vs_v1": 1.05}])  # now 1.15 > 1.05 * 1.05
        self.assertEqual(r["M6"]["known_regressions_worsened"], ["model/Net::d1"])
        self.assertEqual(r["decision"], "REJECT")

    def test_correctness(self):
        good_eval(self.c)
        self.c.add("model/Old", "model", "model", kind="model", changed=False, passed=False, known=True)
        self.assertEqual(self.c.run()["M2"]["status"], "PASS")
        self.c.add("famE/3x3/normal", "famE", "cumulative", changed=False, passed=False)
        self.assertEqual(self.c.run()["decision"], "REJECT")

    def test_missing_build_log(self):
        good_eval(self.c)
        os.remove(os.path.join(self.c.d, "build_and_tests", "summary.json"))
        self.assertEqual(self.c.run()["M1"]["status"], "NEEDS_EVIDENCE")

    def test_not_frozen(self):
        good_eval(self.c)
        os.remove(os.path.join(self.c.d, "freeze.json"))
        with self.assertRaises(SystemExit):
            self.c.run()

    # MEASUREMENT.md sections 7 and 8; MERGE_GATE sections 2 and 3
    def test_slow_vr_reduced_protocol(self):
        slow = ("reduced", [5.0e8, 5.01e8, 4.99e8])  # 500 s per call at v1 = v_r
        for i in range(6):
            fam = "famA" if i % 2 else "famB"
            self.c.add(f"{fam}/{i + 1}x9/normal", fam, "eval", raw={"v1": slow, "vr": slow, "cand": ("full", 1000.0)})
        r = self.c.run()
        self.assertEqual(r["M4"]["status"], "PASS")
        self.assertEqual(len(r["M4"]["reduced_protocol"]), 6)
        self.assertAlmostEqual(r["M4"]["geomean"], 5.0e5, delta=1.0)
        self.assertEqual(r["M5"]["status"], "PASS")
        self.assertEqual(r["decision"], "ELIGIBLE_FOR_HUMAN_REVIEW")

    def test_reduced_regression_is_flagged_and_confirmed(self):
        good_eval(self.c)
        spec = {"v1": ("reduced", [1.0e8] * 3), "vr": ("reduced", [1.0e8] * 3), "cand": ("reduced", [1.1e8] * 3)}
        self.c.add("famC/7x7/normal", "famC", "cumulative", raw=spec)
        r = self.c.run()
        self.assertEqual(r["M5"]["pending_remeasure"], ["famC/7x7/normal vs vr", "famC/7x7/normal vs v1"])
        self.assertEqual(r["decision"], "NEEDS_EVIDENCE")
        self.c.add("famC/7x7/normal", "famC", "cumulative", raw_remeasure=spec)
        r = self.c.run()
        self.assertIn("famC/7x7/normal vs vr", r["M5"]["reproduced"])
        self.assertEqual(r["decision"], "REJECT")

    def test_timed_out_vr_gives_lower_bounds(self):
        lb = ("lb", 1.79e9)  # v_r hit the 1800 s run limit
        for i in range(6):
            fam = "famA" if i % 2 else "famB"
            self.c.add(f"{fam}/{i + 1}x9/normal", fam, "eval", failed_at_vr=True,
                       raw={"v1": lb, "vr": lb, "cand": ("full", 2000.0)})
        r = self.c.run()
        self.assertEqual(r["M2"]["status"], "PASS")
        self.assertEqual(r["M4"]["status"], "PASS")
        self.assertEqual(len(r["M4"]["speedup_lower_bounds"]), 6)
        self.assertEqual(len(r["M5"]["bounded_by_lower_bound_ok"]), 12)
        self.assertEqual(r["M5"]["status"], "PASS")

    def test_lower_bound_cannot_clear_a_slow_candidate(self):
        good_eval(self.c)
        self.c.add("famC/7x7/normal", "famC", "cumulative", failed_at_vr=True,
                   raw={"v1": ("lb", 1.0e9), "vr": ("lb", 1.0e9), "cand": ("reduced", [1.2e9] * 3)})
        r = self.c.run()
        self.assertEqual(r["M5"]["bounded_by_lower_bound_open"], ["famC/7x7/normal vs vr", "famC/7x7/normal vs v1"])
        self.assertEqual(r["M5"]["status"], "NEEDS_EVIDENCE")

    def test_failed_vr_has_no_speed_claim(self):
        good_eval(self.c)
        self.c.add("famD/3x3/normal", "famD", "eval", failed_at_vr=True,
                   raw={"v1": ("full", 300.0), "vr": ("untimed", "check failed: compile failed"), "cand": ("full", 200.0)})
        r = self.c.run()
        self.assertEqual(r["M4"]["no_speed_claim"], {"famD/3x3/normal": "ref_failed"})
        self.assertEqual(r["M4"]["n"], 6)
        self.assertEqual(r["M5"]["no_claim_failed_side"], ["famD/3x3/normal vs vr (ref_failed)"])
        self.assertEqual(r["M5"]["status"], "PASS")

    def test_failed_candidate_is_left_to_m2(self):
        good_eval(self.c)
        self.c.add("famC/7x7/normal", "famC", "cumulative", passed=False, failed_at_vr=True)  # no timing record
        r = self.c.run()
        self.assertEqual(r["M2"]["status"], "PASS")
        self.assertEqual(r["M5"]["no_claim_failed_side"], ["famC/7x7/normal (cand failed: M2)"])
        self.assertEqual(r["M5"]["status"], "PASS")

    def test_record_validation(self):
        good_eval(self.c)
        bad = rec("famC/7x7/normal", 100, 100, 100)
        del bad["halves"]["b"]["vr"]
        self.c.w["famC/7x7/normal"] = {"family": "famC", "tier": "cumulative", "kind": "kernel", "changed": True}
        self.c.c["famC/7x7/normal"] = {"passed": True}
        self.c.put("timing/bad.json", bad)
        with self.assertRaises(ValueError):
            self.c.run()
        bad["halves"]["a"].pop("vr")
        self.c.put("timing/bad.json", bad)
        with self.assertRaises(ValueError):  # no samples, no bound and no reason
            self.c.run()
        bad["untimed"] = {"vr": "check failed: x"}
        bad["lower_bounds"] = {"vr": {"us": 5.0}}
        self.c.put("timing/bad.json", bad)
        with self.assertRaises(ValueError):  # recorded twice
            self.c.run()

    def test_one_timing_condition_per_gate_run(self):
        good_eval(self.c)
        r = self.c.run()
        self.assertEqual(r["timing_conditions"], {"timing_backend": None, "ncu_clock_control": None, "records": 6})
        self.assertIn("Timing taken:    6 records, backend not recorded", G.summary(r))
        for i, p in enumerate(sorted(os.listdir(os.path.join(self.c.d, "timing")))):   # as run_workload.py writes them
            q = os.path.join(self.c.d, "timing", p)
            x = json.load(open(q))
            x.update({"timing_backend": "ncu", "ncu_clock_control": "base"})
            json.dump(x, open(q, "w"))
        r = self.c.run()
        self.assertEqual(r["timing_conditions"], {"timing_backend": "ncu", "ncu_clock_control": "base", "records": 6})
        self.assertIn("backend ncu, ncu --clock-control base", G.summary(r))
        self.assertEqual(r["decision"], "ELIGIBLE_FOR_HUMAN_REVIEW")
        # a re-measurement under another clock setting does not repeat the first measurement
        other = rec("famA/101x64/normal", 100, 100, 80)
        other.update({"timing_backend": "ncu", "ncu_clock_control": "none"})
        self.c.put("remeasure/other.json", other)
        with self.assertRaises(ValueError) as e:
            self.c.run()
        self.assertIn("different conditions", str(e.exception))
        self.assertIn("remeasure/other.json", str(e.exception))


FAKE_GEN = '''
def generate_eval(family, seed, n, exclude):
    out, k = [], 0
    while len(out) < n:
        k += 1
        s = (seed % 97 + k, 3)
        if (family, s) not in exclude:
            out.append({"shape": list(s), "kind": "normal"})
    return out
'''


class SuiteTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old = os.getcwd()
        os.chdir(self.tmp.name)
        os.makedirs("rounds/r01/candidates/c1")
        os.makedirs("gen")
        wtext("gen/fakegen.py", FAKE_GEN)
        sys.path.insert(0, os.path.join(self.tmp.name, "gen"))
        wjson("rounds/r01/manifest.json",
              {"round": "r01", "train": [{"family": "famA", "shape": [1, 3], "kind": "normal"}],
               "eval": {"families": ["famA", "famB"], "seed": 5, "shapes_per_family": 3}})
        os.makedirs("inputs")
        wjson("inputs/model_suite.json", {"models": [{"name": "Net"}]})

    def tearDown(self):
        os.chdir(self.old)
        sys.path.remove(os.path.join(self.tmp.name, "gen"))
        self.tmp.cleanup()

    def test_eval_sealed_until_frozen(self):
        with self.assertRaises(SystemExit):
            S.make_eval("r01", "c1", 0, "fakegen:generate_eval")

    def test_make_eval_add_round_required(self):
        wjson("rounds/r01/candidates/c1/freeze.json", {})
        doc = S.make_eval("r01", "c1", 0, "fakegen:generate_eval")
        self.assertEqual(len(doc["workloads"]), 6)
        self.assertNotIn([1, 3], [e["shape"] for e in doc["workloads"] if e["family"] == "famA"])  # training shape
        with self.assertRaises(SystemExit):
            S.make_eval("r01", "c1", 0, "fakegen:generate_eval")  # generated once
        with self.assertRaises(SystemExit):
            S.make_eval("r01", "c1", 1, "fakegen:generate_eval")  # same candidate: a gate run needs a record
        wjson("rounds/r01/candidates/c1/freeze.json", {})
        os.makedirs("rounds/r01/candidates/c2")
        wjson("rounds/r01/candidates/c2/freeze.json", {})
        doc2 = S.make_eval("r01", "c2", 1, "fakegen:generate_eval")  # new candidate after a rejection
        self.assertEqual((doc2["seed"], doc2["gate_run"]), (6, 1))
        with self.assertRaises(SystemExit):
            S.make_eval("r01", "c1", 2, "fakegen:generate_eval", gate_run=2)  # gate_run2/gate_run.json missing
        os.makedirs("rounds/r01/candidates/c1/gate_run2")
        wjson("rounds/r01/candidates/c1/gate_run2/gate_run.json", {"reason": "rule change"})
        doc3 = S.make_eval("r01", "c1", 2, "fakegen:generate_eval", gate_run=2)
        self.assertEqual((doc3["seed"], doc3["gate_run"]), (7, 2))
        with self.assertRaises(SystemExit):
            S.make_eval("r01", "c1", 3, "fakegen:generate_eval", gate_run=2)  # one set per gate run
        os.makedirs("rounds/r01/candidates/c3")
        wjson("rounds/r01/candidates/c3/freeze.json", {})
        with self.assertRaises(SystemExit):
            S.make_eval("r01", "c3", 1, "fakegen:generate_eval")  # an offset other than the next one
        doc4 = S.make_eval("r01", "c3", None, "fakegen:generate_eval")  # next offset: 3 sets already open
        self.assertEqual((doc4["seed"], doc4["seed_offset"]), (8, 3))
        self.assertEqual(S.add_round("r01"), 25)
        self.assertEqual(S.add_round("r01"), 0)  # no duplicates, nothing removed
        req = S.required("r01")
        self.assertEqual(len(req), 26)
        self.assertEqual(req[-1], "model/Net")


def proposal(scores=3, gates=None):
    g = {f"G{i}": {"status": "PASS", "evidence": "e.md"} for i in range(9)}
    g.update(gates or {})
    return {"change_id": "x", "change_type": "policy", "summary": "s", "target_component": "t",
            "workload_contract": "w", "hardware_contract": "h", "motivating_train_workloads": [],
            "principles": {f"P{i}": {"score": scores, "rationale": "r", "evidence": ["e.md"]} for i in range(1, 9)},
            "hard_gates": g}


class ScorerTests(unittest.TestCase):
    """score_ir_change.py stages (IR_MODIFICATION_RUBRIC.md, "Weighted score")."""
    PLAN = {"status": "PLANNED", "plan": "lit tests a.mlir, b.mlir; oracle on all training shapes"}

    def test_design_stage_ready_with_plans(self):
        p = proposal(3, {g: dict(self.PLAN) for g in ("G2", "G3", "G5", "G6")})
        r = SC.evaluate(p, stage="design")
        self.assertEqual((r["weighted_score"], r["design_decision"]), (3.0, "READY_FOR_IMPLEMENTATION"))
        self.assertEqual(SC.evaluate(p, stage="final")["design_decision"], "REVISE_DESIGN")  # PLANNED not allowed

    def test_plans_need_a_plan_and_an_execution_gate(self):
        r = SC.evaluate(proposal(3, {"G2": {"status": "PLANNED"}}), stage="design")
        self.assertFalse(r["valid_form"])
        r = SC.evaluate(proposal(3, {"G1": dict(self.PLAN)}), stage="design")
        self.assertFalse(r["valid_form"])

    def test_unknown_gate(self):
        p = proposal(4, {"G3": {"status": "UNKNOWN"}})
        self.assertEqual(SC.evaluate(p, stage="design")["design_decision"], "REVISE_DESIGN")
        self.assertEqual(SC.evaluate(p, stage="final")["design_decision"], "NEEDS_EVIDENCE")

    def test_final_stage_bar(self):
        self.assertEqual(SC.evaluate(proposal(3), stage="final")["design_decision"], "REVISE_DESIGN")  # 3.0 < 3.3
        self.assertEqual(SC.evaluate(proposal(4), stage="final")["design_decision"], "DESIGN_CONFIRMED")
        self.assertEqual(SC.evaluate(proposal(4, {"G6": {"status": "FAIL"}}), stage="final")["design_decision"],
                         "REJECT_DESIGN")

    def test_config_matches(self):
        self.assertEqual(CFG["merge_gate"]["design_review_min_score"]["design_stage"], SC.MIN_SCORE["design"])
        self.assertEqual(CFG["merge_gate"]["design_review_min_score"]["final_stage"], SC.MIN_SCORE["final"])


class BuildAndTestPhaseTests(unittest.TestCase):
    def test_phase_refusals(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):  # gate steps only after the freeze
                BT.main([d, "build", "--", "true"])
            wjson(os.path.join(d, "freeze.json"), {})
            with self.assertRaises(SystemExit):  # no development steps after the freeze
                BT.main([d, "build", "--phase", "dev", "--", "true"])


class RegisterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = self.tmp.name
        self.src, self.build, self.vdir = (os.path.join(t, x) for x in ("src", "build", "versions"))
        os.makedirs(self.src)
        os.makedirs(os.path.join(self.build, "lib"))
        wtext(os.path.join(self.build, "lib", "xla_cuda_plugin.so"), "bin")
        env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.invalid",
                   GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@example.invalid")
        for cmd in (["init", "-q"], ["commit", "-q", "--allow-empty", "-m", "c"]):
            subprocess.run(["git", "-C", self.src, *cmd], check=True, env=env)
        wtext(os.path.join(self.src, "f.txt"), "a")
        subprocess.run(["git", "-C", self.src, "add", "f.txt"], check=True)
        subprocess.run(["git", "-C", self.src, "commit", "-q", "-m", "f"], check=True, env=env)
        self.sha = subprocess.run(["git", "-C", self.src, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        self.snapshot(kind="bazel", commit=self.sha)

    def snapshot(self, **kw):
        doc = {"kind": kw["kind"], "xla_source_commit": kw.get("commit"), "source_dirty": kw.get("dirty", False),
               "bazel_config": "pjrt_x86_cuda12_release", "files": {}}
        with open(os.path.join(self.build, "snapshot.json"), "w") as f:
            json.dump(doc, f)

    def tearDown(self):
        self.tmp.cleanup()

    def test_register_once_then_freeze_once(self):
        m = RV.register("v1", self.build, self.src, self.vdir)
        self.assertEqual(m["bazel_config"], "pjrt_x86_cuda12_release")
        self.assertEqual(m["xla_source_commit"], self.sha)
        self.assertIn("lib/xla_cuda_plugin.so", m["binaries_sha256"])
        with self.assertRaises(SystemExit):
            RV.register("v1", self.build, self.src, self.vdir)
        RV.freeze("v1", self.vdir)
        with self.assertRaises(SystemExit):
            RV.freeze("v1", self.vdir)

    def test_dirty_source_refused(self):
        wtext(os.path.join(self.src, "f.txt"), "changed")
        with self.assertRaises(SystemExit):
            RV.register("v2", self.build, self.src, self.vdir)

    def test_snapshot_must_match_the_source_commit(self):
        self.snapshot(kind="bazel", commit="0" * 40)
        with self.assertRaises(SystemExit):
            RV.register("v2", self.build, self.src, self.vdir)
        self.snapshot(kind="bazel", commit=self.sha, dirty=True)
        with self.assertRaises(SystemExit):
            RV.register("v2", self.build, self.src, self.vdir)

    def test_wheel_snapshot_needs_explicit_consent(self):
        self.snapshot(kind="wheel", commit="a" * 40)
        with self.assertRaises(SystemExit):
            RV.register("v1", self.build, self.src, self.vdir)
        m = RV.register("v1", self.build, self.src, self.vdir, allow_wheel=True)
        self.assertEqual(m["snapshot_kind"], "wheel")
        self.assertIn("not for gate comparisons", m["note"])


if __name__ == "__main__":
    unittest.main()
