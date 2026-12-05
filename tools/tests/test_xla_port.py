"""Unit tests for the parts added by the XLA port: the A100 corpus, the round inputs made from it,
and the per-shape pairing label. Standard library only; no GPU and no XLA build.

Run from the repository root: python3 -m unittest discover -s tools/tests -v
"""
import collections
import importlib
import json
import os
import sys
import unittest

TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(TOOLS)
sys.path.insert(0, TOOLS)
sys.path.insert(0, os.path.join(TOOLS, "corpus"))
CORPUS = os.path.join(REPO, "inputs", "expert_corpus_a100")


def load(*parts):
    with open(os.path.join(REPO, *parts)) as f:
        return json.load(f)


@unittest.skipUnless(os.path.exists(os.path.join(CORPUS, "corpus.json")), "corpus not built")
class TestCorpus(unittest.TestCase):
    def setUp(self):
        self.corpus = load("inputs", "expert_corpus_a100", "corpus.json")
        self.batches = load("inputs", "expert_corpus_a100", "batches.json")
        self.families = load("inputs", "expert_corpus_a100", "families.json")

    def test_every_unit_is_native_and_located(self):
        units = self.corpus["units"]
        self.assertEqual(len(units), self.corpus["n_units"])
        self.assertEqual(len({u["id"] for u in units}), len(units))
        for u in units:
            self.assertEqual(u["static_class"], "sm80-native")
            self.assertTrue(u["sm80_evidence"], u["id"])       # the expert filter needs a stated reason
            self.assertTrue(u["file"] and u["commit"] and u["line"] >= 1, u["id"])

    def test_a_family_is_in_exactly_one_batch(self):
        where = collections.defaultdict(set)
        for u in self.corpus["units"]:
            where[u["family"]].add(u["batch"])
        self.assertTrue(all(len(b) == 1 for b in where.values()), {f: b for f, b in where.items() if len(b) > 1})
        ids = [i for b in self.batches["batches"] for i in b["unit_ids"]]
        self.assertEqual(sorted(ids), sorted(u["id"] for u in self.corpus["units"]))
        self.assertEqual(sum(b["n_units"] for b in self.batches["batches"]), len(ids))

    def test_family_table_matches_units(self):
        n = collections.Counter(u["family"] for u in self.corpus["units"])
        for f in self.families["families"]:
            self.assertEqual(n[f["family"]], f["corpus_units"], f["family"])
            self.assertLessEqual(f["corpus_units"], f["pool_units"])

    def test_units_exist_in_the_inventory(self):
        inv = set()
        with open(os.path.join(CORPUS, "inventory", "units.jsonl")) as f:
            for ln in f:
                r = json.loads(ln)
                if r["class"] == "sm80-native":
                    inv.add((r["file"], r["line"], r["name"]))
        missing = [u["id"] for u in self.corpus["units"] if (u["file"], u["line"], u["name"]) not in inv]
        self.assertEqual(missing, [])


@unittest.skipUnless(os.path.exists(os.path.join(REPO, "inputs", "pairing_table.json")), "inputs not built")
class TestRoundInputs(unittest.TestCase):
    def test_table_has_no_measurement_and_keeps_the_contracts(self):
        t = load("inputs", "pairing_table.json")
        ref = {f["family"]: f for f in load("inputs", "reference", "iree_sm120_pairing_table.json")["families"]}
        ids = {u["id"] for u in load("inputs", "expert_corpus_a100", "corpus.json")["units"]}
        for f in t["families"]:
            self.assertEqual(f["status"], "unpaired")
            self.assertEqual(f["contract_sha256"], ref[f["family"]]["contract_sha256"])
            self.assertEqual(f["experts"], [])
            self.assertTrue(set(f["experts_a100"]["unit_ids"]) <= ids)
            for s in f["shapes"]:   # no time, ratio or label carried over from another GPU
                self.assertEqual(sorted(s), sorted(k for k in ("shape", "role", "kinds") if k in s))
        self.assertNotIn("t_cold_us", json.dumps(t))

    def test_rounds_cover_each_family_once(self):
        t = load("inputs", "pairing_table.json")
        b = load("inputs", "batches.json")
        fams = [f for r in b["rounds"] for f in r["families"]]
        self.assertEqual(sorted(fams), sorted(f["family"] for f in t["families"]))
        self.assertEqual(len({r["eval_seed"] for r in b["rounds"]}), len(b["rounds"]))


class TestPairingLabel(unittest.TestCase):
    def label(self, xla, expert=None, vendor=None):
        P = importlib.import_module("pair")
        times, kinds = {"xla": {"a": [xla[0]] * 10, "b": [xla[1]] * 10}}, {"xla": "compiler"}
        if expert:
            times["E1"], kinds["E1"] = {"a": [expert] * 10, "b": [expert] * 10}, "expert"
        if vendor:
            times["V"], kinds["V"] = {"a": [vendor] * 10, "b": [vendor] * 10}, "vendor"
        return P.label_shape(times, kinds)

    def test_labels(self):
        self.assertEqual(self.label((200, 200), expert=100, vendor=110)["label"], "gap, readable")
        r = self.label((200, 200), expert=150, vendor=100)       # the expert is 1.5x slower than the library
        self.assertEqual((r["label"], r["expert_weak"]), ("gap, unreadable", True))
        self.assertEqual(self.label((100, 100), expert=95, vendor=105)["label"], "parity")
        r = self.label((70, 70), expert=100, vendor=100)
        self.assertEqual((r["label"], r["xla_beats_expert"]), ("XLA fastest", True))
        self.assertEqual(self.label((200, 200), vendor=100)["label"], "gap, unreadable")   # no expert: nothing to read

    def test_gap_must_hold_in_both_halves(self):
        r = self.label((200, 110), expert=100)
        self.assertFalse(r["gap"])
        self.assertTrue(r["label"].startswith("parity"))

    def test_missing_sides(self):
        P = importlib.import_module("pair")
        self.assertTrue(P.label_shape({"xla": {"a": [1.0], "b": [1.0]}}, {"xla": "compiler"})["label"].startswith("not paired"))
        self.assertTrue(P.label_shape({"V": {"a": [1.0], "b": [1.0]}}, {"V": "vendor"})["label"].startswith("not paired"))


class TestNoiseFloor(unittest.TestCase):
    """A/A records: one program timed as two sides. Every ratio is noise, judged by the gate's own rule."""

    def setUp(self):
        self.NF = importlib.import_module("noise_floor")

    def rec(self, a_v1, a_vr, b_vr, b_v1, mode="cold"):
        return {"workload": "famZ/4x4/normal", "mode": mode, "aa_test": True, "ncu_clock_control": "none",
                "timing_backend": "ncu", "halves": {"a": {"v1": a_v1, "vr": a_vr}, "b": {"v1": b_v1, "vr": b_vr}}}

    def test_quiet_record(self):
        r = self.NF.record_noise(self.rec([100.0] * 10, [101.0] * 10, [100.5] * 10, [100.0] * 10), 1.05)
        self.assertEqual([p["m5_false_flag"] for p in r["pairs"]], [False, False])
        self.assertEqual(r["pairs"][0]["half_ratios"], [1.01, 1.005])
        self.assertAlmostEqual(r["step"], 1.0)

    def test_a_level_change_in_one_half_is_not_flagged_but_is_reported(self):
        # vr's process of half a ran at the slow level; in half b both ran alike: M5 needs both halves
        r = self.NF.record_noise(self.rec([90.0] * 10, [130.0] * 10, [90.0] * 10, [90.0] * 10), 1.05)
        self.assertEqual(r["pairs"][0]["half_ratios"], [round(130 / 90, 4), 1.0])
        self.assertFalse(r["pairs"][0]["m5_false_flag"])
        s = self.NF.summarize([r], 1.05, 1.02)
        self.assertEqual(s["m5_false_flags"], 0)
        self.assertGreater(s["max_half_deviation"], 0.4)

    def test_both_halves_slow_is_a_false_flag_in_one_direction(self):
        r = self.NF.record_noise(self.rec([90.0] * 10, [130.0] * 10, [130.0] * 10, [90.0] * 10), 1.05)
        self.assertEqual([p["m5_false_flag"] for p in r["pairs"]], [True, False])   # vr against v1, then v1 against vr
        s = self.NF.summarize([r], 1.05, 1.02)
        self.assertEqual((s["m5_false_flags"], s["comparisons"]), (1, 2))
        self.assertEqual(s["m5_false_flag_records"], ["famZ/4x4/normal::cold"])
        self.assertEqual(s["comparisons_beyond_m4_gain"], 2)

    def test_step_inside_a_process(self):
        r = self.NF.record_noise(self.rec([90.0] * 3 + [130.0] * 7, [90.0] * 10, [90.0] * 10, [90.0] * 10), 1.05)
        self.assertAlmostEqual(r["step"], round(130 / 90, 3))

    def test_refuses_a_record_that_is_not_aa(self):
        rec = self.rec([1.0] * 10, [1.0] * 10, [1.0] * 10, [1.0] * 10)
        del rec["aa_test"]
        with self.assertRaises(ValueError):
            self.NF.record_noise(rec, 1.05)


class TestTimingNoiseProbe(unittest.TestCase):
    """tacc/timing_noise.py: the order of its stages and what survives a job that ends early. The GPU
    stages themselves are faked; they are exercised on the cluster."""

    def test_results_are_saved_after_every_stage(self):
        import contextlib
        import io
        import shutil
        import tempfile
        from unittest import mock
        sys.path.insert(0, os.path.join(REPO, "tacc"))
        T = importlib.import_module("timing_noise")
        out = tempfile.mkdtemp(prefix="tn_")
        self.addCleanup(shutil.rmtree, out, True)
        on_disk = lambda: json.load(open(os.path.join(out, "timing_noise.json")))
        seen = []

        def stage(name):
            def run(wid, *a):
                if seen:   # everything measured before this stage is already on disk, marked incomplete
                    d = on_disk()
                    self.assertFalse(d["complete"])
                    last_wid, last = seen[-1]
                    self.assertIn(last, d["workloads"][last_wid])
                seen.append((wid, name))
                return {"stage": name}
            return run

        def aa(wids, snap, o):
            self.assertEqual(wids, ["famA/1/normal", "famC/3/normal"])        # only what passed its check
            self.assertTrue(all("spread" in on_disk()["workloads"][w] for w in wids))
            return {"base": {"summary": {"m5_false_flags": 0}}}

        ok = {"ok": True, "k": 1, "setup": 2}
        with mock.patch.object(T.C, "timing_backend", lambda: "ncu"), mock.patch.object(T, "smi_fields", lambda: {"pstate": "P0"}), \
                mock.patch.object(T.RW, "prepare", lambda wid: ("case", "mlir")), \
                mock.patch.object(T.RW, "compile_side", lambda snap, mlir, t: {"program": "p", "program_sha256": "abc"}), \
                mock.patch.object(T.RW, "check_side", lambda wid, c, m, t: {"passed": wid != "famB/2/normal"}), \
                mock.patch.object(T.RW, "count_side", lambda wid, c, m: ok), \
                mock.patch.object(T, "trace", stage("trace")), mock.patch.object(T, "spread", stage("spread")), \
                mock.patch.object(T, "aa", aa), contextlib.redirect_stdout(io.StringIO()):
            configured = T.C.ncu_clock()
            self.assertEqual(T.main(["snap", out, "famA/1/normal", "famB/2/normal", "famC/3/normal"]), 0)
            self.assertEqual(T.C.ncu_clock(), configured)       # set_clock() was faked away with the stages
        d = on_disk()
        self.assertTrue(d["complete"])
        self.assertEqual(seen, [("famA/1/normal", "trace"), ("famA/1/normal", "spread"),
                                ("famC/3/normal", "trace"), ("famC/3/normal", "spread")])   # famB failed its check
        self.assertFalse(d["workloads"]["famB/2/normal"]["check"])
        self.assertNotIn("trace", d["workloads"]["famB/2/normal"])
        self.assertEqual(d["aa"]["base"]["summary"]["m5_false_flags"], 0)


@unittest.skipUnless(os.path.exists(os.path.join(CORPUS, "corpus.json")), "corpus not built")
class TestHeldoutDraw(unittest.TestCase):
    """tools/corpus/draw_heldout.py: the blind draw of the hidden held-out split. Every draw here goes
    to a temporary directory; the real split is never read by a test."""

    def setUp(self):
        self.D = importlib.import_module("draw_heldout")

    def run_main(self, *args):
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = self.D.main(list(args))
        return rc, buf.getvalue()

    def test_picks_are_stratified_and_repeatable(self):
        cat = {"a1": "x", "a2": "x", "a3": "x", "b1": "y", "b2": "y", "c1": "z"}
        seen = set()
        for seed in range(300):
            got = self.D.pick(list(cat), cat, 2, seed)
            self.assertEqual(got, self.D.pick(sorted(cat, reverse=True), cat, 2, seed))   # the order given does not matter
            self.assertEqual(len({cat[f] for f in got}), 2)
            seen.update(got)
        self.assertEqual(seen, set(cat))                      # every candidate can be drawn
        with self.assertRaises(ValueError):
            self.D.pick(list(cat), cat, 4, 1)                 # only three categories

    def test_the_draw_names_no_pick_and_leaves_out_the_excluded(self):
        import shutil
        import tempfile
        tmp = tempfile.mkdtemp(prefix="ho_")
        self.addCleanup(shutil.rmtree, tmp, True)
        for i in range(12):
            out = os.path.join(tmp, f"d{i}")
            rc, printed = self.run_main("--out-dir", out, "--n", "2", "--exclude", "fam01", "fam17")
            self.assertEqual(rc, 0)
            self.assertNotRegex(printed, r"fam\d")          # no family id
            self.assertNotIn("seed", printed)
            with open(os.path.join(out, "heldout_families.json")) as f:
                held = json.load(f)
            with open(os.path.join(out, "heldout_package.json")) as f:
                pkg = json.load(f)
            self.assertEqual(len(held), 2)
            self.assertEqual(held, pkg["families"])
            self.assertFalse({"fam01", "fam17"} & set(held))
            self.assertTrue(set(held) <= set(pkg["draw"]["candidates"]))
            self.assertEqual(len({pkg["draw"]["categories"][f] for f in held}), 2)
            self.assertEqual(held, self.D.pick(pkg["draw"]["candidates"], pkg["draw"]["categories"], 2, pkg["draw"]["seed"]))
            with open(os.path.join(out, "README.txt")) as f:
                self.assertNotRegex(f.read(), r"fam\d")

    def test_refusals(self):
        import shutil
        import tempfile
        tmp = tempfile.mkdtemp(prefix="ho_")
        self.addCleanup(shutil.rmtree, tmp, True)
        with self.assertRaises(SystemExit):                    # inside the repository
            self.run_main("--out-dir", os.path.join(REPO, "inputs", "heldout_test_never_created"), "--n", "2")
        self.assertFalse(os.path.exists(os.path.join(REPO, "inputs", "heldout_test_never_created")))
        self.assertEqual(self.run_main("--out-dir", os.path.join(tmp, "once"), "--n", "1")[0], 0)
        with self.assertRaises(SystemExit):                    # a split is drawn once
            self.run_main("--out-dir", os.path.join(tmp, "once"), "--n", "1")
        with self.assertRaises(SystemExit):                    # not a contract family of the corpus
            self.run_main("--out-dir", os.path.join(tmp, "x"), "--n", "1", "--exclude", "fam99")
        with self.assertRaises(SystemExit):                    # more families than categories
            self.run_main("--out-dir", os.path.join(tmp, "y"), "--n", "9")
        self.assertFalse(os.path.exists(os.path.join(tmp, "y")))


@unittest.skipIf(os.name == "nt", "the stand-in for squeue is a shell script")
class TestLockCheck(unittest.TestCase):
    """tacc/lock_check.py: the probe of the cache lock across nodes, run here against a stand-in for
    squeue. What the real Slurm client answers on a compute node is exercised on the cluster."""

    def run_probe(self, squeue_body, old_job):
        import shutil
        import subprocess
        import tempfile
        tmp = tempfile.mkdtemp(prefix="lc_")
        self.addCleanup(shutil.rmtree, tmp, True)
        os.mkdir(os.path.join(tmp, "bin"))
        fake = os.path.join(tmp, "bin", "squeue")
        with open(fake, "w") as f:
            f.write("#!/bin/sh\n" + squeue_body)
        os.chmod(fake, 0o755)
        env = dict(os.environ, PATH=os.path.join(tmp, "bin") + os.pathsep + os.environ.get("PATH", ""), SLURM_JOB_ID="777",
                   PYTHONDONTWRITEBYTECODE="1")
        p = subprocess.run([sys.executable, os.path.join(REPO, "tacc", "lock_check.py"), os.path.join(tmp, "locks"),
                            "--old-job", old_job, "--wait", "3"], capture_output=True, text=True, env=env, timeout=120)
        return p.returncode, json.loads(p.stdout.strip().splitlines()[-1]), os.path.join(tmp, "locks")

    # -h -j <id> -o %t: job 777 runs; job 555 ended a moment ago (exit 0, no line); any other id is unknown
    SQUEUE = ('case "$3" in 777) echo R; exit 0 ;; 555) exit 0 ;; '
              '*) echo "slurm_load_jobs error: Invalid job id specified" >&2; exit 1 ;; esac\n')

    def test_an_ended_jobs_lock_is_taken_over_and_a_running_jobs_is_not(self):
        for old in ("12", "555"):     # forgotten by the scheduler, and still remembered as ended
            rc, d, locks = self.run_probe(self.SQUEUE, old)
            self.assertEqual((rc, d["lock_ok"]), (0, True), d)
            self.assertIs(d["ended_job_judged_alive"], False)
            self.assertIs(d["running_job_judged_alive"], True)
            self.assertTrue(d["ended_holder"]["taken_over"])
            self.assertFalse(d["running_holder"]["taken_over"])
            self.assertTrue(d["running_holder"]["planted_holder_file_kept"])
            self.assertEqual(sorted(os.listdir(locks)), ["taken.json"])      # the probe leaves no lock behind

    def test_a_scheduler_that_does_not_answer_is_reported_and_nothing_is_taken_over(self):
        rc, d, locks = self.run_probe('echo "slurm_load_jobs error: Socket timed out on send/recv operation" >&2; exit 1\n', "12")
        self.assertEqual((rc, d["lock_ok"]), (1, False), d)
        self.assertIsNone(d["ended_job_judged_alive"])
        for side in ("ended_holder", "running_holder"):
            self.assertFalse(d[side]["taken_over"])
            self.assertTrue(d[side]["caller_stopped_naming_the_lock"])
            self.assertTrue(d[side]["planted_holder_file_kept"])
        self.assertEqual(os.listdir(locks), [])


if __name__ == "__main__":
    unittest.main()
