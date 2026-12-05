"""Unit tests for the harness parts that need no GPU or XLA build: shape generation, kernel
identity hashing, round intake and evaluation sets, and gate collection. Standard library only.

Run from the repository root: python3 -m unittest discover -s tools/tests -v
"""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest

TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(TOOLS)
sys.path.insert(0, TOOLS)
import evaluate_gate as G  # noqa: E402
import gate_collect as GC  # noqa: E402
import suite as S  # noqa: E402
from harness import shapes as SH  # noqa: E402

HAVE_INPUTS = os.path.exists(os.path.join(REPO, "inputs", "pairing_table.json"))


@contextlib.contextmanager
def workdir():
    old = os.getcwd()
    d = tempfile.mkdtemp()
    try:
        os.makedirs(os.path.join(d, "inputs"))
        os.makedirs(os.path.join(d, "config"))
        for p in ("inputs/pairing_table.json", "inputs/batches.json", "config/experiment.json"):
            if os.path.exists(os.path.join(REPO, p)):
                shutil.copy(os.path.join(REPO, p), os.path.join(d, p))
        os.chdir(d)
        yield d
    finally:
        os.chdir(old)
        shutil.rmtree(d)


def load_run_workload():
    import importlib
    return importlib.import_module("run_workload")


class TestShapes(unittest.TestCase):
    def test_generate_eval_every_family(self):
        for fam in SH.GEN:
            ex = {(fam, (1, 2, 3))}
            a = SH.generate_eval(fam, 777, 6, ex)
            b = SH.generate_eval(fam, 777, 6, ex)
            self.assertEqual(a, b, fam)
            self.assertEqual(len({tuple(e["shape"]) for e in a}), 6, fam)
            c = SH.generate_eval(fam, 777, 3, {(fam, tuple(e["shape"])) for e in a})
            self.assertFalse({tuple(e["shape"]) for e in c} & {tuple(e["shape"]) for e in a}, fam)

    def test_other_family_exclusions_ignored(self):
        fam = sorted(SH.GEN)[0]
        a = SH.generate_eval(fam, 5, 2, set())
        b = SH.generate_eval(fam, 5, 2, {("other", tuple(a[0]["shape"]))})
        self.assertEqual(a, b)


class TestIdentity(unittest.TestCase):
    PTX = (".version 8.7\n.target sm_80\n.address_size 64\n\n"
           ".visible .entry fusion_0(\n.param .u64 p0\n)\n{\nret;\n}\n"
           ".visible .entry fusion_1(\n.param .u64 p0\n)\n{\nadd.f32 %f1, %f2, %f3;\nret;\n}\n")
    HLO = ("HloModule jit_f, is_scheduled=true\n\n"
           "%fused_computation (p0: f32[4,4]) -> f32[4,4] {\n"
           "  %p0 = f32[4,4]{1,0} parameter(0)\n"
           "  ROOT %neg = f32[4,4]{1,0} negate(%p0), metadata={source_file=\"-\" source_line=3}\n"
           "}\n\n"
           "ENTRY %main (a: f32[4,4], b: f32[4,4]) -> f32[4,4] {\n"
           "  %a = f32[4,4]{1,0} parameter(0)\n"
           "  %b = f32[4,4]{1,0} parameter(1)\n"
           "  %g = f32[4,4]{1,0} custom-call(%a, %b), custom_call_target=\"__cublas$gemm\", backend_config={\"alpha\":1}\n"
           "  ROOT %f = f32[4,4]{1,0} fusion(%g), kind=kLoop, calls=%fused_computation\n"
           "}\n")

    def program(self, d, ptx=None, hlo=None):
        os.makedirs(os.path.join(d, "dump"), exist_ok=True)
        if ptx is not None:
            with open(os.path.join(d, "dump", "module_0000.jit_f.ptx"), "w") as f:
                f.write(ptx)
        if hlo is not None:
            with open(os.path.join(d, "optimized_hlo.txt"), "w") as f:
                f.write(hlo)
        return d

    def test_per_entry_ptx_hashes(self):
        RW = load_run_workload()
        with tempfile.TemporaryDirectory() as d:
            ea = RW.executables(self.program(os.path.join(d, "a"), self.PTX))
            eb = RW.executables(self.program(os.path.join(d, "b"), self.PTX.replace("add.f32", "sub.f32")))
            ec = RW.executables(self.program(os.path.join(d, "c"), self.PTX.replace("sm_80", "sm_90")))
            self.assertEqual(sorted(ea), ["ptx::fusion_0", "ptx::fusion_1"])
            self.assertEqual(ea["ptx::fusion_0"], eb["ptx::fusion_0"])
            self.assertNotEqual(ea["ptx::fusion_1"], eb["ptx::fusion_1"])
            self.assertTrue(all(ea[k] != ec[k] for k in ea))  # header change touches every entry

    def test_hlo_units_cover_library_calls_and_ignore_metadata(self):
        RW = load_run_workload()
        with tempfile.TemporaryDirectory() as d:
            ea = RW.executables(self.program(os.path.join(d, "a"), hlo=self.HLO))
            self.assertEqual(sorted(ea), ["hlo::ENTRY", "hlo::fused_computation"])
            # source metadata is not part of the program
            eb = RW.executables(self.program(os.path.join(d, "b"), hlo=self.HLO.replace("source_line=3", "source_line=99")))
            self.assertEqual(ea, eb)
            # an autotuned choice of a library call lives in the entry computation only
            ec = RW.executables(self.program(os.path.join(d, "c"), hlo=self.HLO.replace('"alpha":1', '"alpha":2')))
            self.assertNotEqual(ea["hlo::ENTRY"], ec["hlo::ENTRY"])
            self.assertEqual(ea["hlo::fused_computation"], ec["hlo::fused_computation"])
            self.assertNotEqual(RW.program_hash(ea), RW.program_hash(ec))
            self.assertIsNone(RW.program_hash({}))

    def test_compile_failure_identity(self):
        RW = load_run_workload()
        none = {"program_sha256": None, "executables": {}}
        prog = {"program_sha256": "ab", "executables": {"ptx::d0": "x"}}
        self.assertFalse(RW.compare(none, none)["changed"])  # no code on either side
        self.assertTrue(RW.compare(none, none)["both_failed_compile"])
        self.assertTrue(RW.compare(prog, none)["changed"])  # the candidate now compiles
        self.assertTrue(RW.compare(none, prog)["changed"])
        self.assertFalse(RW.compare(prog, dict(prog))["changed"])
        other = {"program_sha256": "cd", "executables": {"ptx::d0": "y", "ptx::d1": "z"}}
        self.assertEqual(RW.compare(other, prog)["changed_dispatches"], ["ptx::d0", "ptx::d1"])

    def test_exp_side_rules(self):
        RW = load_run_workload()
        with self.assertRaises(SystemExit):
            RW.main(["fam01/4x4/normal", "--side", "v1=/x", "--side", "cand=/y", "--side", "exp=/z", "--out", "/tmp/none"])
        with self.assertRaises(SystemExit):
            RW.main(["fam01/4x4/normal", "--side", "v1=/x", "--exp-flags=xla_gpu_autotune_level=0", "--out", "/tmp/none"])
        with tempfile.TemporaryDirectory() as d:
            cfg = os.path.join(d, "configs.txtpb")
            with open(cfg, "w") as f:
                f.write("config { block_m: 64 }")
            got = RW.flag_files([f"xla_gpu_override_triton_configs_file={cfg}", "xla_gpu_autotune_level=0"])
            self.assertEqual(list(got), [cfg])


class TestTimingProtocols(unittest.TestCase):
    """run_workload.py timing (MEASUREMENT.md sections 7 and 8) with every compile, check and ncu step faked."""

    def test_constants_match_config(self):
        from harness import common as C
        with open(os.path.join(REPO, "config", "experiment.json")) as f:
            t = json.load(f)["timing"]
        self.assertEqual(t["reduced_protocol"]["samples"], C.REDUCED_SAMPLES)
        self.assertEqual(t["reduced_protocol"]["warmup_calls"], 0)
        self.assertEqual((t["abba_warmup_calls"], t["abba_timed_calls_per_half"]), (C.WARMUP, C.CALLS))

    def test_reduced_plan_and_lower_bounds(self):
        RW = load_run_workload()
        self.assertEqual(RW.reduced_plan(["A", "B"]),
                         {"before_a": [["A", "B"]], "between": [["B", "A"]], "after_b": [["A", "B"]]})
        chk = {"v1": {"run_wall_s": 1800.1}, "cand": {"run_wall_s": 9.9}}
        b, none = RW.lower_bounds(chk, ["cand"], ["v1"])
        self.assertAlmostEqual(b["v1"]["us"], (1800.1 - 9.9) * 1e6)
        self.assertEqual(none, {})
        b, none = RW.lower_bounds({"v1": {"run_wall_s": 1800.1}, "cand": {"run_wall_s": 1900.0}}, ["cand"], ["v1"])
        self.assertEqual(b, {})
        self.assertIn("v1", none)

    def test_wall_check_flags_a_wrapped_duration(self):
        RW = load_run_workload()
        ok = RW.wall_check([{"wall_s": 231.6, "us": 230.42e6}] * 3)
        self.assertFalse(ok["wall_mismatch"])
        self.assertEqual(ok["unaccounted_s"], [1.18] * 3)
        bad = RW.wall_check([{"wall_s": 1624.3, "us": 523624996.672}])  # HP-7: 2^40 ns missing from the sum
        self.assertTrue(bad["wall_mismatch"])
        self.assertEqual(bad["sample_wall_s"], [1624.3])

    def run_fake(self, checks, bytes_min=1 << 30, k=1, progs=None, backend="ncu", extra_args=(), sub="timing"):
        """Run run_workload.main with fakes. checks: side -> check record or None (compile failure).
        Returns (timing records of out/<sub> by mode, the ordered list of timing calls)."""
        from unittest import mock
        RW = load_run_workload()
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp)
        case_dir = os.path.join(tmp, "case")
        os.makedirs(case_dir)
        with open(os.path.join(case_dir, "case.json"), "w") as f:
            json.dump({"outputs": [{}], "bytes_min": bytes_min}, f)
        progs = progs or {"v1": "p1", "vr": "p1", "cand": "p2"}
        calls, seeds = [], {}

        def compile_side(side, mlir, timeout, extra=(), seed=None, repeat=1):
            s = os.path.basename(side)
            ok = checks[s] is not None
            seeds[s] = seed["key"] if seed else None
            return {"key": s, "side": side, "rc": 0 if ok else 1, "timed_out": False, "wall_s": 1.0,
                    "program": f"/{progs[s]}" if ok else None, "xla_sha256": progs[s] if ok else None,
                    "program_sha256": progs[s] if ok else None, "compiler_sha256": "c" * 64,
                    "executables": {"ptx::d0": progs[s]} if ok else {}}

        def check_side(wid, case_dir_, meta, timeout):
            return next(c for s, c in checks.items() if c is not None and progs[s] == meta["program_sha256"])

        def count_side(wid, case_dir_, meta):
            calls.append(("count", meta["program_sha256"]))
            return {"ok": True, "k": k, "setup": 0}

        def time_program(case_dir_, meta, k_, setup, mode, logbase):
            calls.append((mode, os.path.basename(logbase).split("_")[2], meta["program"]))
            return {"ok": True, "rc": 0, "n_rows": 10 * (k_ or 1), "per_call_us": [100.0] * 10, "per_kernel_us": [{}] * 10}

        def time_once(case_dir_, meta, logbase):
            calls.append(("cold", "reduced", meta["program"]))
            return {"ok": True, "rc": 0, "n_rows": 4, "us": 2.0e8, "per_kernel_us": {}, "wall_s": 200.0}

        patches = [mock.patch.object(RW, "prepare", lambda wid: (case_dir, os.path.join(tmp, "w.mlir"))),
                   mock.patch.object(RW, "compile_side", compile_side), mock.patch.object(RW, "check_side", check_side),
                   mock.patch.object(RW, "count_side", count_side), mock.patch.object(RW, "time_program", time_program),
                   mock.patch.object(RW, "time_once", time_once),
                   mock.patch.object(RW.C, "sha256_file", lambda p: "m"), mock.patch.object(RW.C, "target_flags", lambda: []),
                   mock.patch.object(RW.C, "timing_backend", lambda: backend),
                   mock.patch.object(RW.C, "ncu_clock", lambda: "none")]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        out = os.path.join(tmp, "out")
        sides = [f"--side={s}={os.path.join(tmp, s)}" for s in ("v1", "vr", "cand")]
        with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
            RW.main(["famZ/4x4/normal", *sides, "--out", out, *extra_args])
        recs = {}
        for p in sorted(os.listdir(os.path.join(out, sub))) if os.path.isdir(os.path.join(out, sub)) else []:
            with open(os.path.join(out, sub, p)) as f:
                r = json.load(f)
            G.check_record(r, p)
            recs[r["mode"]] = r
        self.seeds = seeds
        return recs, calls

    def test_slow_side_gets_three_reduced_samples(self):
        slow = {"passed": True, "timed_out": False, "run_wall_s": 200.4}
        fast = {"passed": True, "timed_out": False, "run_wall_s": 0.4}
        recs, calls = self.run_fake({"v1": slow, "vr": slow, "cand": fast}, k=2)  # k > 1: warm too, fast side only
        self.assertEqual(calls, [("count", "p2"),
                                 ("cold", "reduced", "/p1"), ("cold", "a", "/p2"), ("cold", "reduced", "/p1"),
                                 ("cold", "b", "/p2"), ("cold", "reduced", "/p1"),
                                 ("warm", "a", "/p2"), ("warm", "b", "/p2")])
        cold = recs["cold"]
        self.assertEqual(cold["reduced"]["v1"]["samples_us"], [2.0e8] * 3)
        self.assertEqual(cold["reduced"]["vr"]["positions"], ["before_a", "between", "after_b"])
        self.assertFalse(cold["reduced"]["v1"]["wall_mismatch"])  # fake samples: wall = kernel sum
        self.assertEqual(sorted(cold["halves"]["a"]), ["cand"])
        self.assertEqual(sorted(recs["warm"]["untimed"]), ["v1", "vr"])
        r = G.Ratios(cold, "vr")
        self.assertEqual(r.kind, "reduced")
        self.assertAlmostEqual(r.overall, 100.0 / 2.0e8)

    def test_timeout_side_gets_lower_bound_and_failed_side_is_untimed(self):
        to = {"passed": False, "timed_out": True, "run_wall_s": 1800.1}
        fast = {"passed": True, "timed_out": False, "run_wall_s": 0.4}
        recs, calls = self.run_fake({"v1": to, "vr": to, "cand": fast})
        self.assertEqual([c[:2] for c in calls], [("count", "p2"), ("cold", "a"), ("cold", "b")])
        self.assertAlmostEqual(recs["cold"]["lower_bounds"]["vr"]["us"], (1800.1 - 0.4) * 1e6)
        self.assertEqual(G.Ratios(recs["cold"], "vr").kind, "upper_bound")
        recs, _ = self.run_fake({"v1": fast, "vr": None, "cand": fast}, progs={"v1": "p1", "vr": "p0", "cand": "p2"})
        self.assertTrue(recs["cold"]["untimed"]["vr"].startswith("check failed"))
        self.assertEqual(G.why_untimed(recs["cold"], "vr"), "ref_failed")

    def test_failed_candidate_is_not_timed(self):
        fast = {"passed": True, "timed_out": False, "run_wall_s": 0.4}
        bad = {"passed": False, "timed_out": False, "run_wall_s": 0.4, "check": {"error": "values differ"}}
        recs, calls = self.run_fake({"v1": fast, "vr": fast, "cand": bad})
        self.assertEqual((recs, calls), ({}, []))


    def test_autotune_decisions_are_seeded_from_the_side_before(self):
        fast = {"passed": True, "timed_out": False, "run_wall_s": 0.4}
        self.run_fake({"v1": fast, "vr": fast, "cand": fast})
        self.assertEqual(self.seeds, {"v1": None, "vr": "v1", "cand": "vr"})   # MEASUREMENT.md section 9
        self.run_fake({"v1": fast, "vr": fast, "cand": fast}, extra_args=["--fresh-autotune"])
        self.assertEqual(self.seeds, {"v1": None, "vr": None, "cand": None})
        self.run_fake({"v1": fast, "vr": None, "cand": fast}, progs={"v1": "p1", "vr": "p0", "cand": "p2"})
        self.assertEqual(self.seeds["cand"], "v1")  # a side that failed to compile has no cache to pass on

    def test_aa_test_times_identical_programs_separately(self):
        fast = {"passed": True, "timed_out": False, "run_wall_s": 0.4}
        same = {"v1": "p1", "vr": "p1", "cand": "p1"}
        three = {"v1": fast, "vr": fast, "cand": fast}
        recs, calls = self.run_fake(three, progs=same)                       # the normal run: one program, timed once
        self.assertEqual(calls, [("count", "p1"), ("cold", "a", "/p1"), ("cold", "b", "/p1")])
        self.assertEqual(recs["cold"]["aliases"], [["v1", "vr", "cand"]])
        self.assertNotIn("aa_test", recs["cold"])
        self.assertEqual(recs["cold"]["ncu_clock_control"], "none")          # which clocks the times were taken under
        recs, calls = self.run_fake(three, progs=same, extra_args=["--aa"], sub="aa")
        self.assertEqual([c[:2] for c in calls if c[0] == "cold"], [("cold", "a")] * 3 + [("cold", "b")] * 3)
        self.assertEqual(recs["cold"]["aliases"], [["v1"], ["vr"], ["cand"]])
        self.assertTrue(recs["cold"]["aa_test"])
        self.assertEqual(sorted(recs["cold"]["halves"]["b"]), ["cand", "v1", "vr"])
        recs, _ = self.run_fake(three, progs=same, extra_args=["--aa"])     # nothing where a gate would look
        self.assertEqual(recs, {})
        recs, calls = self.run_fake(three, extra_args=["--aa"], sub="aa")    # cand differs: not an A/A test
        self.assertEqual((recs, [c for c in calls if c[0] != "count"]), ({}, []))
        with self.assertRaises(SystemExit):
            self.run_fake(three, progs=same, extra_args=["--aa", "--remeasure"], sub="aa")

    def test_group_programs(self):
        RW = load_run_workload()
        sp = [("v1", "p1"), ("vr", "p1"), ("cand", "p2")]
        self.assertEqual([p["sides"] for p in RW.group_programs(sp)], [["v1", "vr"], ["cand"]])
        aa = RW.group_programs(sp, aa=True)
        self.assertEqual([p["sides"] for p in aa], [["v1"], ["vr"], ["cand"]])
        self.assertEqual(len({p["key"] for p in aa}), 3)                      # one timing slot per side

    def test_ncu_clock_control_comes_from_the_config(self):
        from unittest import mock
        RW = load_run_workload()
        for mode in RW.C.NCU_CLOCK_MODES:
            with mock.patch.object(RW.C, "experiment", lambda: {"timing": {"ncu_clock_control": mode}}), \
                    mock.patch.object(RW.C, "env", lambda: {"ncu": "ncu"}):
                cmd = RW.C.ncu_cmd("cold", "x.csv")
                self.assertEqual(cmd[cmd.index("--clock-control") + 1], mode)
        with mock.patch.object(RW.C, "experiment", lambda: {"timing": {"ncu_clock_control": "boost"}}):
            with self.assertRaises(SystemExit):
                RW.C.ncu_clock()
        with mock.patch.object(RW.C, "experiment", lambda: {"timing": {}}):
            with self.assertRaises(SystemExit):                              # no silent default
                RW.C.ncu_clock()
        cfg = json.load(open(os.path.join(REPO, "config", "experiment.json")))["timing"]
        self.assertIn(cfg["ncu_clock_control"], RW.C.NCU_CLOCK_MODES)

    def test_wall_backend_records_warm_only(self):
        fast = {"passed": True, "timed_out": False, "run_wall_s": 0.4}
        recs, calls = self.run_fake({"v1": fast, "vr": fast, "cand": fast}, backend="wall")
        self.assertEqual(sorted(recs), ["warm"])   # host wall time never flushes caches: never recorded as cold
        self.assertEqual(recs["warm"]["timing_backend"], "wall")


class TestSnapshot(unittest.TestCase):
    """A snapshot is the unit every side is measured from: made once, hashed, read-only."""

    def make(self, tmp, tools=("hlo-opt",)):
        import snapshot_build as SB
        bb = os.path.join(tmp, "bazel-bin")
        os.makedirs(os.path.join(bb, "xla", "pjrt", "c"))
        os.makedirs(os.path.join(bb, "xla", "tools"))
        with open(os.path.join(bb, SB.PLUGIN_BAZEL), "wb") as f:
            f.write(b"\x7fELF plugin")
        for t in tools:
            with open(os.path.join(bb, SB.TOOLS_BAZEL[t]), "wb") as f:
                f.write(b"\x7fELF " + t.encode())
        return SB, bb

    def test_bazel_snapshot_layout_and_refusals(self):
        from unittest import mock
        from harness import common as C
        tmp = tempfile.mkdtemp()
        self.addCleanup(lambda: (os.system(f"chmod -R u+w '{tmp}'"), shutil.rmtree(tmp)))
        SB, bb = self.make(tmp)
        dest = os.path.join(tmp, "snap")
        with mock.patch.object(C, "env", lambda: {}), open(os.devnull, "w") as dn, contextlib.redirect_stdout(dn):
            SB.main(["bazel", bb, dest, "--source", tmp, "--config", "label", "--flags=--config=cuda_clang -c opt"])
        self.assertTrue(os.path.exists(os.path.join(dest, "lib", "xla_cuda_plugin.so")))
        self.assertTrue(os.path.exists(os.path.join(dest, "bin", "hlo-opt")))
        self.assertFalse(os.path.exists(dest + ".partial"))
        with open(os.path.join(dest, "snapshot.json")) as f:
            sj = json.load(f)
        self.assertEqual((sj["kind"], sj["bazel_config"]), ("bazel", "label"))
        self.assertEqual(sj["bazel_flags"], ["--config=cuda_clang", "-c", "opt"])   # what the build really used
        self.assertEqual(sorted(sj["files"]), ["bin/hlo-opt", "lib/xla_cuda_plugin.so"])
        self.assertFalse(os.access(os.path.join(dest, "lib", "xla_cuda_plugin.so"), os.W_OK))
        self.assertEqual(C.side_plugin(dest), os.path.join(dest, "lib", "xla_cuda_plugin.so"))
        self.assertFalse(C.is_cpu_side(dest))
        self.assertTrue(C.is_cpu_side("cpu"))
        with self.assertRaises(SystemExit), mock.patch.object(C, "env", lambda: {}):
            SB.main(["bazel", bb, dest, "--source", tmp])        # made once
        with self.assertRaises(SystemExit), mock.patch.object(C, "env", lambda: {}):
            SB.main(["bazel", os.path.join(tmp, "nothing"), os.path.join(tmp, "snap2")])   # no plugin built


class TestDispatchCompare(unittest.TestCase):
    def test_compare_rules(self):
        import importlib
        DT = importlib.import_module("dispatch_timing")
        whole = {"halves": {"a": {"v1": [100.0] * 10}, "b": {"v1": [102.0] * 10}},
                 "dispatches": {"k0": {"a": {"v1": [60.0] * 10}, "b": {"v1": [61.0] * 10}},
                                "k1": {"a": {"v1": [40.0] * 10}, "b": {"v1": [41.0] * 10}}}}
        ok = {"dispatches": {"k0": {"a": [60.5] * 10, "b": [60.5] * 10}, "k1": {"a": [40.5] * 10, "b": [40.5] * 10}}}
        self.assertTrue(DT.compare(ok, whole)["consistent"])
        bad = {"dispatches": {"k0": {"a": [66.0] * 10, "b": [66.0] * 10}, "k1": {"a": [40.5] * 10, "b": [40.5] * 10}}}
        r = DT.compare(bad, whole)
        self.assertFalse(r["consistent"])
        self.assertGreater(r["max_dispatch_rel_diff"], 0.05)


class TestModelSelect(unittest.TestCase):
    """models.py select with fake prepare and run steps: E4 labels, resume, no repeated work."""

    def setUp(self):
        import importlib
        from unittest import mock
        self.M = importlib.import_module("models")
        self.tmp = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.tmp, "inputs"))
        self.cfg = cfg = {"model_suite": {"order": {"g": [7, 8, 9]}, "per_group": 1, "max_models": 2,
                               "eligibility": {"max_batch_halvings": 3, "max_host_oracle_gib": 8, "max_device_gib": 8,
                                               "max_kernels_per_forward": 2000}}}
        self.calls = []
        M = self.M

        def fake_capped(cap, log, cmd, wait_s=1800):
            n, h = int(cmd[-3]), int(cmd[-1])
            self.calls.append((n, h))
            # 10: an export error after a high peak (E1); 11: out of memory at h0 only (E4, then selected)
            rc = {7: M.WEIGHTS_TOO_LARGE, 8: 143, 10: 1, 11: 1 if h == 0 else 0}.get(n, 0)
            msg = {10: "RuntimeError: Constant m.hidden is mutated in the forward method", 11: "MemoryError"}.get(n)
            if rc and msg:
                os.makedirs(os.path.dirname(log), exist_ok=True)
                with open(log, "w") as f:
                    f.write(f"Traceback (most recent call last):\n{msg}\n")
            if rc == 0:
                os.makedirs(M.model_dir(n, h), exist_ok=True)
                with open(os.path.join(M.model_dir(n, h), "case.json"), "w") as f:
                    json.dump({"file": f"{n}_x.py", "batch_size": 4}, f)
            peak = 10 << 30 if rc and n in (10, 11) else None
            return {"rc": rc, "mem_peak_bytes": peak, "log": log, "precheck_failed": False, "timed_out": False}

        def fake_run_check(wid, build, out, steps, wait_s=1800):
            side = {"compile_rc": 0, "check": {"passed": True, "device_peak_mib": 10}, "count": {"k": 5}}
            return None, {"sides": {"v1": side}}

        for target, val in ((mock.patch.object(M.C, "REPO", self.tmp), None),
                            (mock.patch.object(M.C, "ART", os.path.join(self.tmp, "artifacts")), None),
                            (mock.patch.object(M.C, "experiment", lambda: cfg), None),
                            (mock.patch.object(M.C, "py", lambda name: "PY"), None),
                            (mock.patch.object(M, "wait_capped", fake_capped), None),
                            (mock.patch.object(M, "run_check", fake_run_check), None)):
            target.start()
            self.addCleanup(target.stop)
        self.addCleanup(shutil.rmtree, self.tmp)

    def test_labels_and_resume(self):
        out = os.path.join(self.tmp, "ms")
        self.M.select("BUILD", out)
        with open(os.path.join(out, "eligibility.jsonl")) as f:
            recs = [json.loads(x) for x in f]
        self.assertIn("weights alone", recs[0]["result"])
        self.assertIn("E4 host memory (scope killed", recs[1]["result"])
        self.assertTrue(recs[1]["result"].endswith("ineligible"))
        self.assertEqual(recs[2]["result"], "selected")
        self.assertEqual(self.calls, [(7, 0), (8, 0), (8, 1), (8, 2), (8, 3), (9, 0)])
        os.remove(os.path.join(self.tmp, "inputs", "model_suite.json"))
        self.calls.clear()
        self.M.select("BUILD", out)  # resume: nothing is prepared again
        self.assertEqual(self.calls, [])
        with open(os.path.join(self.tmp, "inputs", "model_suite.json")) as f:
            self.assertEqual([m["problem"] for m in json.load(f)["models"]], [9])

    def test_error_after_high_peak_is_e1(self):
        self.cfg["model_suite"]["order"] = {"g": [10, 11]}
        out = os.path.join(self.tmp, "ms")
        self.M.select("BUILD", out)
        with open(os.path.join(out, "eligibility.jsonl")) as f:
            recs = [json.loads(x) for x in f]
        self.assertTrue(recs[0]["result"].startswith("E1"), recs[0]["result"])
        self.assertEqual((recs[1]["result"], recs[1]["halvings"]), ("selected", 1))
        self.assertEqual(self.calls, [(10, 0), (11, 0), (11, 1)])


@unittest.skipUnless(HAVE_INPUTS, "inputs/ not present")
class TestIntakeAndEval(unittest.TestCase):
    def test_intake_freeze_eval(self):
        with workdir():
            doc = S.intake("r01")
            self.assertTrue(doc["train"])
            with self.assertRaises(SystemExit):
                S.intake("r01")
            with self.assertRaises(SystemExit):  # sealed until the candidate is frozen
                S.make_eval("r01", "c1", 0, "harness.shapes:generate_eval")
            os.makedirs("rounds/r01/candidates/c1")
            with open("rounds/r01/candidates/c1/freeze.json", "w") as f:
                json.dump({"frozen": True}, f)
            ev = S.make_eval("r01", "c1", 0, "harness.shapes:generate_eval")
            n = doc["eval"]["shapes_per_family"] * len(doc["families"])
            self.assertEqual(len(ev["workloads"]), n)
            train = {(e["family"], tuple(e["shape"])) for e in doc["train"]}
            self.assertFalse(train & {(e["family"], tuple(e["shape"])) for e in ev["workloads"]})
            req = S.required("r01")
            self.assertEqual(len(req), len({S.wid(e) for e in doc["train"]}) + n)


class TestCollect(unittest.TestCase):
    def fake_run(self, runs, wid, changed=False, cand_pass=True, vr_pass=True):
        d = os.path.join(runs, wid.replace("/", "__"))
        os.makedirs(d)
        side = lambda ok: {"compile_rc": 0, "check": {"passed": ok}}  # noqa: E731
        with open(os.path.join(d, "run.json"), "w") as f:
            json.dump({"wid": wid, "sides": {"v1": side(True), "vr": side(vr_pass), "cand": side(cand_pass)}}, f)
        with open(os.path.join(d, "identity.json"), "w") as f:
            json.dump({"changed_vs_vr": changed, "changed_dispatches_vs_vr": []}, f)

    def test_noop_candidate_is_tuning_only(self):
        with workdir():
            os.makedirs("rounds/r09/candidates/c1/build_and_tests")
            with open("rounds/r09/manifest.json", "w") as f:
                json.dump({"round": "r09", "train": [{"family": "famX", "shape": [4, 8], "kind": "normal"},
                                                     {"family": "famX", "shape": [4, 8], "kind": "scaled"}],
                           "eval": {"families": ["famX"], "seed": 1, "shapes_per_family": 6}}, f)
            with open("rounds/r09/candidates/c1/freeze.json", "w") as f:
                json.dump({}, f)
            with open("rounds/r09/candidates/c1/build_and_tests/summary.json", "w") as f:
                json.dump({"steps": [{"name": "build", "exit_code": 0}]}, f)
            self.fake_run("runs", "famX/4x8/normal")
            self.fake_run("runs", "famX/4x8/scaled")
            GC.collect("r09", "c1", "runs", "v1")
            w = G.load("rounds/r09/candidates/c1/workloads.json")
            self.assertFalse(w["famX/4x8/scaled"]["timed"])
            res = G.evaluate("rounds/r09/candidates/c1", G.load("config/experiment.json"))
            self.assertEqual(res["M2"]["status"], "PASS")
            self.assertEqual(res["M3"]["status"], "TUNING_ONLY")
            self.assertEqual(res["decision"], "TUNING_ONLY")

    def test_earlier_eval_set_is_validation(self):
        with workdir():
            os.makedirs("rounds/r09/eval_sets")
            with open("rounds/r09/manifest.json", "w") as f:
                json.dump({"round": "r09", "train": [{"family": "famX", "shape": [4, 8], "kind": "normal"}],
                           "eval": {"families": ["famX"], "seed": 1, "shapes_per_family": 1}}, f)
            for seed, cand, shape in ((1, "c1", [5, 9]), (2, "c2", [6, 7])):
                with open(f"rounds/r09/eval_sets/seed{seed}.json", "w") as f:
                    json.dump({"round": "r09", "opened_for_candidate": cand, "seed": seed,
                               "workloads": [{"family": "famX", "shape": shape, "kind": "normal"}]}, f)
            t = GC.tiers("r09", "c2")
            self.assertEqual(t["famX/6x7/normal"], "eval")
            self.assertEqual(t["famX/5x9/normal"], "validation")
            self.assertEqual(t["famX/4x8/normal"], "train")
            # a repeated gate run of c1 (PROTOCOL section 2): only its new set is eval
            with open("rounds/r09/eval_sets/seed3.json", "w") as f:
                json.dump({"round": "r09", "opened_for_candidate": "c1", "gate_run": 2, "seed": 3,
                           "workloads": [{"family": "famX", "shape": [7, 3], "kind": "normal"}]}, f)
            t = GC.tiers("r09", "c1", 2)
            self.assertEqual((t["famX/7x3/normal"], t["famX/5x9/normal"]), ("eval", "validation"))
            self.assertEqual(GC.tiers("r09", "c1")["famX/5x9/normal"], "eval")
            os.makedirs("rounds/r09/candidates/c1")
            with open("rounds/r09/candidates/c1/freeze.json", "w") as f:
                json.dump({}, f)
            with self.assertRaises(SystemExit):  # gate_run2/gate_run.json missing
                GC.collect("r09", "c1", "runs", "v1", gate_run=2)

    def test_failure_also_at_vr_is_not_new(self):
        res = G.m2({"famE/3/normal": {}, "famE/5/normal": {}},
                   {"famE/3/normal": {"passed": False, "known_failure_at_vr": False, "failed_at_vr": True},
                    "famE/5/normal": {"passed": True}})
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(res["failing_at_vr_excluded"], ["famE/3/normal"])

    def test_new_failure_rejects_and_known_failures(self):
        with workdir():
            os.makedirs("rounds/r09/candidates/c1")
            with open("rounds/r09/manifest.json", "w") as f:
                json.dump({"round": "r09", "train": [{"family": "famX", "shape": [4, 8], "kind": "normal"},
                                                     {"family": "famY", "shape": [2], "kind": "normal"}],
                           "eval": {"families": [], "seed": 1, "shapes_per_family": 6}}, f)
            with open("rounds/r09/candidates/c1/freeze.json", "w") as f:
                json.dump({}, f)
            self.fake_run("runs", "famX/4x8/normal", changed=True, cand_pass=False)
            self.fake_run("runs", "famY/2/normal", cand_pass=False, vr_pass=False)
            GC.known("v1", "runs", "vr", False)
            GC.collect("r09", "c1", "runs", "v1")
            c = G.load("rounds/r09/candidates/c1/correctness.json")
            self.assertTrue(c["famY/2/normal"]["known_failure_at_vr"])
            res = G.evaluate("rounds/r09/candidates/c1", G.load("config/experiment.json"))
            self.assertEqual(res["M2"]["new_failures"], ["famX/4x8/normal"])
            self.assertEqual(res["decision"], "REJECT")


ONCE_SCRIPT = """
import json, os, sys, time
sys.path.insert(0, sys.argv[1])
from harness import common as C
C.LOCK_POLL_S = 0.02
path, made = sys.argv[2], sys.argv[3]
def make():
    with open(made, "a") as f:
        f.write(str(os.getpid()) + "\\n")
    time.sleep(1.5)                       # the other processes arrive while this one is at work
    rec = {"made_by": os.getpid()}
    C.write_json_new(path, rec)
    return rec
print(json.dumps(C.once(path, make)))
"""


class DropFileCacheTests(unittest.TestCase):
    """harness/common.py drop_file_cache: a hint to the kernel, never an error."""

    def test_it_is_applied_where_the_system_has_it_and_ignores_what_is_missing(self):
        import shutil
        import tempfile
        from harness import common as C
        d = tempfile.mkdtemp(prefix="dfc_")
        self.addCleanup(shutil.rmtree, d, True)
        p = os.path.join(d, "a.bin")
        with open(p, "wb") as f:
            f.write(b"x" * (1 << 20))
        n = C.drop_file_cache([p, os.path.join(d, "missing.bin")])
        self.assertEqual(n, 1 if hasattr(os, "posix_fadvise") else 0)
        with open(p, "rb") as f:                       # the data is untouched
            self.assertEqual(len(f.read()), 1 << 20)
        self.assertEqual(C.drop_file_cache([]), 0)


class CheckRunEnvironmentTests(unittest.TestCase):
    """run_workload.py check_env: device_peak_mib must be the program's need, not the client's reserved pool."""

    def test_an_xla_side_runs_its_check_without_preallocation(self):
        RW = load_run_workload()
        from unittest import mock
        with mock.patch.object(RW.C, "side_env", lambda side: {"JAX_PLATFORMS": "cuda", "XLA_SIDE_PLUGIN": side + "/lib/p.so"}):
            meta = {"side": "/snap/v1", "env": None}
            e = RW.check_env(meta)
            self.assertEqual(e["XLA_PYTHON_CLIENT_PREALLOCATE"], "false")
            self.assertEqual(e["XLA_SIDE_PLUGIN"], "/snap/v1/lib/p.so")
            # every other process of the side (compile, kernel count, timing) keeps the default allocator
            self.assertNotIn("XLA_PYTHON_CLIENT_PREALLOCATE", RW.env_of(meta))

    def test_a_reference_side_keeps_its_own_environment(self):
        RW = load_run_workload()
        own = {"CUDA_VISIBLE_DEVICES": "0"}
        e = RW.check_env({"side": "V_cublas", "env": own})
        self.assertEqual(e, own)
        self.assertIsNot(e, own)                       # a copy: the side's environment is not edited
        self.assertIn(True, RW.PREALLOCATION_OFF)
        self.assertIn(False, RW.PREALLOCATION_OFF)


class CacheLockTests(unittest.TestCase):
    """harness/common.py cache_lock and once: jobs on several nodes share artifacts/."""

    def setUp(self):
        from harness import common as C
        self.C = C
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.path = os.path.join(self.tmp, "entry", "meta.json")
        self.lock = self.path + ".lock"
        from unittest import mock
        for name, v in (("LOCK_POLL_S", 0.01), ("LOCK_LIVENESS_S", 0.0)):
            p = mock.patch.object(C, name, v)
            p.start()
            self.addCleanup(p.stop)
        self.err = io.StringIO()                      # a waiting process says on stderr what it waits for
        cm = contextlib.redirect_stderr(self.err)
        cm.__enter__()
        self.addCleanup(cm.__exit__, None, None, None)

    def hold(self, holder):
        os.makedirs(self.lock)
        hp = os.path.join(self.lock, f"holder.{holder['host']}.{holder['pid']}.json")
        with open(hp, "w") as f:
            json.dump(holder, f)
        return hp

    def dead_pid(self):
        import subprocess
        p = subprocess.Popen([sys.executable, "-c", "pass"])
        p.wait()
        return p.pid

    def test_one_process_makes_the_record_and_the_others_read_it(self):
        import subprocess
        made = os.path.join(self.tmp, "made.txt")
        ps = [subprocess.Popen([sys.executable, "-c", ONCE_SCRIPT, TOOLS, self.path, made], stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True) for _ in range(5)]
        res = [p.communicate(timeout=60) for p in ps]
        outs = [json.loads(o) for o, _ in res]
        self.assertEqual([p.returncode for p in ps], [0] * 5)
        self.assertGreaterEqual(sum('"waiting_for"' in e for _, e in res), 1)   # a process that waits says so
        with open(made) as f:
            makers = f.read().split()
        self.assertEqual(len(makers), 1)                                   # made once
        self.assertEqual(outs, [{"made_by": int(makers[0])}] * 5)          # and read by everybody
        self.assertFalse(os.path.exists(self.lock))
        self.assertEqual(sorted(os.listdir(os.path.dirname(self.path))), ["meta.json"])   # no temporary file left

    def test_the_lock_is_released_when_the_work_fails(self):
        with self.assertRaises(SystemExit):
            with self.C.cache_lock(self.path):
                self.assertEqual(len(os.listdir(self.lock)), 1)            # the holder's file
                raise SystemExit("capped precheck failed")
        self.assertFalse(os.path.exists(self.lock))

    def test_a_dead_holder_on_this_node_is_taken_over(self):
        import socket
        self.hold({"host": socket.gethostname(), "pid": self.dead_pid(), "slurm_job_id": None})
        with self.C.cache_lock(self.path, wait_s=20):
            self.assertEqual(os.listdir(self.lock), [f"holder.{socket.gethostname()}.{os.getpid()}.json"])
        self.assertFalse(os.path.exists(self.lock))

    def test_a_live_holder_and_one_that_cannot_be_checked_are_not_taken_over(self):
        import socket
        for holder in ({"host": socket.gethostname(), "pid": os.getpid(), "slurm_job_id": None},   # alive
                       {"host": "another-node", "pid": 4242, "slurm_job_id": None}):                # unknown
            hp = self.hold(holder)
            with self.assertRaises(SystemExit) as e:
                with self.C.cache_lock(self.path, wait_s=0.1):
                    self.fail("entered a held lock")
            self.assertIn(self.lock, str(e.exception))
            self.assertIn('"waiting_for"', self.err.getvalue())
            self.assertTrue(os.path.exists(hp))                             # the holder still holds it
            shutil.rmtree(self.lock)

    def test_a_lock_without_a_holder_file_stops_the_caller_soon(self):
        from unittest import mock
        os.makedirs(self.lock)                                                # created, and its process died at once
        with mock.patch.object(self.C, "LOCK_UNNAMED_S", 0.05):
            with self.assertRaises(SystemExit) as e:
                with self.C.cache_lock(self.path, wait_s=3600):
                    self.fail("entered a held lock")
        self.assertIn("named no holder", str(e.exception))
        self.assertTrue(os.path.isdir(self.lock))                             # not taken over

    def test_a_holder_in_another_job_is_checked_with_squeue(self):
        from unittest import mock
        h = {"host": "another-node", "pid": 4242, "slurm_job_id": "777"}

        def squeue(rc, out="", err=""):
            def run(cmd, **kw):
                self.assertEqual(cmd[:4], ["squeue", "-h", "-j", "777"])
                return mock.Mock(returncode=rc, stdout=out, stderr=err)
            return run
        for run, want in ((squeue(0, "R\n"), True), (squeue(0, ""), False),
                          (squeue(1, err="slurm_load_jobs error: Invalid job id specified"), False),
                          (squeue(1, err="slurm_load_jobs error: Unable to contact slurm controller"), None)):
            with mock.patch.object(self.C.subprocess, "run", run):
                self.assertIs(self.C.holder_alive(h), want)
        with mock.patch.object(self.C.subprocess, "run", mock.Mock(side_effect=FileNotFoundError("squeue"))):
            self.assertIsNone(self.C.holder_alive(h))                       # no Slurm here: cannot be told
        hp = self.hold(h)
        with mock.patch.object(self.C.subprocess, "run", squeue(0, "")):    # the job is gone: take over
            with self.C.cache_lock(self.path, wait_s=20):
                self.assertFalse(os.path.exists(hp))

    def test_an_unfinished_compile_is_removed_before_the_next_one(self):
        from unittest import mock
        RW = load_run_workload()
        d = os.path.join(self.tmp, "compile", "k")
        prog = os.path.join(d, "program")
        os.makedirs(os.path.join(prog, "dump"))
        with open(os.path.join(prog, "dump", "stale.ptx"), "w") as f:      # left by a compile whose job was killed
            f.write(".entry old")

        def capped(cap, log, cmd, env_vars=None, timeout=None):
            self.assertFalse(os.path.exists(prog))                          # the compiler starts from nothing
            os.makedirs(os.path.join(prog, "dump"))
            for name, text in (("compile.json", '{"ok": true}'), ("m.xla", "x")):
                with open(os.path.join(prog, name), "w") as f:
                    f.write(text)
            return {"rc": 0, "timed_out": False, "wall_s": 1.0, "mem_peak_bytes": 1, "log": log, "precheck_failed": False}

        with mock.patch.object(RW.C, "capped", capped), mock.patch.object(RW.C, "side_cmd", lambda *a: ["compile"]), \
                mock.patch.object(RW.C, "side_env", lambda s: {}), mock.patch.object(RW, "compiler_hash", lambda s: "c" * 64), \
                mock.patch.object(RW, "executables", lambda p: {"ptx::new": "h"}), \
                contextlib.redirect_stderr(io.StringIO()) as err:
            meta = RW._compile(d, "k" * 64, "side", "w.mlir", [], None, 60)
        self.assertIn("unfinished_compile_removed", err.getvalue())         # and says so
        self.assertEqual(meta["program"], prog)
        self.assertEqual(os.listdir(os.path.join(prog, "dump")), [])
        self.assertEqual(self.C.load_json(os.path.join(d, "meta.json"))["executables"], {"ptx::new": "h"})

    def test_plugin_hashes_of_two_jobs_both_stay_in_the_cache(self):
        from unittest import mock
        RW = load_run_workload()
        files = []
        for name in ("a.so", "b.so"):
            files.append(os.path.join(self.tmp, name))
            with open(files[-1], "w") as f:
                f.write(name)
        with mock.patch.object(RW.C, "ART", os.path.join(self.tmp, "artifacts")):
            hs = [RW.bin_hash(f) for f in files]
            cache = self.C.load_json(os.path.join(self.tmp, "artifacts", "binhash.json"))
            self.assertEqual(sorted(cache.values()), sorted(hs))
            self.assertEqual(os.listdir(os.path.join(self.tmp, "artifacts")), ["binhash.json"])
            self.assertEqual(RW.bin_hash(files[0]), hs[0])


class PreflightTests(unittest.TestCase):
    NCU_HELP = """  --cache-control arg (=all)            Control the behavior of the GPU caches during profiling. Allowed values:
                                          all
                                          (Flush and disable all GPU caches while profiling)
                                          none
                                          (Don't modify GPU caches)
  --clock-control arg (=base)           Control the behavior of the GPU clocks during profiling. Allowed values:
                                          base
                                          (Lock GPU clocks to base)
                                          none
                                          (Don't lock clocks)
  --replay-mode arg (=kernel)           Mechanism used for replaying a kernel launch multiple times
"""   # ncu 2025.1.0 on Lonestar6, as its --help prints it

    def test_the_clock_values_are_read_from_ncu_help(self):
        import importlib
        P = importlib.import_module("preflight")
        self.assertEqual(P.ncu_clock_values(self.NCU_HELP), ["base", "none"])
        self.assertEqual(P.ncu_clock_values("no such option here"), [])

    def test_a_clock_value_ncu_does_not_know_is_a_problem(self):
        import importlib
        from unittest import mock
        P = importlib.import_module("preflight")
        run = lambda *a, **k: mock.Mock(stdout=self.NCU_HELP, returncode=0)
        with mock.patch.object(P.shutil, "which", lambda n: "/bin/sh"), mock.patch.object(P.subprocess, "run", run):
            self.assertEqual(P.ncu_clock_check("ncu", "base"), ({"configured": "base", "ncu_allows": ["base", "none"]}, None))
            rec, problem = P.ncu_clock_check("ncu", "boost")
            self.assertIn("'boost'", problem)
            rec, problem = P.ncu_clock_check("ncu", None)            # the key is missing from the config
            self.assertIn("None", problem)
        with mock.patch.object(P.shutil, "which", lambda n: None):
            self.assertEqual(P.ncu_clock_check("ncu", "base"), ({"configured": "base", "ncu_allows": None}, None))


class AutotuneSeedTests(unittest.TestCase):
    """harness/xla_side.py: a later side's compile starts from the autotune cache of the side before it."""

    def setUp(self):
        import importlib
        self.X = importlib.import_module("harness.xla_side")
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        # the layout XLA writes: <cache>/<device fingerprint>/<HLO fingerprint>.pb
        self.seed = os.path.join(self.tmp, "seed", "autotune")
        for rel, text in (("4882ef514d13f9de/638c.pb", "gemm: cublaslt, algorithm 10"), ("4882ef514d13f9de/77aa.pb", "conv"),
                          ("4882ef514d13f9de/.tmp_77aa_1_2", "half-written")):
            os.makedirs(os.path.dirname(os.path.join(self.seed, rel)), exist_ok=True)
            with open(os.path.join(self.seed, rel), "w") as f:
                f.write(text)
            os.utime(os.path.join(self.seed, rel), ns=(10 ** 18, 10 ** 18))   # written some time ago
        self.cache = os.path.join(self.tmp, "cand", "autotune")
        os.makedirs(self.cache)

    def test_the_seed_is_copied_as_a_tree(self):
        seeded = self.X.seed_autotune(self.seed, self.cache)
        self.assertEqual(sorted(seeded), ["4882ef514d13f9de/638c.pb", "4882ef514d13f9de/77aa.pb"])
        with open(os.path.join(self.cache, "4882ef514d13f9de", "638c.pb")) as f:
            self.assertEqual(f.read(), "gemm: cublaslt, algorithm 10")
        self.assertFalse(os.path.exists(os.path.join(self.cache, "4882ef514d13f9de", ".tmp_77aa_1_2")))
        self.assertEqual(self.X.seed_autotune(None, os.path.join(self.tmp, "empty")), {})         # no seed
        self.assertEqual(self.X.seed_autotune(os.path.join(self.tmp, "absent"), os.path.join(self.tmp, "empty")), {})

    def test_what_a_compile_tuned_itself_is_counted(self):
        seeded = self.X.seed_autotune(self.seed, self.cache)
        u = self.X.autotune_use(seeded, self.X.autotune_entries(self.cache))                       # every entry reused
        self.assertEqual((u["autotune_seeded_files"], u["autotune_tuned_here"], u["autotune_kept_entries"]), (2, 0, 2))
        # the compiler tuned one seeded instruction again (same choice, new file) and one it had no entry for
        for rel, text in (("4882ef514d13f9de/638c.pb", "gemm: cublaslt, algorithm 10"), ("4882ef514d13f9de/0001.pb", "new fusion")):
            tmp = os.path.join(self.cache, "4882ef514d13f9de", ".tmp_x")
            with open(tmp, "w") as f:
                f.write(text)
            os.replace(tmp, os.path.join(self.cache, rel))
        u = self.X.autotune_use(seeded, self.X.autotune_entries(self.cache))
        self.assertEqual((u["autotune_cache_files"], u["autotune_tuned_here"], u["autotune_kept_entries"]), (3, 2, 1))
        self.assertEqual(u["autotune_new_entries"], ["4882ef514d13f9de/0001.pb"])
        self.assertEqual(u["autotune_rewritten_entries"], [{"entry": "4882ef514d13f9de/638c.pb", "same_choice": True}])

    def test_a_seeded_compile_has_its_own_cache_key(self):
        from unittest import mock
        RW = load_run_workload()
        keys = []

        def once(path, make):
            keys.append(os.path.basename(os.path.dirname(path)))
            return {"key": keys[-1]}
        mlir = os.path.join(self.tmp, "w.mlir")
        with open(mlir, "w") as f:
            f.write("module")
        with mock.patch.object(RW.C, "once", once), mock.patch.object(RW, "compiler_hash", lambda s: "c" * 64), \
                mock.patch.object(RW.C, "target_flags", lambda: []):
            RW.compile_side("side", mlir, 60)
            RW.compile_side("side", mlir, 60, seed={"key": "k1", "program": None})
            RW.compile_side("side", mlir, 60, seed={"key": "k2", "program": None})
            RW.compile_side("side", mlir, 60)
        self.assertEqual(len(set(keys)), 3)             # unseeded, seeded by k1, seeded by k2
        self.assertEqual(keys[0], keys[3])


if __name__ == "__main__":
    unittest.main()
