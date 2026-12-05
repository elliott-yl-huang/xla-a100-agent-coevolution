"""Unit tests for tools/usage.py on synthetic transcripts. Standard library only.

Run from the repository root: python3 -m unittest discover -s tools/tests -v
"""
import json
import os
import shutil
import sys
import tempfile
import unittest

TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TOOLS)
import usage as U  # noqa: E402

D = "2026-01-01T"


def call(ts, mid, inp=0, cc=0, cr=0, out=0):
    return {"timestamp": D + ts + "Z", "type": "assistant",
            "message": {"id": mid, "role": "assistant", "usage": {"input_tokens": inp, "cache_creation_input_tokens": cc,
                                                                  "cache_read_input_tokens": cr, "output_tokens": out}}}


def human(ts):
    return {"timestamp": D + ts + "Z", "type": "user", "origin": {"kind": "human"}, "promptSource": "typed",
            "message": {"role": "user", "content": "a question"}}


def other(ts, kind="tool"):
    if kind == "notification":
        return {"timestamp": D + ts + "Z", "type": "user", "origin": {"kind": "task-notification"},
                "message": {"role": "user", "content": "<task-notification>"}}
    return {"timestamp": D + ts + "Z", "type": "user",
            "message": {"role": "user", "content": [{"type": "tool_result", "content": "x"}]}}


def write(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


class TestUsage(unittest.TestCase):
    def setUp(self):
        self.old = os.getcwd()
        self.d = tempfile.mkdtemp()
        os.chdir(self.d)
        for ts, cat in (("10:00:00", "evolution"), ("12:00:00", "admin"), ("12:30:00", "evolution")):
            U.main(["label", cat, "--utc", D + ts + "Z"])
        self.tr = os.path.join(self.d, "transcripts")
        write(os.path.join(self.tr, "main.jsonl"), [
            human("10:00:00"),
            call("10:00:10", "m1", 100, 10, 1000, 5),
            call("10:00:10", "m1", 100, 10, 1000, 5),   # the same message on a second line: counted once
            other("10:10:00"),
            call("10:10:05", "m2", 1, 0, 0, 1),
            human("11:00:00"),                           # the gap before a human prompt is not work
            call("11:00:05", "m3", out=2),
            call("12:10:00", "m4", out=7),               # admin label in force
            other("12:40:00", "notification"),           # a gap ending with a notification counts
        ])
        write(os.path.join(self.tr, "main", "subagents", "agent-a.jsonl"), [
            other("10:20:00"), call("10:30:00", "s1", out=50), other("10:50:00")])
        write(os.path.join(self.tr, "main", "subagents", "agent-b.jsonl"), [
            other("12:05:00"), call("12:06:00", "s2", out=9)])

    def tearDown(self):
        os.chdir(self.old)
        shutil.rmtree(self.d)

    def test_tokens_by_category(self):
        r = U.report([self.tr])
        ev, ad = r["totals"]["evolution"]["tokens"], r["totals"]["admin"]["tokens"]
        self.assertEqual(ev["output"], 5 + 1 + 2 + 50)
        self.assertEqual(ev["all"], 1115 + 2 + 2 + 50)
        self.assertEqual(ev["uncached"], 115 + 2 + 2 + 50)
        self.assertEqual(ev["calls"], 4)
        self.assertEqual(ad["output"], 7 + 9)   # the subagent started under the admin label

    def test_active_time_excludes_waits_for_people(self):
        r = U.report([self.tr])
        # 10:00:00-10:10:05 (605 s) + subagent 10:20-10:50 (1800 s) + 11:00:00-12:00 (3600 s) + 12:30-12:40 (600 s)
        self.assertAlmostEqual(r["totals"]["evolution"]["active_h"], round(6605 / 3600, 3))
        self.assertAlmostEqual(r["totals"]["admin"]["active_h"], round(1800 / 3600, 3))

    def test_cumulative_at_event(self):
        r = U.report([self.tr], extra=[(D + "11:30:00Z", "mid")])
        mid = [s for s in r["series"] if s["event"] == "mid"][0]
        self.assertEqual(mid["evolution"]["tokens"]["output"], 58)
        self.assertAlmostEqual(mid["evolution"]["active_h"], round((605 + 1800 + 1800) / 3600, 3))

    def test_archive_and_checkpoint(self):
        dest = os.path.join(self.d, "archive")
        self.assertEqual(U.archive([self.tr], dest), 3)
        self.assertEqual(U.archive([self.tr], dest), 0)   # unchanged sources are not copied again
        man = json.load(open(os.path.join(dest, "MANIFEST.json")))
        self.assertEqual(len(man["files"]), 3)
        U.main(["checkpoint", "--event", "test", "--transcripts", self.tr, "--dest", dest])
        rec = json.loads(open(U.LEDGER).read().splitlines()[-1])
        self.assertEqual(rec["event"], "test")
        self.assertEqual(rec["evolution"]["tokens"]["output"], 58)


if __name__ == "__main__":
    unittest.main()
