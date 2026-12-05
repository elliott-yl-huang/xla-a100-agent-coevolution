#!/usr/bin/env python3
"""Token usage and active evolve time from Claude Code transcripts (references/USAGE_ACCOUNTING.md).

Nobody estimates tokens or time by hand: this tool reads the `usage` field and timestamps of the
session transcripts (JSONL, one directory per Claude Code project, subagents under */subagents/), and
prints only aggregates, never message content.

  usage.py label CATEGORY [--note TEXT] [--utc T]
      Append an activity label to versions/usage/labels.jsonl. The main session's calls belong to the
      most recent label at or before their timestamp; a subagent transcript takes the label in force
      when it started. Categories: evolution, framework, review_qa, admin, mixed, pre_run.
  usage.py archive [--transcripts DIR ...] [--dest DIR]
      Copy every transcript (*.jsonl, recursive) under DIR into DEST/<dir name>/..., replacing a copy
      only when the source grew. Writes DEST/MANIFEST.json (path, bytes, sha256). Never deletes.
  usage.py report [--transcripts DIR ...] [--since T] [--at UTC=NAME ...] [--json OUT]
      Totals per category, and cumulative evolution tokens and active hours at each event: every
      version's registered_utc (versions/*/manifest.json), every candidate's frozen_utc
      (rounds/*/candidates/**/freeze.json), every checkpoint, and any --at time.
  usage.py checkpoint --event TEXT [--transcripts DIR ...] [--dest DIR]
      archive, then append the cumulative totals up to now to versions/usage/usage_ledger.jsonl, so
      the numbers survive if the transcripts are later deleted.

Transcript and archive paths come from the arguments, else from config/environment.json keys
`transcripts_dirs` (list) and `transcripts_archive`.

Active time: per transcript, the gaps between consecutive entries (sorted by time) are summed, except
a gap that ends with a human prompt or an automatic continuation after a usage-limit pause; those are
waits for a person or for quota, not work. A gap that ends with a tool result, a task notification or
a subagent hand-back counts: the work, or a job it started, was running. The evolution intervals of
all transcripts are merged before measuring, so concurrent agents are not counted twice.
"""
import argparse
import datetime
import glob
import hashlib
import json
import os
import shutil
import sys

CATEGORIES = ("evolution", "framework", "review_qa", "admin", "mixed", "pre_run")
LABELS = os.path.join("versions", "usage", "labels.jsonl")
LEDGER = os.path.join("versions", "usage", "usage_ledger.jsonl")
COMPONENTS = ("input", "cache_create", "cache_read", "output")


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_ts(s):
    s = s.rstrip("Z")
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M"):
        try:
            return datetime.datetime.strptime(s[:26], fmt).replace(tzinfo=datetime.timezone.utc).timestamp()
        except ValueError:
            continue
    raise ValueError(f"bad timestamp {s!r}")


def append_jsonl(path, rec):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")


def env_paths():
    p = os.path.join("config", "environment.json")
    env = json.load(open(p)) if os.path.exists(p) else {}
    return env.get("transcripts_dirs") or [], env.get("transcripts_archive")


def load_labels(path=LABELS):
    out = []
    if os.path.exists(path):
        for line in open(path):
            if line.strip():
                r = json.loads(line)
                out.append((parse_ts(r["utc"]), r["category"]))
    return sorted(out)


def label_at(labels, t, default="evolution"):
    cat = default
    for lt, c in labels:
        if lt <= t:
            cat = c
        else:
            break
    return cat


def entry_kind(o):
    """'call' (assistant message with usage), 'wait_end' (a human prompt or a continuation after a
    usage-limit pause: the gap before it is not work), or 'other'."""
    m = o.get("message") or {}
    if m.get("role") == "assistant" and m.get("usage"):
        return "call"
    if o.get("type") == "user" and m.get("role") == "user":
        origin = (o.get("origin") or {}).get("kind")
        if origin in ("human", "auto-continuation") or o.get("promptSource") in ("typed", "suggestion_accepted"):
            return "wait_end"
    return "other"


def read_transcript(path):
    """Return (entries sorted by time as (t, kind)), calls {message id: (t, usage)})."""
    entries, calls = [], {}
    with open(path, errors="replace") as f:
        for line in f:
            try:
                o = json.loads(line)
            except ValueError:
                continue
            ts = o.get("timestamp")
            if not ts:
                continue
            t = parse_ts(ts)
            k = entry_kind(o)
            entries.append((t, k))
            if k == "call":
                m = o["message"]
                calls[m.get("id") or o.get("uuid")] = (t, m["usage"])
    entries.sort()
    return entries, calls


def transcript_files(dirs):
    out = []
    for d in dirs:
        out += sorted(glob.glob(os.path.join(d, "**", "*.jsonl"), recursive=True))
    return out


def merge(intervals):
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def measure(merged, lo, hi):
    return sum(max(0.0, min(b, hi) - max(a, lo)) for a, b in merged)


def split_at_labels(a, b, labels):
    """Split [a, b] at label boundaries; yield (a, b, category)."""
    cuts = [lt for lt, _ in labels if a < lt < b]
    pts = [a] + cuts + [b]
    for x, y in zip(pts, pts[1:]):
        yield x, y, label_at(labels, x)


def collect(dirs, labels, since):
    """Return per-category call lists and interval lists, plus per-file totals."""
    calls = {c: [] for c in CATEGORIES}
    ivals = {c: [] for c in CATEGORIES}
    per_file = {}
    for p in transcript_files(dirs):
        entries, cs = read_transcript(p)
        if not entries:
            continue
        sub = os.sep + "subagents" + os.sep in p
        fixed = label_at(labels, entries[0][0]) if sub else None
        tot = dict.fromkeys(COMPONENTS, 0)
        for t, u in cs.values():
            if t < since:
                continue
            cat = fixed or label_at(labels, t)
            calls[cat].append((t, u))
            for k, field in zip(COMPONENTS, ("input_tokens", "cache_creation_input_tokens",
                                             "cache_read_input_tokens", "output_tokens")):
                tot[k] += u.get(field) or 0
        for (t0, _), (t1, k1) in zip(entries, entries[1:]):
            if k1 == "wait_end" or t1 <= since:
                continue
            a = max(t0, since)
            if fixed:
                ivals[fixed].append((a, t1))
            else:
                for x, y, cat in split_at_labels(a, t1, labels):
                    ivals[cat].append((x, y))
        if any(tot.values()):
            per_file[p] = tot
    return calls, {c: merge(v) for c, v in ivals.items()}, per_file


def token_sum(call_list, until=None):
    s = dict.fromkeys(COMPONENTS, 0)
    for t, u in call_list:
        if until is not None and t >= until:
            continue
        s["input"] += u.get("input_tokens") or 0
        s["cache_create"] += u.get("cache_creation_input_tokens") or 0
        s["cache_read"] += u.get("cache_read_input_tokens") or 0
        s["output"] += u.get("output_tokens") or 0
    s["all"] = s["input"] + s["cache_create"] + s["cache_read"] + s["output"]
    s["uncached"] = s["input"] + s["cache_create"] + s["output"]
    s["calls"] = sum(1 for t, _ in call_list if until is None or t < until)
    return s


def default_events():
    ev = []
    for p in sorted(glob.glob(os.path.join("versions", "*", "manifest.json"))):
        m = json.load(open(p))
        if m.get("registered_utc"):
            ev.append((m["registered_utc"], f"register {m.get('version', os.path.basename(os.path.dirname(p)))}"))
    for p in sorted(glob.glob(os.path.join("rounds", "*", "candidates", "**", "freeze.json"), recursive=True)):
        m = json.load(open(p))
        if m.get("frozen_utc"):
            ev.append((m["frozen_utc"], f"freeze {os.path.relpath(os.path.dirname(p), 'rounds')}"))
    if os.path.exists(LEDGER):
        for line in open(LEDGER):
            if line.strip():
                r = json.loads(line)
                ev.append((r["utc"], f"checkpoint {r.get('event', '')}"))
    return ev


def report(dirs, since_s=None, extra=(), labels_path=LABELS):
    labels = load_labels(labels_path)
    if since_s is None:
        ev = [lt for lt, c in labels if c == "evolution"]
        since = ev[0] if ev else 0.0
    else:
        since = parse_ts(since_s)
    calls, ivals, per_file = collect(dirs, labels, since)
    events = sorted(set(default_events()) | set(extra))
    series = []
    for ts, name in events:
        t = parse_ts(ts)
        if t < since:
            continue
        series.append({"utc": ts, "event": name,
                       "evolution": {"tokens": token_sum(calls["evolution"], t),
                                     "active_h": round(measure(ivals["evolution"], since, t) / 3600, 3)},
                       "mixed": {"tokens": token_sum(calls["mixed"], t),
                                 "active_h": round(measure(ivals["mixed"], since, t) / 3600, 3)}})
    totals = {c: {"tokens": token_sum(calls[c]), "active_h": round(measure(ivals[c], since, 1e12) / 3600, 3)}
              for c in CATEGORIES}
    union = merge(ivals["evolution"] + ivals["mixed"])
    return {"since_utc": datetime.datetime.fromtimestamp(since, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "transcripts": dirs, "labels": labels_path, "rule": "references/USAGE_ACCOUNTING.md",
            "totals": totals,
            "evolution_plus_mixed_active_h": round(measure(union, since, 1e12) / 3600, 3),
            "series": series, "per_file": per_file}


def archive(dirs, dest):
    os.makedirs(dest, exist_ok=True)
    man_p = os.path.join(dest, "MANIFEST.json")
    man = json.load(open(man_p)) if os.path.exists(man_p) else {"files": {}}
    copied = 0
    for d in dirs:
        base = os.path.basename(os.path.normpath(d))
        for p in transcript_files([d]):
            rel = os.path.join(base, os.path.relpath(p, d))
            out = os.path.join(dest, rel)
            size = os.path.getsize(p)
            if os.path.exists(out) and os.path.getsize(out) >= size:
                continue
            os.makedirs(os.path.dirname(out), exist_ok=True)
            shutil.copy2(p, out)
            h = hashlib.sha256(open(out, "rb").read()).hexdigest()
            man["files"][rel] = {"bytes": size, "sha256": h, "copied_utc": utc_now()}
            copied += 1
    man["updated_utc"] = utc_now()
    with open(man_p, "w") as f:
        json.dump(man, f, indent=1, sort_keys=True)
    return copied


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("label")
    a.add_argument("category", choices=CATEGORIES)
    a.add_argument("--note", default="")
    a.add_argument("--utc")
    a.add_argument("--backfill", action="store_true", help="label reconstructed after the fact")
    for name in ("archive", "report", "checkpoint"):
        b = sp.add_parser(name)
        b.add_argument("--transcripts", nargs="+")
        b.add_argument("--dest")
        b.add_argument("--since")
        b.add_argument("--at", nargs="*", default=[], help="UTC=NAME")
        b.add_argument("--json")
        b.add_argument("--event", default="")
    args = ap.parse_args(argv)
    if args.cmd == "label":
        rec = {"utc": args.utc or utc_now(), "category": args.category, "note": args.note}
        if args.backfill:
            rec["backfill"] = True
        append_jsonl(LABELS, rec)
        print(json.dumps(rec))
        return 0
    env_dirs, env_dest = env_paths()
    dirs = args.transcripts or env_dirs
    dest = args.dest or env_dest
    if not dirs:
        sys.exit("no transcript directories: pass --transcripts or set transcripts_dirs in config/environment.json")
    if args.cmd in ("archive", "checkpoint"):
        if not dest:
            sys.exit("no archive directory: pass --dest or set transcripts_archive in config/environment.json")
        n = archive(dirs, dest)
        if args.cmd == "archive":
            print(json.dumps({"archived_files": n, "dest": dest}))
            return 0
    extra = [tuple(x.split("=", 1)) for x in args.at]
    if args.cmd == "checkpoint":
        now = utc_now()
        r = report(dirs, args.since, extra + [(now, f"checkpoint {args.event}")])
        last = [s for s in r["series"] if s["utc"] == now][-1]
        rec = {"utc": now, "event": args.event, "since_utc": r["since_utc"], "evolution": last["evolution"],
               "mixed": last["mixed"], "totals": {c: v["tokens"]["all"] for c, v in r["totals"].items()},
               "archive": dest}
        append_jsonl(LEDGER, rec)
        print(json.dumps(rec))
        return 0
    r = report(dirs, args.since, extra)
    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(r, f, indent=1)
    print(json.dumps({"since_utc": r["since_utc"], "totals": {c: {"all": v["tokens"]["all"], "output": v["tokens"]["output"],
                                                                  "active_h": v["active_h"]} for c, v in r["totals"].items()},
                      "events": len(r["series"])}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
