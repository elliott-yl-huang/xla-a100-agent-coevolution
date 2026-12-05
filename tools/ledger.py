"""Append-only ledger helpers shared by the tools (references/PROTOCOL.md section 1)."""
import datetime
import hashlib
import json
import os


def utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def append(path, rec):
    rec = {"utc": utc(), **rec}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
    return rec


def write_new(path, obj):
    """Write JSON to a path that must not exist yet (records are never overwritten)."""
    if os.path.exists(path):
        raise SystemExit(f"{path} exists; records are not overwritten")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)


def workload_id(family, shape, kind):
    return f"{family}/{'x'.join(str(int(d)) for d in shape)}/{kind}"
