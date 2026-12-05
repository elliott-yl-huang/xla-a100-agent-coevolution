#!/usr/bin/env python3
"""Model suite: import KernelBench level-3 problems and select the suite (references/MODEL_SUITE.md).

  models.py prepare N [--halvings H]
      Run inside a capped scope by `select`; can also be run by hand. In the xla venv, on the CPU:
      import problem N (eval mode, torch.manual_seed(0) before construction, torch.manual_seed(1)
      before get_inputs()), halve the module-level batch_size H times, export through torchax and
      jax to StableHLO with the weights as function inputs, and write the float64 oracle.
      Output: artifacts/models/L3_<N>/h<H>/. The workload id is model/L3_<N>/h<H>.
  models.py select --build V1_BUILD [--out versions/v1/model_suite]
      Walk config model_suite.order group by group and take the first `per_group` problems that are
      eligible (E1, E4, E5) and pass E2 and E3 on v1. Records every check in OUT/eligibility.jsonl
      and writes inputs/model_suite.json once. Resumable: problems with a final result in
      OUT/eligibility.jsonl are not run again. Waits (up to 30 min) while the capped memory
      precheck refuses. prepare first counts the weights on the meta device: if float32 weights
      plus their float64 copy exceed max_host_oracle_gib, the problem is E4-ineligible at once
      (halving the batch cannot help), without allocating them.
      A prepare that fails is E4 (halve) only if it was killed or ran out of memory; otherwise E1.

Oracle and tolerance (PROTOCOL section 3): the reference is the model in float64 on the CPU, from
the same float32 inputs and weights. A side passes if every output is finite and its relative
Frobenius error is <= 2 x the error of torch float32 eager on the CPU + 1e-5.

Import: torchax turns the eval-mode module into a jax function; nothing is decomposed by hand
(references/XLA_INTEGRATION.md section 2). A problem that torchax cannot convert is E1-ineligible.
"""
import argparse
import json
import os
import subprocess
import sys
import time

TOOLS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TOOLS)
from harness import common as C  # noqa: E402

WEIGHTS_TOO_LARGE = 3  # exit code of prepare when the weights alone exceed the host limit
KILLED = (137, 143, 98)  # SIGKILL; SIGTERM from systemd stopping an oom-killed scope; 98 = over the cap where capped.sh cannot enforce it
FINAL = ("selected", "ineligible", "known failure at v1")
# A failed prepare is E4 only when it ran out of host memory; any other error (an import or export
# error, even one raised after a high memory peak) is E1.
OOM_MARKERS = ("MemoryError", "not enough memory", "out of memory", "Cannot allocate memory", "std::bad_alloc")


def out_of_memory(log):
    try:
        with open(log, errors="replace") as f:
            tail = f.read()[-20000:]
    except OSError:
        return False
    return any(m in tail for m in OOM_MARKERS)


def problem_file(n):
    d = C.env()["kernelbench_level3"]
    hits = [f for f in os.listdir(d) if f.startswith(f"{n}_") and f.endswith(".py")]
    if len(hits) != 1:
        raise SystemExit(f"problem {n}: expected one file in {d}, found {hits}")
    return os.path.join(d, hits[0])


def model_dir(n, h):
    return os.path.join(C.ART, "models", C.FRONTEND_TAG, f"L3_{n}", f"h{h}")


def wid_of(n, h):
    return f"model/L3_{n}/h{h}"


# ---------------- prepare (runs in the xla venv, on the CPU) ----------------
def prepare(n, h):
    """Export one model and compute its float64 oracle, once. When two jobs ask for the same model at
    the same time, one prepares it and the other waits and finds it prepared (C.cache_lock)."""
    d = model_dir(n, h)
    with C.cache_lock(d):
        if os.path.exists(os.path.join(d, "case.json")):
            print(json.dumps({"wid": wid_of(n, h), "result": "already prepared", "dir": d}))
            return
        _prepare(n, h, d)


def _prepare(n, h, d):
    import copy
    import runpy

    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import jax
    for k, v in C.FRONTEND.items():  # x64 on, matmul precision "highest" (harness/export.py says why)
        jax.config.update(k, v)
    import jax.numpy as jnp
    import torch
    import torchax

    os.makedirs(d, exist_ok=True)
    g = runpy.run_path(problem_file(n), run_name="kb_problem")
    glob = g["get_inputs"].__globals__
    batch0 = glob.get("batch_size")
    if h:
        if not isinstance(batch0, int):
            raise SystemExit(f"problem {n}: no integer module-level batch_size to halve")
        glob["batch_size"] = max(1, batch0 // (2 ** h))
    limit = C.experiment()["model_suite"]["eligibility"]["max_host_oracle_gib"] << 30
    try:
        with torch.device("meta"):
            mm = g["Model"](*g["get_init_inputs"]())
        numel = sum(t.numel() for t in list(mm.parameters()) + list(mm.buffers()))
        del mm
    except Exception as e:  # noqa: BLE001 - some models cannot be built on the meta device
        numel = None
        print(f"meta-device estimate skipped: {type(e).__name__}: {e}", flush=True)
    # float32 weights plus their float64 copy for the oracle; batch halving cannot reduce this part
    if numel is not None and 12 * numel > limit:
        print(json.dumps({"problem": n, "halvings": h, "weights_numel": numel, "weights_bytes_f32_plus_f64": 12 * numel,
                          "limit_bytes": limit, "result": "weights alone exceed the host oracle limit"}), flush=True)
        os.rmdir(d) if not os.listdir(d) else None
        sys.exit(WEIGHTS_TOO_LARGE)
    torch.manual_seed(0)
    m = g["Model"](*g["get_init_inputs"]()).eval()
    torch.manual_seed(1)
    xs = list(g["get_inputs"]())
    with torch.no_grad():
        y32 = m(*xs)
    y32 = list(y32) if isinstance(y32, (tuple, list)) else [y32]
    m64 = copy.deepcopy(m).double()
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        with torch.no_grad():
            y64 = m64(*[x.double() if x.is_floating_point() else x for x in xs])
    finally:
        torch.set_default_dtype(prev)
    y64 = list(y64) if isinstance(y64, (tuple, list)) else [y64]
    rel = []
    for a, b in zip(y32, y64):
        den = float(b.norm())
        rel.append(float((a.double() - b).norm()) / den if den > 0 else float((a.double() - b).norm()))

    # torch -> jax -> StableHLO. The module's parameters and buffers become function arguments (jax
    # pytree order), followed by the problem's inputs, so no weight is baked into the program.
    params, fn = torchax.extract_jax(m)
    jin = [jnp.asarray(x.numpy()) for x in xs]
    low = jax.jit(fn, keep_unused=True).lower(params, jin)
    with open(os.path.join(d, "w.mlir"), "w") as f:
        f.write(low.as_text())
    paths_leaves, _ = jax.tree_util.tree_flatten_with_path((params, jin))
    args = [(jax.tree_util.keystr(path), __import__("numpy").asarray(leaf)) for path, leaf in paths_leaves]
    dt = {"float32": "torch.float32", "int64": "torch.int64", "int32": "torch.int32", "float16": "torch.float16",
          "bool": "torch.bool", "float64": "torch.float64", "int8": "torch.int8"}
    meta = {"model": True, "problem": n, "file": os.path.basename(problem_file(n)), "batch_size_original": batch0,
            "halvings": h, "batch_size": glob.get("batch_size"), "inputs": [], "refs": [], "outputs": [],
            "tolerance": {"rel_fro_max": 2 * max(rel) + 1e-5, "torch_f32_rel_fro": rel,
                          "rule": "finite and rel_fro <= 2 x torch float32 error + 1e-5"},
            "n_params": len(jax.tree_util.tree_leaves(params)),
            "param_numel": int(sum(int(v.size) for v in jax.tree_util.tree_leaves(params))),
            "frontend": {"torch": torch.__version__, "jax": jax.__version__}}
    nbytes = 0
    for i, (name, arr) in enumerate(args):
        p = os.path.join(d, f"in{i}.bin")
        arr.tofile(p)
        nbytes += arr.nbytes
        meta["inputs"].append({"name": name, "file": p, "shape": list(arr.shape), "dtype": dt[str(arr.dtype)]})
    for i, (a, b) in enumerate(zip(y32, y64)):
        p = os.path.join(d, f"ref{i}.f64.bin")
        with open(p, "wb") as f:
            f.write(b.contiguous().numpy().tobytes())
        meta["refs"].append({"file": p, "shape": list(b.shape), "dtype": "torch.float64"})
        meta["outputs"].append({"shape": list(a.shape), "dtype": str(a.dtype)})
        nbytes += a.numel() * a.element_size()
    meta["bytes_min"] = nbytes
    C.write_json_atomic(os.path.join(d, "case.json"), meta)   # written last: its presence means "prepared"
    # The weights are on disk now; do not leave gigabytes of them in the page cache for the rest of the job.
    C.drop_file_cache([m["file"] for m in meta["inputs"] + meta["refs"]])
    print(json.dumps({"wid": wid_of(n, h), "batch_size": meta["batch_size"], "torch_f32_rel_fro": rel}))


# ---------------- select (main venv or system python) ----------------
def wait_capped(cap, log, cmd, wait_s=1800):
    """C.capped, retried every 30 s while the memory precheck refuses (for example while swap drains
    after a killed scope), for at most wait_s."""
    t0 = time.time()
    while True:
        r = C.capped(cap, log, cmd)
        if not r["precheck_failed"] or time.time() - t0 > wait_s:
            return r
        time.sleep(30)


def run_check(wid, build, out, steps, wait_s=1800):
    """Run run_workload.py for one side; retried while its capped precheck refuses."""
    t0 = time.time()
    while True:
        p = subprocess.run([sys.executable, os.path.join(TOOLS, "run_workload.py"), wid, "--side", f"v1={build}",
                            "--out", out, "--steps", steps], capture_output=True, text=True)
        if "capped precheck failed" not in (p.stdout + p.stderr) or time.time() - t0 > wait_s:
            break
        time.sleep(30)
    run = C.load_json(os.path.join(out, C.safe(wid), "run.json"))
    return p, run


def final_kind(rec):
    """'selected', 'ineligible', 'known failure at v1', or None for a record that settles nothing."""
    res = rec.get("result", "")
    if res == "selected":
        return "selected"
    if "known failure at v1" in res:
        return "known failure at v1"
    if "ineligible" in res:
        return "ineligible"
    return None


def select(build, out):
    """Walk the fixed order (references/MODEL_SUITE.md). Resumable: problems whose final result is
    already in out/eligibility.jsonl are not run again. A redo after a harness fix starts from a
    fresh out directory (move the old one aside, PROTOCOL section 1)."""
    cfg = C.experiment()["model_suite"]
    el = cfg["eligibility"]
    suite_p = os.path.join(C.REPO, "inputs", "model_suite.json")
    if os.path.exists(suite_p):
        raise SystemExit(f"{suite_p} exists; the suite is selected once")
    log_p = os.path.join(out, "eligibility.jsonl")
    done = {}
    if os.path.exists(log_p):
        with open(log_p) as f:
            for ln in f:
                rec = json.loads(ln)
                if final_kind(rec):
                    done[rec["problem"]] = rec
    chosen, known, max_total = [], [], cfg["max_models"]
    for group, order in cfg["order"].items():
        got = 0
        for n in order:
            if got >= cfg["per_group"] or len(chosen) >= max_total:
                break
            if n in done:
                rec = done[n]
                kind = final_kind(rec)
                if kind == "selected":
                    chosen.append(rec["entry"])
                    got += 1
                elif kind == "known failure at v1":
                    known.append({"workload": rec["wid"], "reason": rec["result"]})
                print(json.dumps({"problem": n, "resumed": rec["result"]}), flush=True)
                continue
            rec = {"group": group, "problem": n}
            for h in range(el["max_batch_halvings"] + 1):
                rec.update(halvings=h, wid=wid_of(n, h))
                d = model_dir(n, h)
                if not os.path.exists(os.path.join(d, "case.json")):
                    r = wait_capped("other", d + ".prepare.log", [C.py("xla"), "-I", os.path.abspath(__file__),
                                                                "prepare", str(n), "--halvings", str(h)])
                    rec.update(prepare_rc=r["rc"], host_peak_bytes=r["mem_peak_bytes"], prepare_log=r["log"])
                    if r["precheck_failed"]:
                        raise SystemExit("capped precheck still failing after 30 min; stop and resume later")
                    if r["rc"] == WEIGHTS_TOO_LARGE:
                        rec["result"] = "E4 host memory: the weights alone exceed the limit, halving cannot help: ineligible"
                        break
                    if r["rc"] != 0:
                        if r["rc"] in KILLED or out_of_memory(r["log"]):
                            rec["result"] = "E4 host memory (scope killed or out of memory): halve"
                            continue
                        rec["result"] = "E1 import or oracle failed: ineligible"
                        break
                    if (r["mem_peak_bytes"] or 0) > el["max_host_oracle_gib"] << 30:
                        rec["result"] = "E4 host memory: halve"
                        continue
                p, run = run_check(rec["wid"], build, os.path.join(out, "runs"), "check")
                if run is None:
                    raise SystemExit(f"run_workload.py failed for {rec['wid']} (not an eligibility result); "
                                     f"fix and resume:\n{p.stderr[-2000:]}")
                side = run["sides"]["v1"]
                chk = side.get("check", {})
                if side["compile_rc"] != 0:
                    rec["result"] = "E2 compile failed or exceeded the limit: known failure at v1"
                    known.append({"workload": rec["wid"], "reason": rec["result"]})
                    break
                if (chk.get("device_peak_mib") or 0) > el["max_device_gib"] * 1024:
                    rec["result"] = "E4 device memory: halve"
                    continue
                if not chk.get("passed"):
                    rec["result"] = "E3 oracle failed at v1: known failure at v1"
                    known.append({"workload": rec["wid"], "reason": rec["result"], "check": chk.get("check")})
                    break
                p, run = run_check(rec["wid"], build, os.path.join(out, "runs_count"), "check,count")
                k = (run or {}).get("sides", {}).get("v1", {}).get("count", {}).get("k")
                rec["kernels_per_forward"] = k
                if k is None:
                    rec["result"] = "E5 kernel count failed: ineligible"
                    break
                if k > el["max_kernels_per_forward"]:
                    rec["result"] = "E5 more kernels than the limit: ineligible"
                    break
                rec["result"] = "selected"
                with open(os.path.join(model_dir(n, h), "case.json")) as f:
                    case = json.load(f)
                rec["entry"] = {"name": f"L3_{n}/h{h}", "wid": rec["wid"], "problem": n, "file": case["file"],
                                "group": group, "batch_size": case["batch_size"], "halvings": h, "kernels_per_forward": k}
                chosen.append(rec["entry"])
                got += 1
                break
            else:
                rec["result"] = rec.get("result", "") + "; still over the memory limit after the allowed halvings: ineligible"
            C.append_jsonl(log_p, rec)
            print(json.dumps(rec), flush=True)
    doc = {"rule": "references/MODEL_SUITE.md", "selected_utc": C.utc(), "models": chosen,
           "known_failures_at_v1": known, "eligibility_log": os.path.relpath(log_p, C.REPO)}
    C.write_json_new(suite_p, doc)
    print(f"selected {len(chosen)} models; {len(known)} known failures at v1")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("problem", type=int)
    p.add_argument("--halvings", type=int, default=0)
    s = sub.add_parser("select")
    s.add_argument("--build", required=True)
    s.add_argument("--out", default=os.path.join(C.REPO, "versions", "v1", "model_suite"))
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        prepare(a.problem, a.halvings)
    else:
        select(os.path.abspath(a.build), os.path.abspath(a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
