"""Write one workload's inputs and its float64 oracle (references/PROTOCOL.md section 3).

Usage: python -I make_case.py <family> <kind> <seed> <case_dir> <dim> [<dim> ...]

Writes <case_dir>/in<i>.bin (contract dtype, raw bytes), ref<i>.f64.bin (float64) and case.json
(shapes, dtypes, sha256 of every file, minimal bytes). Refuses to overwrite an existing case.json.
Run in the "main" venv (torch with CUDA on the GPU node), with python -I.
"""
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from harness import workloads as W  # noqa: E402
from harness import shapes as SH  # noqa: E402

fam, kind, seed, d = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
shape = [int(v) for v in sys.argv[5:]]
if os.path.exists(os.path.join(d, "case.json")):
    sys.exit(f"{d}/case.json exists")
os.makedirs(d, exist_ok=True)
F = W.FAMILIES[fam]
inp = F["inputs"](shape, kind, seed)
refs = F["ref64"](inp, shape) if F.get("ref_takes_shape") else F["ref64"](inp)
spec = F["out_spec"](shape)
meta = dict(family=fam, shape=shape, kind=kind, seed=seed, inputs=[], refs=[],
            outputs=[dict(shape=list(s), dtype=str(dt)) for s, dt in spec],
            bytes_min=SH.bytes_min(inp, spec))
for i, t in enumerate(inp):
    p = os.path.join(d, f"in{i}.bin")
    W.save_bin(t, p)
    meta["inputs"].append(dict(name=F["arg_names"][i], file=p, shape=list(t.shape), dtype=str(t.dtype),
                               sha256=hashlib.sha256(open(p, "rb").read()).hexdigest()))
for i, r in enumerate(refs):
    p = os.path.join(d, f"ref{i}.f64.bin")
    W.save_bin(r, p)
    meta["refs"].append(dict(file=p, shape=list(r.shape), dtype="torch.float64",
                             sha256=hashlib.sha256(open(p, "rb").read()).hexdigest()))
if "extra" in F:  # e.g. the torch same-dtype error used by the 2x-torch tolerance rule (GPU)
    meta["extra"] = F["extra"](inp, refs, shape) if F.get("extra_takes_shape") else F["extra"](inp, refs)
    meta["extra_device"] = W.DEV
with open(os.path.join(d, "case.json.tmp"), "w") as f:
    json.dump(meta, f, indent=1)
os.replace(os.path.join(d, "case.json.tmp"), os.path.join(d, "case.json"))
print(json.dumps(dict(family=fam, shape=shape, kind=kind, inputs=[(m["name"], m["shape"], m["dtype"]) for m in meta["inputs"]])))
