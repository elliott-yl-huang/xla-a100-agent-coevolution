#!/usr/bin/env python3
"""Static inventory of expert kernel units written for Ampere (sm_80, the A100's architecture).

  inventory_sm80.py KERNEL_REFS_DIR OUT_DIR

A text scan only: source files are read as text and nothing in them is imported, built or run.
It follows the unit definition of the sm_120 study (docs/KERNEL_CORPUS_TO_WORKLOAD_CONTRACTS.md
section 3), so counts are comparable across the team:
  CUTLASS         one unit per unit-test configuration (a TEST case) or per example program
  FlashAttention  one unit per instantiation file

A unit is class "sm80-native" when its own source names the architecture:
  - a CUTLASS TEST body or example that instantiates a kernel with cutlass::arch::Sm80, or
    whose file or directory name carries sm80 / ampere;
  - a FlashAttention instantiation file named *_sm80.cu.
Everything else gets one of the other classes; only sm80-native units enter the A100 corpus
(tiny-meeting rule, 2026-11-24: experts must be written or tuned for the target GPU).

Writes OUT_DIR/units.jsonl (one unit per line) and OUT_DIR/summary.json.
"""
import collections
import json
import os
import re
import sys

SM120 = re.compile(r"sm_?12[01][af]?\b|Sm12[0-9x]|SM12[0-9x]|[Gg]e[Ff]orce")
SM100 = re.compile(r"tcgen05|\bTMEM\b|tmem_|\bUMMA\b|UMMA::|SM100_MMA|Sm10[0-37]|SM10[0-37]|sm_?10[0-37][af]?\b")
SM90 = re.compile(r"wgmma|GMMA::|SM90_\w*_(?:SS|RS)\b|warpgroup_arrive|Sm90|SM90|sm_?90a?\b")
SM89 = re.compile(r"Sm89|SM89|sm_?89\b|float_e4m3_t|float_e5m2_t")
SM80 = re.compile(r"cutlass::arch::Sm80|arch::Sm80\b|SM80_\w+|sm_?80\b|[Aa]mpere")
OLDER_MMA = re.compile(r"arch::Sm7[05]|SM75_\w+|sm_?7[05]\b|nvcuda::wmma|wmma::")

ELEM = {"half_t": "f16", "bfloat16_t": "bf16", "float": "f32", "double": "f64", "tfloat32_t": "tf32",
        "int8_t": "s8", "uint8_t": "u8", "int32_t": "s32", "int4b_t": "s4", "uint4b_t": "u4",
        "uint1b_t": "b1", "int64_t": "s64"}


def strip_comments(t):
    t = re.sub(r"/\*.*?\*/", " ", t, flags=re.S)
    return re.sub(r"//[^\n]*", " ", t)


def klass(text, path):
    """Architecture class of one unit, from its own text and path. First match wins."""
    p = path.lower()
    if SM120.search(text) or re.search(r"sm_?12[01]|geforce", p):
        return "blocked: sm_12x"
    if SM100.search(text) or re.search(r"sm_?10[0-7]|sm1xx|blackwell", p):
        return "blocked: sm_100 family"
    if SM90.search(text) or re.search(r"sm_?90|hopper", p):
        return "blocked: sm_90a"
    if SM89.search(text) or re.search(r"sm_?89", p):
        return "blocked: sm_89 (FP8 tensor cores)"
    if SM80.search(text) or re.search(r"sm_?80|ampere", p):
        return "sm80-native"
    if OLDER_MMA.search(text) or re.search(r"sm_?7[0-5]", p):
        return "portable: older tensor-core path (sm_70/75)"
    return "portable: CUDA cores or generic"


def split_tests(text):
    """[(suite, name, line, body)] for every TEST / TEST_F / TEST_P / TYPED_TEST block."""
    out = []
    for m in re.finditer(r"^[ \t]*(?:TYPED_)?TEST(?:_F|_P)?\s*\(\s*([A-Za-z_0-9]+)\s*,\s*([A-Za-z_0-9]+)\s*\)", text, flags=re.M):
        i = text.find("{", m.end())
        if i < 0:
            continue
        depth, j = 0, i
        while j < len(text):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        out.append((m.group(1), m.group(2), text.count("\n", 0, m.start()) + 1, text[i:j + 1]))
    return out


def shapes(body):
    return [[int(v) for v in s] for s in re.findall(r"GemmShape<\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*>", body)]


def elements(body, file_text):
    """Element types named in the unit (typedefs or direct template arguments), in order of first use."""
    seen = []
    for m in re.finditer(r"\b(?:cutlass::)?(half_t|bfloat16_t|tfloat32_t|int4b_t|uint4b_t|uint1b_t)\b|\b(float|double|int8_t|uint8_t|int32_t)\b", body):
        e = ELEM[m.group(1) or m.group(2)]
        if e not in seen:
            seen.append(e)
    return seen


def evidence(text, path):
    """Why a unit counts as written for sm_80 (the first reason found), or None."""
    if re.search(r"arch::Sm80\b", text):
        return "cutlass::arch::Sm80 in the unit's source"
    if re.search(r"SM80_\w+", text):
        return "SM80_ MMA or copy atom in the unit's source"
    if "ampere" in path.lower():
        return "ampere in the file or directory name"
    if re.search(r"sm_?80", path.lower()):
        return "sm80 in the file name"
    if SM80.search(text):
        return "Sm80 / Ampere named in the unit's source"
    return None


FILE_ELEM = re.compile(r"(?<![a-z0-9])(cf64|cf32|bf16|tf32|f16|f32|f64|s32|s8|u8|s4|u4|b1)[nt]?(?![a-z0-9])")


def file_elements(path):
    """Element types encoded in a CUTLASS test file name, e.g. gemm_f16n_f16t_f32t_tensor_op_f32_sm80."""
    base = os.path.basename(path).replace("_", " ")
    return [m.group(1) for m in FILE_ELEM.finditer(base)]


def cutlass_operator(path, body):
    """Operator semantics of a CUTLASS unit. Decided from the file and directory names, which CUTLASS
    keeps systematic (gemm_f16n_f16t_f32t_tensor_op_f32_sm80.cu, syrk_..., conv2d_wgrad_...); the body
    is used only for the convolution kind. Words such as ComplexTransform appear in almost every
    kernel, so the body is never used to detect complex or sparse kernels."""
    p = path.lower()
    base = os.path.basename(p)
    if "conv3d" in p or "deconv3d" in p:
        kind = "conv3d"
    elif "/conv/" in p or "conv2d" in p or "deconv2d" in p or "_conv" in base or "fprop" in base or "wgrad" in base:
        kind = "conv2d"
    elif re.search(r"syr2k|her2k|rank_?2k", p):
        kind = "rank-2k update"
    elif re.search(r"syrk|herk|rank_?k", p):
        kind = "rank-k update"
    elif "trmm" in p:
        kind = "triangular matmul"
    elif re.search(r"symm|hemm", p):
        kind = "symmetric matmul"
    elif "sparse" in p:
        kind = "structured-sparse gemm"
    elif re.search(r"multistage_mixed|mixed_input", p):
        kind = "mixed-precision gemm"
    elif re.search(r"cf32|cf64|complex|quaternion", p):
        kind = "complex gemm"
    else:
        kind = "gemm"
    if kind in ("conv2d", "conv3d"):
        if re.search(r"wgrad", base) or re.search(r"\bWgrad\b|Conv[23]dWgrad", body):
            return f"{kind} weight gradient"
        if re.search(r"dgrad|deconv|transposed", base) or re.search(r"Conv[23]dDgrad|Deconv", body):
            return f"{kind} data gradient"
        if "depthwise" in base:
            return f"depthwise {kind} forward"
        if "group" in base:
            return f"grouped {kind} forward"
        return f"{kind} forward"
    return kind


def cutlass_layer(path):
    for part, name in (("/gemm/device/", "device kernel"), ("/conv/device/", "device kernel"), ("/conv/device_3x/", "device kernel"),
                       ("/gemm/threadblock/", "threadblock mainloop"), ("/gemm/warp/", "warp-level MMA"),
                       ("/cute/", "CuTe atom or layout"), ("/epilogue/", "epilogue"), ("/examples/", "example program")):
        if part in "/" + path:
            return name
    return "other"


def cutlass_units(root, commit):
    rows = []
    for dp, dns, fs in os.walk(os.path.join(root, "test", "unit")):
        for fn in sorted(fs):
            if not fn.endswith((".cu", ".cpp")):
                continue
            p = os.path.join(dp, fn)
            rel = os.path.relpath(p, root)
            text = strip_comments(open(p, errors="ignore").read())
            for suite, name, line, body in split_tests(text):
                cls = klass(body, rel)
                sh = shapes(body)
                stages = re.findall(r">\s*,\s*(\d+)\s*>\s*;", body) or re.findall(r"NumStages\s*=\s*(\d+)", body)
                rows.append({"source": "CUTLASS", "commit": commit, "file": rel, "line": line, "unit": "unit-test config",
                             "name": f"{suite}.{name}", "class": cls, "layer": cutlass_layer(rel),
                             "operator": cutlass_operator(rel, body), "elements": elements(body, text) or elements(text, text),
                             "threadblock_shape": sh[0] if len(sh) > 0 else None, "warp_shape": sh[1] if len(sh) > 1 else None,
                             "instruction_shape": sh[2] if len(sh) > 2 else None,
                             "stages": int(stages[0]) if stages else None,
                             "file_elements": file_elements(rel),
                             "sm80_evidence": evidence(body, rel) if cls == "sm80-native" else None})
    for dp, dns, fs in os.walk(os.path.join(root, "examples")):
        dns[:] = [d for d in dns if d != "python"]
        for fn in sorted(fs):
            if not fn.endswith(".cu"):
                continue
            p = os.path.join(dp, fn)
            rel = os.path.relpath(p, root)
            text = strip_comments(open(p, errors="ignore").read())
            cls = klass(text, rel)
            rows.append({"source": "CUTLASS", "commit": commit, "file": rel, "line": 1, "unit": "example program",
                         "name": os.path.splitext(fn)[0], "class": cls, "layer": "example program",
                         "operator": cutlass_operator(rel, text), "elements": elements(text, text),
                         "threadblock_shape": (shapes(text) or [None])[0], "warp_shape": None, "instruction_shape": None, "stages": None,
                         "file_elements": file_elements(rel),
                         "sm80_evidence": evidence(text, rel) if cls == "sm80-native" else None})
    return rows


FA2_NAME = re.compile(r"flash_(fwd|bwd)(_split(?:_align)?)?_hdim(\d+)_(fp16|bf16)(_causal)?_sm80\.cu$")
FA3_NAME = re.compile(r"flash_(fwd|bwd)_hdim(\w+?)_(fp16|bf16|e4m3)(.*)_sm(\d+)\.cu$")


def flash_attention_units(root, commit):
    rows = []
    src = os.path.join(root, "csrc", "flash_attn", "src")
    for fn in sorted(os.listdir(src)) if os.path.isdir(src) else []:
        m = FA2_NAME.match(fn)
        if not m:
            continue
        op = {"fwd": "attention forward (prefill)", "bwd": "attention backward"}[m.group(1)]
        if m.group(2):
            op = "attention forward, split-KV (decode)"
        rows.append({"source": "FlashAttention", "commit": commit, "file": f"csrc/flash_attn/src/{fn}", "line": 1,
                     "unit": "FA2 instantiation", "name": fn[:-3], "class": "sm80-native", "layer": "device kernel",
                     "operator": op, "elements": ["f16" if m.group(4) == "fp16" else "bf16"], "head_dim": int(m.group(3)),
                     "causal": bool(m.group(5)), "threadblock_shape": None, "warp_shape": None, "instruction_shape": None,
                     "stages": None, "sm80_evidence": "_sm80 in the instantiation file name"})
    inst = os.path.join(root, "hopper", "instantiations")
    for fn in sorted(os.listdir(inst)) if os.path.isdir(inst) else []:
        m = FA3_NAME.match(fn)
        if not m:
            continue
        arch = m.group(5)
        cls = {"80": "sm80-native", "90": "blocked: sm_90a", "100": "blocked: sm_100 family"}.get(arch, "blocked: sm_90a")
        rows.append({"source": "FlashAttention", "commit": commit, "file": f"hopper/instantiations/{fn}", "line": 1,
                     "unit": "FA3 instantiation", "name": fn[:-3], "class": cls, "layer": "device kernel",
                     "operator": "attention forward (prefill)" if m.group(1) == "fwd" else "attention backward",
                     "elements": [{"fp16": "f16", "bf16": "bf16", "e4m3": "f8e4m3"}[m.group(3)]], "head_dim": m.group(2),
                     "variant": m.group(4).strip("_") or None, "threadblock_shape": None, "warp_shape": None,
                     "instruction_shape": None, "stages": None,
                     "sm80_evidence": "_sm80 in the instantiation file name" if arch == "80" else None})
    return rows


def head(repo):
    """Commit of a clone, read from .git without running git."""
    try:
        h = open(os.path.join(repo, ".git", "HEAD")).read().strip()
        if h.startswith("ref:"):
            h = open(os.path.join(repo, ".git", h.split()[1])).read().strip()
        return h
    except OSError:
        return None


def main():
    refs, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    rows = []
    for name, fn in (("cutlass", cutlass_units), ("flash-attention", flash_attention_units)):
        repo = os.path.join(refs, name)
        if os.path.isdir(repo):
            rows += fn(repo, head(repo))
    rows.sort(key=lambda r: (r["source"], r["file"], r["line"], r["name"]))
    with open(os.path.join(out, "units.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    summ = {}
    for src in sorted({r["source"] for r in rows}):
        rs = [r for r in rows if r["source"] == src]
        nat = [r for r in rs if r["class"] == "sm80-native"]
        summ[src] = {"commit": rs[0]["commit"], "units": len(rs), "by_class": dict(collections.Counter(r["class"] for r in rs)),
                     "by_unit": dict(collections.Counter(r["unit"] for r in rs)),
                     "sm80_native": len(nat), "sm80_native_files": len({r["file"] for r in nat}),
                     "sm80_native_by_operator": dict(collections.Counter(r["operator"] for r in nat).most_common()),
                     "sm80_native_by_layer": dict(collections.Counter(r["layer"] for r in nat).most_common()),
                     "sm80_native_by_evidence": dict(collections.Counter(r["sm80_evidence"] for r in nat).most_common())}
    summ["total_sm80_native"] = sum(v["sm80_native"] for v in summ.values())
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summ, f, indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
