"""The sides of a pairing that are not XLA: per family, its vendor and torch references and its
expert kernel (references/EXPERT_EVIDENCE.md section 4). Imported in the "main" venv (torch with
CUDA). A family without an entry here cannot be paired yet.

Each side is a dict with
  kind    "expert" | "vendor" | "torch-generic"
  setup   (inputs on the GPU, shape) -> state        untimed: layout or dtype preparation
  call    (state) -> raw outputs                     timed: exactly the kernels of one call
  finish  (raw outputs, shape) -> contract outputs   untimed: back to the contract's layout and dtype
  and, for an expert, "lib" (path under expert_builds), "tuned_for", "corpus" (how it maps to
  the corpus) and "static_class".
References are timed and checked but never inspected. Vendor references use TF32-free settings
for f32 contracts, as the contracts require.
"""
import ctypes
import os

import torch

from harness.workloads import fam19_torch_fp16 as W_fam19

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def _ident(raw, shape):
    return raw


def _lib(path, fn, argtypes):
    lib = ctypes.CDLL(path)
    f = getattr(lib, fn)
    f.argtypes, f.restype = argtypes, ctypes.c_int
    err = getattr(lib, fn.split("_")[0] + "_last_error")
    err.restype = ctypes.c_int
    return f, err


def _ptr(t):
    return ctypes.c_void_p(t.data_ptr())


# ---- fam01: fp16 GEMM, A [M, K] x B [K, N] -> [M, N] fp16 (f32 accumulate) ----
def fam01_expert(cfg):
    """CUTLASS GemmUniversal for cutlass::arch::Sm80, the configuration of example 47
    (threadblock 128x128x32, warp 64x64x32, mma 16x8x16, 4 stages), f32 accumulator.
    cfg 0 stream-K, 1 data-parallel, 2 and 3 serial split-K with 2 and 4 slices."""
    def setup(ins, shape, lib_path):
        a, b = (t.contiguous() for t in ins)
        M, N, K = shape
        d = torch.empty(M, N, dtype=torch.float16, device=a.device)
        f, err = _lib(lib_path, "fam01_gemm", [ctypes.c_int] * 4 + [ctypes.c_void_p] * 3)
        return dict(a=a, b=b, d=d, f=f, err=err, dims=(M, N, K))

    def call(st):
        M, N, K = st["dims"]
        rc = st["f"](cfg, M, N, K, _ptr(st["a"]), _ptr(st["b"]), _ptr(st["d"]))
        if rc != 0:
            raise RuntimeError(f"fam01_gemm cfg {cfg} returned {rc} (1: the kernel refuses this shape)")
        return [st["d"]]

    return dict(kind="expert", setup=setup, call=call, finish=_ident, lib="cutlass_pairing/libcutlass_fam01.so",
                tuned_for="sm_80 family", static_class="sm80-native", provenance="harness-instantiated template",
                corpus="family gemm | 16-bit float; examples/47_ampere_gemm_universal_streamk (cutlass::arch::Sm80)")


def _cutlass(fn_name, n_ints, n_ptrs, corpus, alloc, args, desc):
    """An expert wrapper with the signature int f(ints..., pointers...): outputs are allocated in
    setup, so a timed call launches the kernel and nothing else."""
    def setup(ins, shape, lib_path):
        ins = [t.contiguous() for t in ins]
        outs = alloc(ins, shape)
        f, err = _lib(lib_path, fn_name, [ctypes.c_int] * n_ints + [ctypes.c_void_p] * n_ptrs)
        return dict(ins=ins, outs=outs, f=f, err=err, shape=shape)

    def call(st):
        ints, ptrs, result = args(st["shape"], st["ins"], st["outs"])
        rc = st["f"](*ints, *[_ptr(t) for t in ptrs])
        if rc != 0:
            raise RuntimeError(f"{fn_name} returned {rc} (the kernel refuses this shape or failed)")
        return result

    return dict(kind="expert", setup=setup, call=call, finish=_ident, lib="cutlass_pairing/lib" + fn_name.split("_")[0].replace("fam", "cutlass_fam") + ".so",
                tuned_for="sm_80 family", static_class="sm80-native", provenance="harness-instantiated template", corpus=corpus, doc=desc)


def _f16(*shape, like):
    return torch.empty(*shape, dtype=torch.float16, device=like.device)


# fam16: A [Bt, M, K], B [Bt, N, K] -> softmax(A @ B^T) [Bt, M, N] fp16; d is the kernel's logits scratch
FAM16 = _cutlass("fam16_gemm_softmax", 4, 4, "examples/35_gemm_softmax (cutlass::arch::Sm80, GemmSoftmax, 3 stages)",
                 alloc=lambda ins, s: [_f16(s[0], s[1], s[2], like=ins[0]), _f16(s[0], s[1], s[2], like=ins[0])],
                 args=lambda s, ins, outs: ((s[0], s[1], s[2], s[3]), (ins[0], ins[1], outs[0], outs[1]), [outs[1]]),
                 desc="CUTLASS example 35: GEMM with the row softmax in the same pass")
# fam17: x [N, H, W, C] fp16 NHWC, w [K, R, R, C] fp16 -> y [N, H', W', K] f32, stride 1, pad R // 2
FAM17 = _cutlass("fam17_conv", 6, 3, "conv2d forward | 16-bit float; examples/16_ampere_tensorop_conv2dfprop (cutlass::arch::Sm80)",
                 alloc=lambda ins, s: [torch.empty(s[0], s[1] + 2 * (s[5] // 2) - s[5] + 1, s[2] + 2 * (s[5] // 2) - s[5] + 1, s[4],
                                                   dtype=torch.float32, device=ins[0].device)],
                 args=lambda s, ins, outs: (tuple(s), (ins[0], ins[1], outs[0]), [outs[0]]),
                 desc="CUTLASS example 16: implicit-GEMM conv2d fprop, f32 accumulate")
# fam19: x [N, H, W, C] fp16 NHWC, w [C, R, R, K] fp16 -> y [N, 2H, 2W, K] fp16 (transposed conv as strided dgrad)
FAM19 = _cutlass("fam19_convT", 6, 3, "conv2d data gradient | 16-bit float; examples/34_transposed_conv2d (cutlass::arch::Sm80)",
                 alloc=lambda ins, s: [_f16(s[0], 2 * s[1], 2 * s[2], s[4], like=ins[0])],
                 args=lambda s, ins, outs: (tuple(s), (ins[0], ins[1], outs[0]), [outs[0]]),
                 desc="CUTLASS example 34: transposed conv2d as a strided conv2d dgrad")
# fam19, corpus unit K0884 (r05): the strided-dgrad unit test's kernel, same problem and signature, same library
FAM19_K0884 = _cutlass("fam19_convTk0884", 6, 3, "conv2d data gradient | 16-bit float; K0884 test/unit/conv/device/"
                       "conv2d_strided_dgrad_implicit_gemm_swizzling4_sm80.cu (cutlass::arch::Sm80)",
                       alloc=lambda ins, s: [_f16(s[0], 2 * s[1], 2 * s[2], s[4], like=ins[0])],
                       args=lambda s, ins, outs: (tuple(s), (ins[0], ins[1], outs[0]), [outs[0]]),
                       desc="CUTLASS unit K0884: strided implicit-GEMM dgrad 128x64x32, 3 stages, swizzle 4, f32 accumulate")


def _plain(fn, kind):
    return dict(kind=kind, setup=lambda ins, shape, lib=None: list(ins), call=lambda st: fn(*st), finish=_ident)


# ---- fam04: f32 GEMM at f32 accuracy, A [M, K] x B [K, N] -> C [M, N] f32, all row-major (wired 2026-11-30, round r04).
# inputs/expert_wrappers/fam04/cutlass_fam04.cu: one configuration per sm80-native corpus unit; its header states the
# deviations (the contract's layouts; cfg 5's alignment 1).
FAM04_UNITS = [
    (0, "E1_K0434_simt128x128", "K0434", "test/unit/gemm/device/simt_sgemm_tn_sm80.cu:111", "SIMT sgemm, 128x128x8, warp 32x64x8, 3 stages"),
    (1, "E1_K0449_simt128x256", "K0449", "test/unit/gemm/device/simt_sgemm_tn_sm80.cu:263", "SIMT sgemm, 128x256x8, warp 64x64x8, 3 stages"),
    (2, "E1_K0445_simt64x64", "K0445", "test/unit/gemm/device/simt_sgemm_tn_sm80.cu:82", "SIMT sgemm, 64x64x8, warp 32x64x8, 3 stages"),
    (3, "E1_K0440_simt32x64", "K0440", "test/unit/gemm/device/simt_sgemm_tn_sm80.cu:53", "SIMT sgemm, 32x64x8, warp 32x64x8, 4 stages"),
    (4, "E1_K0810_3xtf32", "K0810", "examples/27_ampere_3xtf32_fast_accurate_tensorop_gemm",
     "3xTF32 tensor op (OpMultiplyAddFastF32), 128x64x16, warp 64x32x16, mma 16x8x8, 3 stages, alignment 4"),
    (5, "E1_K0810_3xtf32_align1", "K0810", "examples/27_ampere_3xtf32_fast_accurate_tensorop_gemm",
     "example 27's configuration with alignment 1 (stated deviation: the example's alignment 4 refuses N or K not a multiple of 4, i.e. every fam04 training shape)"),
    (6, "E1_K0447_cute_simt", "K0447", "test/unit/gemm/device/sm80_gemm_f32_f32_f32_simt.cu:54",
     "CUTLASS 3 SIMT, the test's default Sm80 configuration, f32 column-major x3 through C^T = B^T A^T; refuses odd N (8-byte copies of A')"),
]


def fam04_expert(cfg, unit, source, desc):
    def setup(ins, shape, lib_path):
        a, b = (t.contiguous() for t in ins)
        M, N, K = shape
        d = torch.empty(M, N, dtype=torch.float32, device=a.device)
        f, err = _lib(lib_path, "fam04_gemm", [ctypes.c_int] * 4 + [ctypes.c_void_p] * 3)
        return dict(a=a, b=b, d=d, f=f, err=err, dims=(M, N, K))

    def call(st):
        M, N, K = st["dims"]
        rc = st["f"](cfg, M, N, K, _ptr(st["a"]), _ptr(st["b"]), _ptr(st["d"]))
        if rc != 0:
            raise RuntimeError(f"fam04_gemm cfg {cfg} returned {rc} (1: the kernel refuses this shape)")
        return [st["d"]]

    return dict(kind="expert", setup=setup, call=call, finish=_ident, lib="cutlass_pairing/libcutlass_fam04.so",
                tuned_for="sm_80 family", static_class="sm80-native", provenance="harness-instantiated template",
                corpus=f"unit {unit} | gemm, f32; {source} (cutlass::arch::Sm80)", doc=desc)


# ---- fam14: grouped GEMM fp16, A_cat [sum M_i, K] x B [G, K, N] -> C_cat [sum M_i, N] fp16; shape (N, K, M_1, ..., M_G)
def fam14_expert():
    """CUTLASS example 24's grouped GEMM, unchanged configuration (inputs/expert_wrappers/fam14/cutlass_fam14.cu, the
    IREE part's wrapper): column-major problems C_i^T = B_i^T A_i^T, i.e. problem i is (N, M_i, K) with A' = B_i
    ([N, K], ld N), B' = A_i ([K, M_i], ld K) and D' = C_i ([N, M_i], ld N). Problem sizes, pointer and stride arrays
    are built on the device in setup, so the timed call launches the grouped kernel and nothing else."""
    def setup(ins, shape, lib_path):
        a, b = (t.contiguous() for t in ins)
        N, K, ms = int(shape[0]), int(shape[1]), [int(m) for m in shape[2:]]
        G, dev, es = len(ms), a.device, a.element_size()
        c = torch.empty(sum(ms), N, dtype=torch.float16, device=dev)
        offs = [0]
        for m in ms:
            offs.append(offs[-1] + m)
        mnk = [v for m in ms for v in (N, m, K)]
        i64 = dict(dtype=torch.int64, device=dev)
        st = dict(a=a, b=b, c=c, G=G, host=(ctypes.c_int * (3 * G))(*mnk),
                  problems=torch.tensor(mnk, dtype=torch.int32, device=dev),
                  pa=torch.tensor([b.data_ptr() + i * K * N * es for i in range(G)], **i64),
                  pb=torch.tensor([a.data_ptr() + offs[i] * K * es for i in range(G)], **i64),
                  pd=torch.tensor([c.data_ptr() + offs[i] * N * es for i in range(G)], **i64),
                  lda=torch.full((G,), N, **i64), ldb=torch.full((G,), K, **i64), ldd=torch.full((G,), N, **i64))
        st["f"], st["err"] = _lib(lib_path, "fam14_grouped", [ctypes.c_int, ctypes.POINTER(ctypes.c_int)] + [ctypes.c_void_p] * 7)
        return st

    def call(st):
        rc = st["f"](st["G"], st["host"], *[_ptr(st[k]) for k in ("problems", "pa", "pb", "pd", "lda", "ldb", "ldd")])
        if rc != 0:
            raise RuntimeError(f"fam14_grouped returned {rc} (1: the kernel refuses this shape)")
        return [st["c"]]

    return dict(kind="expert", setup=setup, call=call, finish=_ident, lib="cutlass_pairing/libcutlass_fam14.so",
                tuned_for="sm_80 family", static_class="sm80-native", provenance="harness-instantiated template",
                corpus="unit K0465 | grouped gemm, 16-bit float; examples/24_gemm_grouped (cutlass::arch::Sm80)",
                doc="CUTLASS example 24: GemmGrouped, 128x128x32 / 64x64x32 / 16x8x16, 4 stages, device-only scheduler")


def _fam14_views(ins, shape, lib=None):
    a, b = ins
    N, ms = int(shape[0]), [int(m) for m in shape[2:]]
    c = torch.empty(sum(ms), N, dtype=torch.float16, device=a.device)
    views, off = [], 0
    for i, m in enumerate(ms):
        views.append((a[off:off + m], b[i], c[off:off + m]))
        off += m
    return dict(views=views, c=c)


def _fam14_per_group(st):
    """per-group cuBLAS fp16 matmuls written into the rows of one output (no concatenation kernel)"""
    for x, w, o in st["views"]:
        torch.matmul(x, w, out=o)
    return [st["c"]]


def _fam14_grouped_mm_setup(ins, shape, lib=None):
    a, b = ins
    ends, s = [], 0
    for m in shape[2:]:
        s += int(m)
        ends.append(s)
    return dict(a=a, b=b, offs=torch.tensor(ends, dtype=torch.int32, device=a.device))


def _fam17_setup(ins, shape, lib=None):
    x, w = ins
    return [x.permute(0, 3, 1, 2).float().contiguous(memory_format=torch.channels_last),
            w.permute(0, 3, 1, 2).float().contiguous(memory_format=torch.channels_last)]


def _fam16_ref(a, b):
    return [torch.softmax(torch.matmul(a, b.transpose(-1, -2)), -1)]


# ---- fam20: attention backward. q, k, v, dO [B, H, S, D] fp16 -> dq, dk, dv fp16; non-causal, scale 1/sqrt(D).
# The contract's timing rule: every side computes its own forward pass (o and the softmax statistics)
# inside the timed call, as the compiled program does.
def _sdpa_fb(backend):
    """torch scaled_dot_product_attention and its autograd backward, with one of torch's CUDA backends
    (torch.nn.attention.SDPBackend). A backend that cannot run the case fails the side's check; the
    contract asks for "each backend that runs"."""
    def setup(ins, shape, lib=None):
        q, k, v, do = ins
        return dict(q=q.clone().requires_grad_(True), k=k.clone().requires_grad_(True), v=v.clone().requires_grad_(True), do=do)

    def call(st):
        from torch.nn.attention import SDPBackend, sdpa_kernel
        with sdpa_kernel([getattr(SDPBackend, backend)]):
            o = torch.nn.functional.scaled_dot_product_attention(st["q"], st["k"], st["v"])
            return list(torch.autograd.grad(o, (st["q"], st["k"], st["v"]), st["do"]))

    return dict(kind="vendor", setup=setup, call=call, finish=_ident)


def _fa2_module(lib_path):
    """FlashAttention-2's own extension module, built for sm_80 by inputs/expert_wrappers/build_fa2_sm80.sh.
    Loaded from its file: the library's Python package is not imported."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("flash_attn_2_cuda", lib_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _bshd(t):
    """The contracts' [B, H, S, D] as FlashAttention's [B, S, H, D], contiguous."""
    return t.transpose(1, 2).contiguous()


def fam20_fa2():
    """FlashAttention-2 forward and backward for sm_80 (flash_fwd_hdim128_fp16_sm80, flash_bwd_hdim128_fp16_sm80),
    through the module's entry points fwd and bwd with the arguments that the library's own
    flash_attn_interface._flash_attn_forward and _flash_attn_backward pass at the pinned commit:
    no dropout, not causal, no window, no softcap, no alibi; the forward allocates its output, the
    gradients are written into tensors allocated before the call."""
    def setup(ins, shape, lib_path):
        q, k, v, do = (_bshd(t) for t in ins)
        return dict(fa=_fa2_module(lib_path), q=q, k=k, v=v, do=do, dq=torch.empty_like(q), dk=torch.empty_like(k),
                    dv=torch.empty_like(v), scale=q.shape[-1] ** -0.5)

    def call(st):
        fa, sc = st["fa"], st["scale"]
        out, lse, _, _ = fa.fwd(st["q"], st["k"], st["v"], None, None, 0.0, sc, False, -1, -1, 0.0, False, None)
        fa.bwd(st["do"], st["q"], st["k"], st["v"], out, lse, st["dq"], st["dk"], st["dv"], None, 0.0, sc, False, -1, -1, 0.0,
               False, None, None)
        return [st["dq"], st["dk"], st["dv"]]

    return dict(kind="expert", setup=setup, call=call, finish=lambda raw, shape: [t.transpose(1, 2).contiguous() for t in raw],
                lib="flash_attn_sm80/flash_attn_2_cuda.so", tuned_for="sm_80 family", static_class="sm80-native",
                provenance="library entry points",
                corpus="attention backward | 16-bit float; csrc/flash_attn/src/flash_fwd_hdim128_fp16_sm80.cu and "
                       "flash_bwd_hdim128_fp16_sm80.cu (FlashAttention-2)")


# ---- fam11: attention prefill forward. q, k, v [B, H, S, D] fp16 -> o [B, H, S, D] fp16; non-causal, scale 1/sqrt(D).
def _sdpa_f(backend):
    """torch scaled_dot_product_attention (forward only) with one of torch's CUDA backends
    (torch.nn.attention.SDPBackend). A backend that cannot run the case fails the side's check; the
    contract asks for each backend that runs."""
    def call(st):
        from torch.nn.attention import SDPBackend, sdpa_kernel
        with sdpa_kernel([getattr(SDPBackend, backend)]):
            return [torch.nn.functional.scaled_dot_product_attention(*st)]

    return dict(kind="vendor", setup=lambda ins, shape, lib=None: list(ins), call=call, finish=_ident)


def fam11_fa2():
    """FlashAttention-2 forward for sm_80 (flash_fwd_hdim128_fp16_sm80), through the module's entry point fwd
    with the arguments that the library's own flash_attn_interface._flash_attn_forward passes at the pinned
    commit for flash_attn_func's defaults: no dropout, not causal, no window, no softcap, no alibi, no
    softmax returned; the call allocates its output, as the library's does. The same entry point and
    arguments as the forward half of fam20's expert."""
    def setup(ins, shape, lib_path):
        q, k, v = (_bshd(t) for t in ins)
        return dict(fa=_fa2_module(lib_path), q=q, k=k, v=v, scale=q.shape[-1] ** -0.5)

    def call(st):
        out, _, _, _ = st["fa"].fwd(st["q"], st["k"], st["v"], None, None, 0.0, st["scale"], False, -1, -1, 0.0, False,
                                    None)
        return [out]

    return dict(kind="expert", setup=setup, call=call, finish=lambda raw, shape: [raw[0].transpose(1, 2).contiguous()],
                lib="flash_attn_sm80/flash_attn_2_cuda.so", tuned_for="sm_80 family", static_class="sm80-native",
                provenance="library entry points",
                corpus="attention prefill forward | 16-bit float; csrc/flash_attn/src/flash_fwd_hdim128_fp16_sm80.cu "
                       "(FlashAttention-2)")


SIDES = {
    "fam01": {
        "V_cublas": _plain(lambda a, b: [torch.matmul(a, b)], "vendor"),
        **{f"E1_cutlass47_cfg{c}": fam01_expert(c) for c in range(4)},
    },
    "fam04": {"V_cublas": _plain(lambda a, b: [torch.matmul(a, b)], "vendor"),
              **{name: fam04_expert(cfg, unit, src, desc) for cfg, name, unit, src, desc in FAM04_UNITS}},
    "fam05": {"V_cublas_bmm": _plain(lambda a, b: [torch.bmm(a, b)], "vendor")},
    "fam09": {"V_torch_sdpa": _plain(lambda q, k, v: [torch.nn.functional.scaled_dot_product_attention(q, k, v)], "vendor")},
    "fam11": {"V_sdpa_flash": _sdpa_f("FLASH_ATTENTION"), "V_sdpa_efficient": _sdpa_f("EFFICIENT_ATTENTION"),
              "V_sdpa_cudnn": _sdpa_f("CUDNN_ATTENTION"), "E1_fa2_fwd": fam11_fa2()},
    "fam14": {"V_cublas_loop": dict(kind="vendor", setup=_fam14_views, call=_fam14_per_group, finish=_ident),
              "V_grouped_mm": dict(kind="vendor", setup=_fam14_grouped_mm_setup, finish=_ident,
                                         call=lambda st: [torch._grouped_mm(st["a"], st["b"], offs=st["offs"])]),
              "E1_cutlass24": fam14_expert()},
    "fam16": {"V_cublas_softmax": _plain(_fam16_ref, "vendor"), "E1_cutlass35": FAM16},
    "fam17": {"V_cudnn": dict(kind="vendor", setup=_fam17_setup,
                              call=lambda st: [torch.nn.functional.conv2d(st[0], st[1], padding=st[1].shape[2] // 2)],
                              finish=lambda raw, shape: [raw[0].permute(0, 2, 3, 1).contiguous()]),
              "E1_cutlass16": FAM17},
    "fam19": {"V_cudnn": _plain(lambda x, w: [W_fam19(x, w)], "vendor"), "E1_cutlass34": FAM19, "E1_K0884_sdgrad_swz4": FAM19_K0884},
    "fam20": {"V_sdpa_fb_flash": _sdpa_fb("FLASH_ATTENTION"), "V_sdpa_fb_efficient": _sdpa_fb("EFFICIENT_ATTENTION"),
              "V_sdpa_fb_cudnn": _sdpa_fb("CUDNN_ATTENTION"), "E1_fa2_fwdbwd": fam20_fa2()},
}


def sides(family, expert_builds=None):
    """{name: side} of a family; an expert whose library has not been built is left out and named."""
    out, missing = {}, []
    for name, s in SIDES.get(family, {}).items():
        if s["kind"] == "expert":
            p = os.path.join(expert_builds or "", s["lib"])
            if not os.path.exists(p):
                missing.append({"side": name, "lib": p})
                continue
            s = dict(s, lib_path=p)
        out[name] = s
    return out, missing
