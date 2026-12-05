#!/usr/bin/env python3
"""Generate the CUTLASS GEMM unit-test wrappers of the v2 batch B4 (gate G1 of the r04 pairing; written 2026-11-30): one .cu file
per workload family, one namespace per corpus unit. Each unit's kernel type is the unit test's own definition, copied verbatim
from its TEST block in the pinned CUTLASS tree (the block is found by the unit's test name from batches_v2.json; the corpus'
line numbers are not used, they do not point at the TEST blocks); the expert's sources are only read, never changed. The
wrapper adds a C entry point that builds the arguments as the unit's testbed does (test/unit/gemm/device/testbed.h,
gemm_testbed_3x.hpp, testbed_grouped.h, testbed_gemm_with_broadcast.h: packed layouts, alpha 1, beta 0, split-K 1) and runs
the device operator on the default stream.

    python3 -I inputs/expert_wrappers/v2/gen_gemm_wrappers.py <cutlass tree> <out dir>

Entries (d = the workload shape's ints, tools/harness/workloads_v2.py):
  plain GEMM families  int v2gemm_<unit>(int const* d, void const* a, void const* b, void* c)      d = M, N, K, ta, tb, tc (, s)
  bias + GELU          int v2gelu_<unit>(int const* d, void const* a, void const* b, void const* bias, void* z, void* t)
  grouped families     int v2grp_<unit>_setup(int const* d, void const* a, void const* b, void* c)  d = G, Mmax, N, K, ta, tb, tc
                       int v2grp_<unit>_run(void)
    (setup builds the problem-size, pointer and leading-dimension arrays on the device once, untimed, as a grouped GEMM's
    caller holds them; run launches the kernel)
The layout flags of the shape must be the kernel's own layouts (RowMajor = 1, ColumnMajor = 0; the affine rank-2 layouts as
their dense equivalents; interleaved layouts are reordered by the harness before the call, so their flags are not checked).
The requantizing family v2e_gemm_s8 passes alpha = 2^-s. Return 0 on success, 1 when the kernel refuses the problem (flags,
can_implement, no resident threadblocks), 2..4 on workspace, initialize or run errors, 5 when run is called before setup.
"""
import json
import os
import re
import subprocess
import sys

BATCHES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "expert_corpus_a100", "top250", "batches_v2.json")

# unit -> (family, kind); kind: g2x (device::Gemm), g2x_il (interleaved layouts), g3x (3.x GemmUniversalAdapter, with the
# layout flags its Config names), grouped (GemmGrouped), bcast (GemmUniversalAdapter over DefaultGemmWithBroadcast)
UNITS = {
    "K0113": ("v2e_gemm_f16", "g2x"), "K0125": ("v2e_gemm_f16", "g2x"), "K0133": ("v2e_gemm_f16", "g2x"),
    "K0138": ("v2e_gemm_f16", "g2x"), "K0116": ("v2e_gemm_f16", "g2x"), "K0119": ("v2e_gemm_f16", "g2x"),
    "K0129": ("v2e_gemm_f16", "g2x"), "K0132": ("v2e_gemm_f16", "g2x"), "K0139": ("v2e_gemm_f16", "g2x"),
    "K0111": ("v2e_gemm_f16f32", "g2x"), "K0114": ("v2e_gemm_f16f32", ("g3x", 1, 0, 1)), "K0118": ("v2e_gemm_f16f32", "g2x"),
    "K0124": ("v2e_gemm_f16f32", "g2x"), "K0128": ("v2e_gemm_f16f32", "g2x"),
    "K0130": ("v2e_gemm_bf16", "g2x"), "K0135": ("v2e_gemm_bf16", "g2x"), "K0120": ("v2e_gemm_bf16f32", "g2x"),
    "K0436": ("v2e_gemm_f32", "g2x"), "K0440": ("v2e_gemm_f32", "g2x"), "K0447": ("v2e_gemm_f32", ("g3x", 0, 0, 0)),
    "K0449": ("v2e_gemm_f32", "g2x"), "K0451": ("v2e_gemm_f32", "g2x"), "K0536": ("v2e_gemm_f32", "g2x"),
    "K0541": ("v2e_gemm_f32", ("g3x", 1, 0, 1)), "K0542": ("v2e_gemm_f32", "g2x"), "K0544": ("v2e_gemm_f32", "g2x"),
    "K0779": ("v2e_gemm_f64", "g2x"),
    "K0828": ("v2e_gemm_s8s32", "g2x"), "K0468": ("v2e_gemm_s8f16", "g2x"),
    "K0812": ("v2e_gemm_s8", "g2x"), "K0816": ("v2e_gemm_s8", "g2x"), "K0837": ("v2e_gemm_s8", "g2x_il"),
    "K0115": ("v2e_grouped_f16", "grouped"), "K0442": ("v2e_grouped_f32", "grouped"), "K0448": ("v2e_grouped_f32", "grouped"),
    "K0773": ("v2e_grouped_f64", "grouped"),
    "K0112": ("v2e_gemm_bias_gelu_f16", "bcast"),
}

PRE = r'''#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <vector>
#include "cutlass/cutlass.h"
#include "cutlass/layout/matrix.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/gemm/gemm_enumerated_types.h"
#include "cutlass/kernel_hardware_info.h"
#include "cutlass/util/packed_stride.hpp"

static void* g_ws = nullptr;
static size_t g_ws_bytes = 0;

static int v2_ws(size_t n) {
  if (n > g_ws_bytes) {
    if (g_ws) cudaFree(g_ws);
    if (cudaMalloc(&g_ws, n) != cudaSuccess) { g_ws = nullptr; g_ws_bytes = 0; return 2; }
    g_ws_bytes = n;
  }
  return 0;
}

// 1: the layout stores a matrix row by row (the contract's flag 1); 0: column by column; 2: interleaved (reordered by the harness)
template <typename L> struct v2_rowish { static constexpr int value = -1; };
template <> struct v2_rowish<cutlass::layout::RowMajor> { static constexpr int value = 1; };
template <> struct v2_rowish<cutlass::layout::ColumnMajor> { static constexpr int value = 0; };
template <> struct v2_rowish<cutlass::layout::AffineRank2RowMajor> { static constexpr int value = 1; };
template <> struct v2_rowish<cutlass::layout::AffineRank2ColumnMajor> { static constexpr int value = 0; };
template <> struct v2_rowish<cutlass::layout::AffineRankN<2>> { static constexpr int value = 1; };   // packed(): row-major
template <int I> struct v2_rowish<cutlass::layout::RowMajorInterleaved<I>> { static constexpr int value = 2; };
template <int I> struct v2_rowish<cutlass::layout::ColumnMajorInterleaved<I>> { static constexpr int value = 2; };

template <typename L> static bool v2_flag_ok(int flag) { return v2_rowish<L>::value == 2 || v2_rowish<L>::value == flag; }

template <typename Op>
static int v2_run_op(typename Op::Arguments const& args) {
  Op op;
  if (op.can_implement(args) != cutlass::Status::kSuccess) return 1;
  if (v2_ws(op.get_workspace_size(args))) return 2;
  if (op.initialize(args, g_ws) != cutlass::Status::kSuccess) return 3;
  return op() == cutlass::Status::kSuccess ? 0 : 4;
}

// device::Gemm (testbed.h): problem {M, N, K}, the packed layouts of the contract's storage, alpha 1 (2^-s when kShift), beta 0,
// split-K 1; C is D (not read: beta 0)
template <typename G, bool kShift>
static int v2gemm_2x(int const* d, void const* a, void const* b, void* c) {
  int M = d[0], N = d[1], K = d[2];
  using LA = typename G::LayoutA; using LB = typename G::LayoutB; using LC = typename G::LayoutC;
  if (!v2_flag_ok<LA>(d[3]) || !v2_flag_ok<LB>(d[4]) || !v2_flag_ok<LC>(d[5])) return 1;
  using EA = typename G::ElementA; using EB = typename G::ElementB; using EC = typename G::ElementC;
  using ECompute = typename G::EpilogueOutputOp::ElementCompute;
  ECompute alpha = kShift ? ECompute(std::ldexp(1.0, -d[6])) : ECompute(1);
  typename G::Arguments args{{M, N, K},
      {static_cast<EA*>(const_cast<void*>(a)), LA::packed(cutlass::MatrixCoord(M, K))},
      {static_cast<EB*>(const_cast<void*>(b)), LB::packed(cutlass::MatrixCoord(K, N))},
      {static_cast<EC*>(c), LC::packed(cutlass::MatrixCoord(M, N))}, {static_cast<EC*>(c), LC::packed(cutlass::MatrixCoord(M, N))},
      {alpha, ECompute(0)}, 1};
  return v2_run_op<G>(args);
}

// 3.x GemmUniversalAdapter over an Sm80 collective (gemm_testbed_3x.hpp): problem (M, N, K, 1), packed cute strides of the
// stride types the kernel declares; TA, TB, TC: the layouts of the TEST's Config
template <typename G, int TA, int TB, int TC>
static int v2gemm_3x(int const* d, void const* a, void const* b, void* c) {
  if (d[3] != TA || d[4] != TB || d[5] != TC) return 1;
  int M = d[0], N = d[1], K = d[2];
  using GK = typename G::GemmKernel;
  typename G::Arguments args{};
  args.mode = cutlass::gemm::GemmUniversalMode::kGemm;
  args.problem_shape = {M, N, K, 1};
  args.mainloop.ptr_A = static_cast<typename GK::ElementA const*>(a);
  args.mainloop.dA = cutlass::make_cute_packed_stride(typename GK::StrideA{}, cute::make_shape(M, K, 1));
  args.mainloop.ptr_B = static_cast<typename GK::ElementB const*>(b);
  args.mainloop.dB = cutlass::make_cute_packed_stride(typename GK::StrideB{}, cute::make_shape(N, K, 1));
  args.epilogue.thread.alpha = 1;
  args.epilogue.thread.beta = 0;
  args.epilogue.ptr_C = static_cast<typename GK::ElementC const*>(c);
  args.epilogue.dC = cutlass::make_cute_packed_stride(typename GK::StrideC{}, cute::make_shape(M, N, 1));
  args.epilogue.ptr_D = static_cast<typename GK::ElementD*>(c);
  args.epilogue.dD = cutlass::make_cute_packed_stride(typename GK::StrideD{}, cute::make_shape(M, N, 1));
  args.hw_info.device_id = 0;
  args.hw_info.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(0);
  return v2_run_op<G>(args);
}

// GemmGrouped (testbed_grouped.h): m_i = 8 * ceil(Mmax (i + 1) / (8 G)); A_i rows (ta 1) or columns (ta 0) off_i .. off_i + m_i of
// the packed a, B_i = b[i], D_i the matching rows or columns of d; threadblock count from Gemm::sufficient
template <typename G>
struct v2grp_state {
  typename G::Arguments args;
  G op;
  std::vector<cutlass::gemm::GemmCoord> sizes;
  void* dev = nullptr;
  bool ready = false;
};

template <typename G>
static int v2grp_setup(v2grp_state<G>& st, int const* d, void const* a, void const* b, void* c) {
  st.ready = false;
  int n = d[0], Mmax = d[1], N = d[2], K = d[3], ta = d[4], tb = d[5], tc = d[6];
  using LA = typename G::LayoutA; using LB = typename G::LayoutB; using LC = typename G::LayoutC;
  if (!v2_flag_ok<LA>(ta) || !v2_flag_ok<LB>(tb) || !v2_flag_ok<LC>(tc)) return 1;
  using EA = typename G::ElementA; using EB = typename G::ElementB; using EC = typename G::ElementC;
  std::vector<int> ms(n);
  int Mt = 0;
  for (int i = 0; i < n; ++i) { ms[i] = 8 * ((Mmax * (i + 1) + 8 * n - 1) / (8 * n)); Mt += ms[i]; }
  std::vector<EA*> pa(n); std::vector<EB*> pb(n); std::vector<EC*> pc(n);
  std::vector<int64_t> la(n), lb(n), lc(n);
  st.sizes.assign(n, cutlass::gemm::GemmCoord());
  EA* A = static_cast<EA*>(const_cast<void*>(a)); EB* B = static_cast<EB*>(const_cast<void*>(b)); EC* C = static_cast<EC*>(c);
  int64_t off = 0;
  for (int i = 0; i < n; ++i) {
    pa[i] = A + (ta ? off * K : off);                 la[i] = ta ? K : Mt;
    pb[i] = B + int64_t(i) * K * N;                   lb[i] = tb ? N : K;
    pc[i] = C + (tc ? off * N : off);                 lc[i] = tc ? N : Mt;
    st.sizes[i] = cutlass::gemm::GemmCoord(ms[i], N, K);
    off += ms[i];
  }
  size_t bs = n * sizeof(cutlass::gemm::GemmCoord), bp = n * sizeof(void*), bl = n * sizeof(int64_t);
  // every array starts on a 256-byte boundary: the kernel reads the pointer and leading-dimension arrays with 8-byte loads,
  // and n 12-byte GemmCoords put them on a 4-byte boundary when n is odd (2026-11-30: K0465's 15 groups, a CUDA error)
  auto up = [](size_t x) { return (x + 255) & ~size_t(255); };
  if (st.dev) cudaFree(st.dev);
  if (cudaMalloc(&st.dev, up(bs) + 3 * up(bp) + 3 * up(bl)) != cudaSuccess) { st.dev = nullptr; return 2; }
  char* p = static_cast<char*>(st.dev);
  auto* d_sizes = reinterpret_cast<cutlass::gemm::GemmCoord*>(p); p += up(bs);
  auto* d_pa = reinterpret_cast<EA**>(p); p += up(bp);
  auto* d_pb = reinterpret_cast<EB**>(p); p += up(bp);
  auto* d_pc = reinterpret_cast<EC**>(p); p += up(bp);
  auto* d_la = reinterpret_cast<int64_t*>(p); p += up(bl);
  auto* d_lb = reinterpret_cast<int64_t*>(p); p += up(bl);
  auto* d_lc = reinterpret_cast<int64_t*>(p);
  cudaMemcpy(d_sizes, st.sizes.data(), bs, cudaMemcpyHostToDevice);
  cudaMemcpy(d_pa, pa.data(), bp, cudaMemcpyHostToDevice);
  cudaMemcpy(d_pb, pb.data(), bp, cudaMemcpyHostToDevice);
  cudaMemcpy(d_pc, pc.data(), bp, cudaMemcpyHostToDevice);
  cudaMemcpy(d_la, la.data(), bl, cudaMemcpyHostToDevice);
  cudaMemcpy(d_lb, lb.data(), bl, cudaMemcpyHostToDevice);
  if (cudaMemcpy(d_lc, lc.data(), bl, cudaMemcpyHostToDevice) != cudaSuccess) return 2;
  int tbc = G::sufficient(st.sizes.data(), n);
  if (!tbc) return 1;
  using ECompute = typename G::EpilogueOutputOp::ElementCompute;
  typename G::EpilogueOutputOp::Params epi(ECompute(1), ECompute(0));
  st.args = typename G::Arguments(d_sizes, n, tbc, epi, d_pa, d_pb, d_pc, d_pc, d_la, d_lb, d_lc, d_lc, st.sizes.data());
  if (st.op.can_implement(st.args) != cutlass::Status::kSuccess) return 1;
  if (v2_ws(st.op.get_workspace_size(st.args))) return 2;
  if (st.op.initialize(st.args, g_ws) != cutlass::Status::kSuccess) return 3;
  st.ready = true;
  return 0;
}

template <typename G>
static int v2grp_run(v2grp_state<G>& st) {
  if (!st.ready) return 5;
  return st.op.run() == cutlass::Status::kSuccess ? 0 : 4;
}

// GemmUniversalAdapter over DefaultGemmWithBroadcast (testbed_gemm_with_broadcast.h): Z = GELU(AB + bias), T = AB + bias;
// batch count 1, the vector's stride 0 ("must be zero" in the testbed). The adapter exposes a kernel instantiated row-major (the
// TEST's "transposed" operands) as a column-major problem with the bias per row, as its testbed's reference reads it
// (Broadcast.at({m, 0})); the contract's row-major D = A B with the bias per column is that problem's transpose,
// D^T = B^T A^T: m = N, n = M, A_dev = b (B^T column-major [N, K]), B_dev = a (A^T column-major [K, M]), C_dev = d
template <typename G>
static int v2gelu_run(int const* d, void const* a, void const* b, void const* bias, void* z, void* t) {
  int M = d[0], N = d[1], K = d[2];
  using LA = typename G::LayoutA; using LB = typename G::LayoutB; using LC = typename G::LayoutC;
  constexpr bool kT = v2_rowish<LA>::value == 0 && v2_rowish<LB>::value == 0 && v2_rowish<LC>::value == 0;
  constexpr bool kD = v2_rowish<LA>::value == 1 && v2_rowish<LB>::value == 1 && v2_rowish<LC>::value == 1;
  if (d[3] != 1 || d[4] != 1 || d[5] != 1 || !(kT || kD)) return 1;
  int m = kT ? N : M, n = kT ? M : N;
  void const* pa = kT ? b : a;
  void const* pb = kT ? a : b;
  using ECompute = typename G::EpilogueOutputOp::ElementCompute;
  typename G::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm, {m, n, K}, 1, {ECompute(1), ECompute(0)},
      pa, pb, z, z, const_cast<void*>(bias), t,
      int64_t(m) * K, int64_t(n) * K, int64_t(m) * n, int64_t(m) * n, int64_t(m), int64_t(m) * n,
      LA::packed(cutlass::MatrixCoord(m, K)).stride(0), LB::packed(cutlass::MatrixCoord(K, n)).stride(0),
      LC::packed(cutlass::MatrixCoord(m, n)).stride(0), LC::packed(cutlass::MatrixCoord(m, n)).stride(0),
      0, LC::packed(cutlass::MatrixCoord(m, n)).stride(0)};
  return v2_run_op<G>(args);
}
'''

INCLUDE_RE = re.compile(r'^\s*#include\s+"((?:cutlass|cute)/[^"]+|default_gemm_configuration\.hpp)"', re.M)


def block(text, name, variant):
    m = re.search(r"TEST\(\s*" + re.escape(name) + r"\s*,\s*" + re.escape(variant) + r"\s*\)\s*\{", text)
    if not m:
        raise SystemExit(f"no TEST({name}, {variant})")
    i, depth = m.end(), 1
    while depth:
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        i += 1
    body = text[m.end():i - 1]
    line0 = text[:m.end()].count("\n") + 1
    d = re.search(r"using\s+Gemm\s*=\s*[^;]*;", body)     # the device operator alias ends the type definitions
    if not d:
        raise SystemExit(f"{name}.{variant}: no 'using Gemm = ...;' alias")
    defs = body[:d.end()]
    return defs, line0, line0 + defs.count("\n")


def entry(uid, fam, kind):
    g = f"u_{uid}::Gemm"
    if kind in ("g2x", "g2x_il"):
        shift = "true" if fam == "v2e_gemm_s8" else "false"
        return (f'extern "C" int v2gemm_{uid}(int const* d, void const* a, void const* b, void* c) {{\n'
                f"  return v2gemm_2x<{g}, {shift}>(d, a, b, c);\n}}\n")
    if isinstance(kind, tuple):
        _, ta, tb, tc = kind
        return (f'extern "C" int v2gemm_{uid}(int const* d, void const* a, void const* b, void* c) {{\n'
                f"  return v2gemm_3x<{g}, {ta}, {tb}, {tc}>(d, a, b, c);\n}}\n")
    if kind == "grouped":
        return (f"static v2grp_state<{g}> st_{uid};\n"
                f'extern "C" int v2grp_{uid}_setup(int const* d, void const* a, void const* b, void* c) {{\n'
                f"  return v2grp_setup(st_{uid}, d, a, b, c);\n}}\n"
                f'extern "C" int v2grp_{uid}_run() {{ return v2grp_run(st_{uid}); }}\n')
    if kind == "bcast":
        return (f'extern "C" int v2gelu_{uid}(int const* d, void const* a, void const* b, void const* bias, void* z, void* t) {{\n'
                f"  return v2gelu_run<{g}>(d, a, b, bias, z, t);\n}}\n")
    raise SystemExit(f"{uid}: unknown kind {kind}")


def main(cu_tree, out_dir):
    commit = subprocess.run(["git", "-C", cu_tree, "log", "-1", "--format=%h"], capture_output=True, text=True).stdout.strip() or "?"
    names = {u["id"]: (u["file"], u["name"]) for b in json.load(open(BATCHES))["batches"] if b["batch"] == "B4" for u in b["units"]}
    fams, index = {}, {}
    for uid, (fam, kind) in UNITS.items():
        fams.setdefault(fam, []).append((uid, kind))
    for fam, units in sorted(fams.items()):
        incs, parts = [], []
        for uid, kind in units:
            f, full = names[uid]
            name, variant = full.split(".", 1)
            text = open(os.path.join(cu_tree, f)).read()
            for h in INCLUDE_RE.findall(text):
                if h not in incs:
                    incs.append(h)
            defs, l0, l1 = block(text, name, variant)
            parts.append(f"\n// {uid}: {f}:{l0}-{l1}, TEST({name}, {variant})\nnamespace u_{uid} {{\nusing namespace cute;\n{defs}\n"
                         f"}}  // namespace u_{uid}\n" + entry(uid, fam, kind))
            k = kind if isinstance(kind, str) else "g3x"
            index[uid] = {"family": fam, "kind": k, "source": f"{f}:{l0}-{l1}", "test": full,
                          "entry": {"g2x": "v2gemm_", "g2x_il": "v2gemm_", "g3x": "v2gemm_", "grouped": "v2grp_", "bcast": "v2gelu_"}[k] + uid,
                          "lib": f"cutlass_v2/libcutlass_gemm_{fam}.so"}
            if isinstance(kind, tuple):
                index[uid]["layout_flags"] = list(kind[1:])
        head = (f"// GENERATED by inputs/expert_wrappers/v2/gen_gemm_wrappers.py from CUTLASS {commit} unit tests: do not edit.\n"
                f"// Family {fam}. Each namespace holds one corpus unit's kernel type, copied verbatim from its TEST block (file:lines\n"
                f"// below); the includes are those of the units' test files.\n")
        src = head + "".join(f'#include "{h}"\n' for h in incs) + PRE + "".join(parts)
        with open(os.path.join(out_dir, f"cutlass_gemm_{fam}.cu"), "w") as fh:
            fh.write(src)
    with open(os.path.join(out_dir, "cutlass_gemm_units.json"), "w") as fh:
        json.dump({"written_by": "inputs/expert_wrappers/v2/gen_gemm_wrappers.py", "cutlass_commit": commit, "units": index}, fh, indent=1)
        fh.write("\n")
    print(json.dumps({u: (v["family"], v["kind"], v["source"]) for u, v in index.items()}, indent=0))


if __name__ == "__main__":
    main(*sys.argv[1:3])
