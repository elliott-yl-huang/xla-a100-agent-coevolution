#!/usr/bin/env python3
"""Generate the CUTLASS unit-test wrappers of the v2 batch B5 (gate G1 of the r05 pairing; written 2026-12-01): one .cu file per
workload family, one namespace per corpus unit. Each unit's kernel type is the unit test's own definition, copied verbatim from
its TEST block in the pinned CUTLASS tree (found by the unit's test name from batches_v2.json; the planar complex unit's kernel,
defined at file level, by its name); the expert's sources are only read, never changed. The wrapper adds a C entry point that
builds the arguments as the unit's testbed does (test/unit/gemm/device/testbed_universal.h, testbed_complex.h,
testbed_sparse.h, testbed_planar_complex.h, testbed_rank_k_universal.h, testbed_symm_universal.h, testbed_trmm_universal.h:
packed layouts, batch count 1, alpha 1, beta 0 unless the family adds C) and runs the device operator on the default stream.

    python3 -I inputs/expert_wrappers/v2/gen_b5_wrappers.py <cutlass tree> <out dir>

Entries (d = the workload shape's ints, tools/harness/workloads_v2.py):
  mixed input, complex   int v2gemm_<unit>(int const* d, void const* a, void const* b, void* d_out)
  planar complex         int v2planar_<unit>(int const* d, void const* ar, void const* ai, void const* br, void const* bi,
                                             void* dr, void* di)
  SYRK                   int v2syrk_<unit>(int const* d, void const* a, void* d_out)        (writes the fill triangle only)
  SYMM, TRMM             int v2symm_<unit>(int const* d, void const* a, void const* b, void* d_out), v2trmm_<unit>(...)
  2:4 sparse             int v2sp_<unit>_setup(int const* d, void const* a, void const* b, void const* c, void* d_out)
                         int v2sp_<unit>_run(void)
    (setup, untimed: copies the dense A to the host, compresses it into the kernel's values and metadata (the inverse of
    cutlass::uncompress, checked by running uncompress on the result), reorders the metadata with cutlass::reorder_meta as the
    testbed does, and uploads both, as a pruned weight is compressed once; c is the s32 C of v2f_sparse_s8s32 (beta 1) or null)
The flags of the shape (layouts, integer side and signedness, conjugations, side, fill mode, unit diagonal) must be the kernel's
own; the entry refuses others. Return 0 on success, 1 when the kernel refuses the problem, 2..4 on workspace, initialize or run
errors, 5 when run is called before setup, 6 when the dense A does not have the sparse pattern.
"""
import json
import os
import re
import subprocess
import sys

BATCHES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "expert_corpus_a100", "top250", "batches_v2.json")

# unit -> (family, kind, expected flags). Kinds: guni (device::GemmUniversal), g2x (device::GemmComplex, device::Gemm-like
# arguments), sparse (device::GemmSparseUniversal), planar (GemmUniversalAdapter over a planar complex kernel), rankk, symm, trmm
_M = ("v2f_mixed_bf16", "guni")
UNITS = {
    **{u: _M for u in ("K0048", "K0049", "K0052", "K0058", "K0060", "K0062", "K0063", "K0066", "K0067", "K0068", "K0070",
                       "K0071", "K0075")},
    "K0061": ("v2f_mixed_bf16f32", "guni"), "K0078": ("v2f_mixed_bf16f32", "guni"),
    "K0053": ("v2f_mixed_f16", "guni"), "K0055": ("v2f_mixed_f16", "guni"), "K0076": ("v2f_mixed_f16", "guni"),
    "K0079": ("v2f_mixed_f16", "guni"),
    "K0410": ("v2f_sparse_f16", "sparse"), "K0406": ("v2f_sparse_f16f32", "sparse"), "K0429": ("v2f_sparse_f16f32", "sparse"),
    "K0928": ("v2f_sparse_f32", "sparse"), "K0340": ("v2f_sparse_s8s32", "sparse"),
    "K0519": ("v2f_cgemm_c64", "g2x"), "K0516": ("v2f_cgemm_c128", "guni"), "K0505": ("v2f_cgemm_planar_f16", "planar"),
    "K0182": ("v2f_syrk_f32", "rankk"), "K0686": ("v2f_syrk_f32", "rankk"),
    "K0082": ("v2f_symm_f32", "symm"), "K0960": ("v2f_trmm_f32", "trmm"), "K0367": ("v2f_trmm_f32", "trmm"),
}
# the complex units' conjugations (the shape's ca, cb), as their kernels' ComplexTransform parameters say
CONJ = {"K0519": (0, 0), "K0516": (1, 0), "K0505": (1, 1)}

PRE = r'''#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>
#include "cutlass/cutlass.h"
#include "cutlass/blas3.h"
#include "cutlass/complex.h"
#include "cutlass/layout/matrix.h"
#include "cutlass/gemm/gemm.h"
#include "cutlass/util/host_reorder.h"
#include "cutlass/util/host_uncompress.h"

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

// 1: the layout stores a matrix row by row (the contract's flag 1); 0: column by column
template <typename L> struct v2_rowish { static constexpr int value = -1; };
template <> struct v2_rowish<cutlass::layout::RowMajor> { static constexpr int value = 1; };
template <> struct v2_rowish<cutlass::layout::ColumnMajor> { static constexpr int value = 0; };

template <typename Op>
static int v2_run_op(typename Op::Arguments const& args) {
  Op op;
  if (op.can_implement(args) != cutlass::Status::kSuccess) return 1;
  if (v2_ws(op.get_workspace_size(args))) return 2;
  if (op.initialize(args, g_ws) != cutlass::Status::kSuccess) return 3;
  return op() == cutlass::Status::kSuccess ? 0 : 4;
}

template <typename T> struct v2_is_int { static constexpr bool value = std::numeric_limits<T>::is_integer; };
template <typename T> struct v2_is_signed { static constexpr bool value = std::numeric_limits<T>::is_signed; };

// device::GemmUniversal (testbed_universal.h): kGemm, batch count 1, alpha 1, beta 0 (C = D, not read), batch strides as the
// testbed's, ld = the packed layouts' strides. Mixed-input units: d[6] (qa) and d[7] (qs) must name the kernel's integer
// operand and its signedness. Complex units: d[6], d[7] are the conjugations CA, CB.
template <typename G, int CA, int CB, bool kMixed>
static int v2gemm_uni(int const* d, void const* a, void const* b, void* out) {
  int M = d[0], N = d[1], K = d[2];
  using LA = typename G::LayoutA; using LB = typename G::LayoutB; using LC = typename G::LayoutC;
  using EA = typename G::ElementA; using EB = typename G::ElementB; using EC = typename G::ElementC;
  if (v2_rowish<LA>::value != d[3] || v2_rowish<LB>::value != d[4] || v2_rowish<LC>::value != d[5]) return 1;
  if (kMixed) {
    constexpr int qa = v2_is_int<EA>::value ? 1 : 0;
    using EI = typename std::conditional<v2_is_int<EA>::value, EA, EB>::type;
    if (d[6] != qa || d[7] != (v2_is_signed<EI>::value ? 1 : 0)) return 1;
  } else if (d[6] != CA || d[7] != CB) {
    return 1;
  }
  using ECompute = typename G::EpilogueOutputOp::ElementCompute;
  typename G::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm, {M, N, K}, 1, {ECompute(1), ECompute(0)},
      a, b, out, out, int64_t(M) * K, int64_t(N) * K, int64_t(M) * N, int64_t(M) * N,
      LA::packed(cutlass::MatrixCoord(M, K)).stride(0), LB::packed(cutlass::MatrixCoord(K, N)).stride(0),
      LC::packed(cutlass::MatrixCoord(M, N)).stride(0), LC::packed(cutlass::MatrixCoord(M, N)).stride(0)};
  return v2_run_op<G>(args);
}

// device::GemmComplex (testbed_complex.h): problem {M, N, K}, TensorRefs of the packed layouts, alpha 1, beta 0, split-K 1
template <typename G, int CA, int CB>
static int v2gemm_cx(int const* d, void const* a, void const* b, void* out) {
  int M = d[0], N = d[1], K = d[2];
  using LA = typename G::LayoutA; using LB = typename G::LayoutB; using LC = typename G::LayoutC;
  using EA = typename G::ElementA; using EB = typename G::ElementB; using EC = typename G::ElementC;
  if (v2_rowish<LA>::value != d[3] || v2_rowish<LB>::value != d[4] || v2_rowish<LC>::value != d[5]) return 1;
  if (d[6] != CA || d[7] != CB) return 1;
  using ECompute = typename G::EpilogueOutputOp::ElementCompute;
  typename G::Arguments args{{M, N, K},
      {static_cast<EA*>(const_cast<void*>(a)), LA::packed(cutlass::MatrixCoord(M, K))},
      {static_cast<EB*>(const_cast<void*>(b)), LB::packed(cutlass::MatrixCoord(K, N))},
      {static_cast<EC*>(out), LC::packed(cutlass::MatrixCoord(M, N))}, {static_cast<EC*>(out), LC::packed(cutlass::MatrixCoord(M, N))},
      {ECompute(1), ECompute(0)}, 1};
  return v2_run_op<G>(args);
}

// GemmUniversalAdapter over a planar complex kernel (testbed_planar_complex.h): kGemm, batch 1, alpha 1, beta 0; the real and
// imaginary planes as separate pointers with the packed layouts' leading dimensions. The adapter presents a kernel instantiated
// with a row-major C as the transposed problem (its LayoutC column-major, the operands swapped: kInternalTranspose, as for r04's
// GemmWithBroadcast unit); the contract's D = op(A) op(B), stored row-major, is then run as D^T = op(B)^T op(A)^T: m = N, n = M,
// the adapter's A = B's planes, its B = A's planes (each conjugation stays with its operand)
template <typename G, int CA, int CB>
static int v2planar(int const* d, void const* ar, void const* ai, void const* br, void const* bi, void* dr, void* di) {
  int M = d[0], N = d[1], K = d[2], ta = d[3], tb = d[4], tc = d[5];
  using LA = typename G::LayoutA; using LB = typename G::LayoutB; using LC = typename G::LayoutC;
  if (d[6] != CA || d[7] != CB) return 1;
  bool T = v2_rowish<LC>::value != tc;
  if (T ? (v2_rowish<LA>::value != 1 - tb || v2_rowish<LB>::value != 1 - ta || v2_rowish<LC>::value != 1 - tc)
        : (v2_rowish<LA>::value != ta || v2_rowish<LB>::value != tb)) return 1;
  int m = T ? N : M, n = T ? M : N;
  void const* a_r = T ? br : ar; void const* a_i = T ? bi : ai;
  void const* b_r = T ? ar : br; void const* b_i = T ? ai : bi;
  using ECompute = typename G::EpilogueOutputOp::ElementCompute;
  int64_t lda = LA::packed(cutlass::MatrixCoord(m, K)).stride(0), ldb = LB::packed(cutlass::MatrixCoord(K, n)).stride(0),
          ldc = LC::packed(cutlass::MatrixCoord(m, n)).stride(0);
  typename G::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm, {m, n, K}, 1,
      {cutlass::complex<ECompute>(1, 0), cutlass::complex<ECompute>(0, 0)},
      a_r, a_i, b_r, b_i, dr, di, dr, di, lda, lda, ldb, ldb, ldc, ldc, ldc, ldc};
  return v2_run_op<G>(args);
}

// device::RankK (testbed_rank_k_universal.h): problem {N, N, K}; d = N, K, ta, tc, lower
template <typename G>
static int v2syrk(int const* d, void const* a, void* out) {
  int N = d[0], K = d[1];
  using LA = typename G::LayoutA; using LC = typename G::LayoutC;
  if (v2_rowish<LA>::value != d[2] || v2_rowish<LC>::value != d[3]) return 1;
  if ((G::kFillModeC == cutlass::FillMode::kLower ? 1 : 0) != d[4]) return 1;
  using ECompute = typename G::EpilogueOutputOp::ElementCompute;
  typename G::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm, {N, N, K}, 1, {ECompute(1), ECompute(0)},
      a, out, out, int64_t(N) * K, int64_t(N) * N, int64_t(N) * N,
      LA::packed(cutlass::MatrixCoord(N, K)).stride(0), LC::packed(cutlass::MatrixCoord(N, N)).stride(0),
      LC::packed(cutlass::MatrixCoord(N, N)).stride(0)};
  return v2_run_op<G>(args);
}

// device::Symm (testbed_symm_universal.h): problem {M, N, S}, S = M (left) or N (right); d = M, N, left, lower, ta, tb, tc
template <typename G>
static int v2symm(int const* d, void const* a, void const* b, void* out) {
  int M = d[0], N = d[1];
  int left = G::kSideModeA == cutlass::SideMode::kLeft ? 1 : 0, S = left ? M : N;
  using LA = typename G::LayoutA; using LB = typename G::LayoutB; using LC = typename G::LayoutC;
  if (d[2] != left || d[3] != (G::kFillModeA == cutlass::FillMode::kLower ? 1 : 0)) return 1;
  if (v2_rowish<LA>::value != d[4] || v2_rowish<LB>::value != d[5] || v2_rowish<LC>::value != d[6]) return 1;
  using ECompute = typename G::EpilogueOutputOp::ElementCompute;
  typename G::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm, {M, N, S}, 1, {ECompute(1), ECompute(0)},
      a, b, out, out, int64_t(S) * S, int64_t(M) * N, int64_t(M) * N, int64_t(M) * N,
      LA::packed(cutlass::MatrixCoord(S, S)).stride(0), LB::packed(cutlass::MatrixCoord(M, N)).stride(0),
      LC::packed(cutlass::MatrixCoord(M, N)).stride(0), LC::packed(cutlass::MatrixCoord(M, N)).stride(0)};
  return v2_run_op<G>(args);
}

// device::Trmm (testbed_trmm_universal.h): problem {M, N, S}; alpha 1; d = M, N, left, lower, unit, ta, tb, tc
template <typename G>
static int v2trmm(int const* d, void const* a, void const* b, void* out) {
  int M = d[0], N = d[1];
  int left = G::kSideMode == cutlass::SideMode::kLeft ? 1 : 0, S = left ? M : N;
  using LA = typename G::LayoutA; using LB = typename G::LayoutB; using LC = typename G::LayoutC;
  if (d[2] != left || d[3] != (G::kFillMode == cutlass::FillMode::kLower ? 1 : 0) ||
      d[4] != (G::kDiagType == cutlass::DiagType::kUnit ? 1 : 0)) return 1;
  if (v2_rowish<LA>::value != d[5] || v2_rowish<LB>::value != d[6] || v2_rowish<LC>::value != d[7]) return 1;
  using ECompute = typename G::EpilogueOutputOp::ElementCompute;
  typename G::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm, {M, N, S}, 1, {ECompute(1)},
      a, b, out, int64_t(S) * S, int64_t(M) * N, int64_t(M) * N,
      LA::packed(cutlass::MatrixCoord(S, S)).stride(0), LB::packed(cutlass::MatrixCoord(M, N)).stride(0),
      LC::packed(cutlass::MatrixCoord(M, N)).stride(0)};
  return v2_run_op<G>(args);
}

// 2:4 (1:2 for 32-bit types) compression of a dense A [M, K] in layout LA into the kernel's values [M, K/2] (LA) and metadata
// [M, K/2/kElementsPerElementE] (RowMajor, before reorder_meta): the inverse of cutlass::uncompress (host_uncompress.h), whose
// encoding it follows: a 4-bit code per group (2:4: idx0 | idx1 << 2 with idx0 < idx1; 1:2: 0x4 keeps position 0, 0xE position 1,
// the codes TensorFillRandomSparseMeta draws), codes packed from the low bits, 256 / bits(A) dense elements per ElementE.
// Returns 6 if a group has more nonzeros than the pattern allows.
template <typename EA, typename LA, typename EE>
static int v2_compress(std::vector<EA> const& dense, int M, int K, std::vector<EA>& comp, std::vector<EE>& meta) {
  constexpr int bits = cutlass::sizeof_bits<EA>::value;
  static_assert(bits == 8 || bits == 16 || bits == 32, "4-bit types are not handled");
  const int dpe = 256 / bits, step = bits == 32 ? 2 : 4, keep = step / 2, ecols = K / dpe;
  LA ld = LA::packed(cutlass::MatrixCoord(M, K)), lc = LA::packed(cutlass::MatrixCoord(M, K / 2));
  comp.assign(size_t(M) * (K / 2), EA(0));
  meta.assign(size_t(M) * ecols, EE(0));
  for (int r = 0; r < M; ++r) {
    for (int k0 = 0; k0 < K; k0 += step) {
      int idx[2] = {-1, -1}, n = 0;
      for (int i = 0; i < step; ++i) {
        if (!(dense[ld(cutlass::MatrixCoord(r, k0 + i))] == EA(0))) {
          if (n == keep) return 6;
          idx[n++] = i;
        }
      }
      for (int i = 0; n < keep && i < step; ++i)
        if (idx[0] != i) idx[n++] = i;
      if (keep == 2 && idx[0] > idx[1]) std::swap(idx[0], idx[1]);
      int code = keep == 2 ? (idx[0] | (idx[1] << 2)) : (idx[0] == 0 ? 0x4 : 0xE);
      int c = k0 / dpe, nib = (k0 % dpe) / step;
      meta[size_t(r) * ecols + c] = EE(meta[size_t(r) * ecols + c] | (EE(code) << (nib * 4)));
      int cc = (k0 / step) * keep;
      comp[lc(cutlass::MatrixCoord(r, cc))] = dense[ld(cutlass::MatrixCoord(r, k0 + idx[0]))];
      if (keep == 2) comp[lc(cutlass::MatrixCoord(r, cc + 1))] = dense[ld(cutlass::MatrixCoord(r, k0 + idx[1]))];
    }
  }
  std::vector<EA> back(size_t(M) * K, EA(0));     // the check: uncompress gives the dense A back
  cutlass::uncompress(cutlass::TensorRef<EA, LA>(back.data(), ld), cutlass::TensorRef<EA, LA>(comp.data(), lc),
                      cutlass::TensorRef<EE, cutlass::layout::RowMajor>(meta.data(), cutlass::layout::RowMajor(ecols)), M, K);
  for (size_t i = 0; i < back.size(); ++i)
    if (!(back[i] == dense[i])) return 6;
  return 0;
}

// device::GemmSparseUniversal (testbed_sparse.h): kGemm, split-K 1, alpha 1, beta 0 (1 with the s32 C of v2f_sparse_s8s32), the
// compressed A and reordered metadata built in setup, untimed
template <typename G>
struct v2sp_state {
  typename G::Arguments args;
  void* dev_a = nullptr;
  void* dev_e = nullptr;
  bool ready = false;
};

template <typename G>
static int v2sp_setup(v2sp_state<G>& st, int const* d, void const* a, void const* b, void const* c, void* out) {
  int M = d[0], N = d[1], K = d[2];
  using LA = typename G::LayoutA; using LB = typename G::LayoutB; using LC = typename G::LayoutC;
  using EA = typename G::ElementA; using EC = typename G::ElementC;
  using EE = typename G::GemmKernel::ElementE; using LE = typename G::GemmKernel::LayoutE;
  constexpr int kSparse = G::GemmKernel::kSparse, kEPE = G::GemmKernel::kElementsPerElementE;
  st.ready = false;
  if (v2_rowish<LA>::value != d[3] || v2_rowish<LB>::value != d[4] || v2_rowish<LC>::value != d[5]) return 1;
  if (K % (kSparse * kEPE * 4) || M % 32) return 1;
  std::vector<EA> dense(size_t(M) * K);
  if (cudaMemcpy(dense.data(), a, dense.size() * sizeof(EA), cudaMemcpyDeviceToHost) != cudaSuccess) return 4;
  std::vector<EA> comp;
  std::vector<EE> meta;
  int rc = v2_compress<EA, LA, EE>(dense, M, K, comp, meta);
  if (rc) return rc;
  int ecols = K / kSparse / kEPE;
  LE le = LE::packed(cutlass::MatrixCoord(M, ecols));
  std::vector<EE> meta_r(le.capacity(cutlass::MatrixCoord(M, ecols)), EE(0));
  cutlass::reorder_meta(cutlass::TensorRef<EE, LE>(meta_r.data(), le),
                        cutlass::TensorRef<EE, cutlass::layout::RowMajor>(meta.data(), cutlass::layout::RowMajor(ecols)),
                        {M, N, ecols});
  if (st.dev_a) { cudaFree(st.dev_a); st.dev_a = nullptr; }
  if (st.dev_e) { cudaFree(st.dev_e); st.dev_e = nullptr; }
  if (cudaMalloc(&st.dev_a, comp.size() * sizeof(EA)) != cudaSuccess) return 2;
  if (cudaMalloc(&st.dev_e, meta_r.size() * sizeof(EE)) != cudaSuccess) return 2;
  if (cudaMemcpy(st.dev_a, comp.data(), comp.size() * sizeof(EA), cudaMemcpyHostToDevice) != cudaSuccess) return 4;
  if (cudaMemcpy(st.dev_e, meta_r.data(), meta_r.size() * sizeof(EE), cudaMemcpyHostToDevice) != cudaSuccess) return 4;
  using ECompute = typename G::EpilogueOutputOp::ElementCompute;
  st.args = typename G::Arguments{cutlass::gemm::GemmUniversalMode::kGemm, {M, N, K}, 1,
      {ECompute(1), ECompute(c ? 1 : 0)}, st.dev_a, b, c ? c : out, out, st.dev_e,
      int64_t(), int64_t(), int64_t(), int64_t(), int64_t(),
      LA::packed(cutlass::MatrixCoord(M, K / kSparse)).stride(0), LB::packed(cutlass::MatrixCoord(K, N)).stride(0),
      LC::packed(cutlass::MatrixCoord(M, N)).stride(0), LC::packed(cutlass::MatrixCoord(M, N)).stride(0), le.stride(0)};
  G op;
  if (op.can_implement(st.args) != cutlass::Status::kSuccess) return 1;
  if (v2_ws(op.get_workspace_size(st.args))) return 2;
  st.ready = true;
  return 0;
}

template <typename G>
static int v2sp_run(v2sp_state<G>& st) {
  if (!st.ready) return 5;
  return v2_run_op<G>(st.args);
}
'''

INCLUDE_RE = re.compile(r'^\s*#include\s+"((?:cutlass|cute)/[^"]+)"', re.M)
ALIAS_RE = re.compile(r"using\s+(Gemm|RankK|Symm|Trmm)\s*=\s*[^;]*;")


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
    d = ALIAS_RE.search(body)     # the device operator alias ends the type definitions
    if not d:
        raise SystemExit(f"{name}.{variant}: no 'using Gemm/RankK/Symm/Trmm = ...;' alias")
    defs = body[:d.end()]
    return defs, d.group(1), line0, line0 + defs.count("\n")


def file_level(text, name):
    """A kernel type defined at file level (the planar complex unit): 'using <name>_base = ...;' through 'struct <name> ... };'."""
    m = re.search(r"using\s+" + re.escape(name) + r"_base\s*=", text)
    e = re.search(r"struct\s+" + re.escape(name) + r"\s*:[^{]*\{[^}]*\};", text[m.start():])
    if not m or not e:
        raise SystemExit(f"no file-level definition of {name}")
    seg = text[m.start():m.start() + e.end()]
    return seg, text[:m.start()].count("\n") + 1, text[:m.start()].count("\n") + 1 + seg.count("\n")


def entry(uid, fam, kind, alias):
    g = f"u_{uid}::{alias}"
    ca, cb = CONJ.get(uid, (0, 0))
    if kind == "guni":
        mixed = "true" if fam.startswith("v2f_mixed") else "false"
        return (f'extern "C" int v2gemm_{uid}(int const* d, void const* a, void const* b, void* out) {{\n'
                f"  return v2gemm_uni<{g}, {ca}, {cb}, {mixed}>(d, a, b, out);\n}}\n")
    if kind == "g2x":
        return (f'extern "C" int v2gemm_{uid}(int const* d, void const* a, void const* b, void* out) {{\n'
                f"  return v2gemm_cx<{g}, {ca}, {cb}>(d, a, b, out);\n}}\n")
    if kind == "planar":
        return (f'extern "C" int v2planar_{uid}(int const* d, void const* ar, void const* ai, void const* br, void const* bi, '
                f"void* dr, void* di) {{\n  return v2planar<{g}, {ca}, {cb}>(d, ar, ai, br, bi, dr, di);\n}}\n")
    if kind == "rankk":
        return f'extern "C" int v2syrk_{uid}(int const* d, void const* a, void* out) {{ return v2syrk<{g}>(d, a, out); }}\n'
    if kind in ("symm", "trmm"):
        return (f'extern "C" int v2{kind}_{uid}(int const* d, void const* a, void const* b, void* out) {{\n'
                f"  return v2{kind}<{g}>(d, a, b, out);\n}}\n")
    if kind == "sparse":
        return (f"static v2sp_state<{g}> st_{uid};\n"
                f'extern "C" int v2sp_{uid}_setup(int const* d, void const* a, void const* b, void const* c, void* out) {{\n'
                f"  return v2sp_setup(st_{uid}, d, a, b, c, out);\n}}\n"
                f'extern "C" int v2sp_{uid}_run() {{ return v2sp_run(st_{uid}); }}\n')
    raise SystemExit(f"{uid}: unknown kind {kind}")


PREFIX = {"guni": "v2gemm_", "g2x": "v2gemm_", "planar": "v2planar_", "rankk": "v2syrk_", "symm": "v2symm_", "trmm": "v2trmm_",
          "sparse": "v2sp_"}


def main(cu_tree, out_dir):
    commit = subprocess.run(["git", "-C", cu_tree, "log", "-1", "--format=%h"], capture_output=True, text=True).stdout.strip() or "?"
    names = {u["id"]: (u["file"], u["name"]) for b in json.load(open(BATCHES))["batches"] if b["batch"] == "B5" for u in b["units"]}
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
            defs, alias, l0, l1 = block(text, name, variant)
            src = f"{f}:{l0}-{l1}"
            pre = ""
            if kind == "planar":
                kname = re.search(r"GemmUniversalAdapter<\s*(\w+)\s*>", defs).group(1)
                seg, k0, k1 = file_level(text, kname)
                pre, src = seg + "\n", f"{f}:{k0}-{k1} and {l0}-{l1}"
            parts.append(f"\n// {uid}: {src}, TEST({name}, {variant})\nnamespace u_{uid} {{\n{pre}{defs}\n"
                         f"}}  // namespace u_{uid}\n" + entry(uid, fam, kind, alias))
            index[uid] = {"family": fam, "kind": kind, "source": src, "test": full, "entry": PREFIX[kind] + uid,
                          "lib": f"cutlass_v2/libcutlass_b5_{fam}.so"}
            if uid in CONJ:
                index[uid]["conj_flags"] = list(CONJ[uid])
        head = (f"// GENERATED by inputs/expert_wrappers/v2/gen_b5_wrappers.py from CUTLASS {commit} unit tests: do not edit.\n"
                f"// Family {fam}. Each namespace holds one corpus unit's kernel type, copied verbatim from its TEST block (file:lines\n"
                f"// below); the includes are those of the units' test files.\n")
        src = head + "".join(f'#include "{h}"\n' for h in incs) + PRE + "".join(parts)
        with open(os.path.join(out_dir, f"cutlass_b5_{fam}.cu"), "w") as fh:
            fh.write(src)
    with open(os.path.join(out_dir, "cutlass_b5_units.json"), "w") as fh:
        json.dump({"written_by": "inputs/expert_wrappers/v2/gen_b5_wrappers.py", "cutlass_commit": commit, "units": index}, fh, indent=1)
        fh.write("\n")
    print(json.dumps({u: (v["family"], v["kind"], v["source"]) for u, v in index.items()}, indent=0))


if __name__ == "__main__":
    main(*sys.argv[1:3])
