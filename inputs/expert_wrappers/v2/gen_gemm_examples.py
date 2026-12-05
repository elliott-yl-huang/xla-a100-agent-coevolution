#!/usr/bin/env python3
"""Generate the wrappers of the batch-B4 CUTLASS example programs (gate G1 of the r04 pairing; written 2026-11-30).

    python3 -I inputs/expert_wrappers/v2/gen_gemm_examples.py <cutlass tree> <out dir>

Each example's own code is copied verbatim from the example (the line ranges below; the script stops if a range no longer
starts and ends where it should): its type definitions inside a namespace of their own, or, where the example defines
kernels and namespaces at file scope (examples 19 and cute/tutorial/sgemm_sm80), at file scope, one example per file. The
includes are the example's own cutlass/cute includes. The C entry under them builds the problem and the arguments as the
example's own main() does (file:lines in each entry's comment) and runs the device operator or launches the example's kernel.
The expert's sources are only read. A wrapper never changes the example's kernel: where the example takes options, its
defaults are used, except alpha 1 and beta 0 (the contract has no C operand).
Entries (tools/harness/references_v2.py _B4_EXAMPLES): int <prefix>_run(M, N, K, ta, tb, tc, pointers...); example 24 (grouped):
int v2ex24_setup(int const* d, a, b, c) and int v2ex24_run(void), as the generated unit-test grouped entries. 0 on success, 1
when the kernel or the example's constraints refuse the problem (layout flags other than the example's, alignment, the fixed
size of example 19, the tutorial's tile multiples), 2..4 on workspace, initialize or run errors.
"""
import importlib.util
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("gen_gemm_wrappers", os.path.join(HERE, "gen_gemm_wrappers.py"))
GGW = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(GGW)   # PRE: workspace, run, grouped and layout-flag helpers shared with the unit-test wrappers

E14 = "examples/14_ampere_tf32_tensorop_gemm/ampere_tf32_tensorop_gemm.cu"
E18 = "examples/18_ampere_fp64_tensorop_affine2_gemm/ampere_fp64_tensorop_affine2_gemm.cu"
E19 = "examples/19_tensorop_canonical/tensorop_canonical.cu"
E23 = "examples/23_ampere_gemm_operand_reduction_fusion/ampere_gemm_operand_reduction_fusion.cu"
E24 = "examples/24_gemm_grouped/gemm_grouped.cu"
E27 = "examples/27_ampere_3xtf32_fast_accurate_tensorop_gemm/27_ampere_3xtf32_fast_accurate_tensorop_gemm.cu"
E47 = "examples/47_ampere_gemm_universal_streamk/ampere_gemm_universal_streamk.cu"
E47B = "examples/47_ampere_gemm_universal_streamk/ampere_gemm_universal_streamk_broadcast.cu"
ECUTE = "examples/cute/tutorial/sgemm_sm80.cu"

SIG = "int M, int N, int K, int ta, int tb, int tc"

# name -> units, [(namespace or None, file, first line, last line, first-line start, last-line start)], entry
WRAPPERS = {
    "cutlass14_tf32": dict(units="K0535", blocks=[("ex14", E14, 170, 226, "using ElementAccumulator", "NumStages>;")], entry=f'''
// {E14}:270-300 (run): Arguments{{problem_size, A, B, C, D, {{alpha, beta}}, split_k_slices 1}}; the example's layouts: RowMajor A,
// ColumnMajor B, RowMajor C
extern "C" int v2ex14_run({SIG}, void* a, void* b, void* d) {{
  using G = ex14::Gemm;
  if (ta != 1 || tb != 0 || tc != 1) return 1;
  typename G::Arguments args{{{{M, N, K}}, {{static_cast<float*>(a), G::LayoutA::packed(cutlass::MatrixCoord(M, K))}},
      {{static_cast<float*>(b), G::LayoutB::packed(cutlass::MatrixCoord(K, N))}}, {{static_cast<float*>(d), G::LayoutC::packed(cutlass::MatrixCoord(M, N))}},
      {{static_cast<float*>(d), G::LayoutC::packed(cutlass::MatrixCoord(M, N))}}, {{1.f, 0.f}}, 1}};
  return v2_run_op<G>(args);
}}
'''),
    "cutlass27_3xtf32": dict(units="K0810", blocks=[("ex27", E27, 242, 302, "using LayoutInputA", "cutlass::arch::OpMultiplyAddFastF32>;")],
                             entry=f'''
// {E27}:430-460 (run): the 3xTF32 GEMM (Gemm_3xTF32, OpMultiplyAddFastF32); the example's alignment check (m, n, k multiples
// of 4, lines 166-170) and layouts (RowMajor A, ColumnMajor B, RowMajor C)
extern "C" int v2ex27_run({SIG}, void* a, void* b, void* d) {{
  using G = ex27::Gemm_3xTF32;
  if (ta != 1 || tb != 0 || tc != 1 || M % 4 || N % 4 || K % 4) return 1;
  typename G::Arguments args{{{{M, N, K}}, {{static_cast<float*>(a), G::LayoutA::packed(cutlass::MatrixCoord(M, K))}},
      {{static_cast<float*>(b), G::LayoutB::packed(cutlass::MatrixCoord(K, N))}}, {{static_cast<float*>(d), G::LayoutC::packed(cutlass::MatrixCoord(M, N))}},
      {{static_cast<float*>(d), G::LayoutC::packed(cutlass::MatrixCoord(M, N))}}, {{1.f, 0.f}}, 1}};
  return v2_run_op<G>(args);
}}
'''),
    "cutlass18_affine2": dict(units="K0809", blocks=[("ex18", E18, 73, 138, "using ElementAccumulator", ">;")], entry=f'''
// {E18}:217-244: GemmUniversal arguments (mode kGemm, batch 1, capacities and the affine layouts' strides); the layouts are
// the affine rank-2 ones of the example, here packed (the example scales the strides by factors 3..8 to show it can)
extern "C" int v2ex18_run({SIG}, void* a, void* b, void* d) {{
  using G = ex18::Gemm;
  if (ta != 0 || tb != 1 || tc != 1) return 1;
  auto la = ex18::LayoutInputA::packed(cutlass::MatrixCoord(M, K));
  auto lb = ex18::LayoutInputB::packed(cutlass::MatrixCoord(K, N));
  auto lc = ex18::LayoutOutput::packed(cutlass::MatrixCoord(M, N));
  typename G::Arguments args{{cutlass::gemm::GemmUniversalMode::kGemm, {{M, N, K}}, 1, {{1.0, 0.0}}, a, b, d, d,
      la.capacity(cutlass::MatrixCoord(M, K)), lb.capacity(cutlass::MatrixCoord(K, N)), lc.capacity(cutlass::MatrixCoord(M, N)),
      lc.capacity(cutlass::MatrixCoord(M, N)), la.stride(), lb.stride(), lc.stride(), lc.stride()}};
  return v2_run_op<G>(args);
}}
'''),
    "cutlass19_canonical": dict(units="K0768", blocks=[(None, E19, 59, 305, "int const kM = 27;", "}")], entry=f'''
// {E19}:375-390 (main): the warp-level canonical GEMM kernel of the example, one warp (grid 1, block 32), for its fixed
// problem kM x kN x kK = 27 x 31 x 17 (A [M, K], B stored [N, K], D [M, N] row-major, lines 241-260); the kernel reads C
// (beta * C), so C is a zeroed buffer of the wrapper's own (alpha 1, beta 0)
static double* g_c19 = nullptr;
extern "C" int v2ex19_run({SIG}, void* a, void* b, void* d) {{
  if (M != kM || N != kN || K != kK || ta != 1 || tb != 0 || tc != 1) return 1;
  if (!g_c19) {{
    if (cudaMalloc(&g_c19, sizeof(double) * kM * kN) != cudaSuccess) {{ g_c19 = nullptr; return 2; }}
    cudaMemset(g_c19, 0, sizeof(double) * kM * kN);
  }}
  kernel<<<dim3(1, 1), dim3(32, 1, 1)>>>(static_cast<double*>(d), 1.0, static_cast<double const*>(a),
                                         static_cast<double const*>(b), 0.0, g_c19);
  return cudaPeekAtLastError() == cudaSuccess ? 0 : 4;
}}
'''),
    "cutlass23_kreduce": dict(units="K0173", blocks=[("ex23", E23, 68, 138, "using ElementAccumulator", ">;")], entry=f'''
// {E23}:371, 416-448 (run): GemmWithKReduction arguments, mode kGemm (no parallel split-K: the example's default), batch 1,
// the reduction of A over K (ReduceKForA) into r [M]; the example's alignment check (m, n, k multiples of 8, lines 215-219) and
// layouts (ColumnMajor A, RowMajor B, ColumnMajor C/D)
extern "C" int v2ex23_run({SIG}, void* a, void* b, void* d, void* r) {{
  using G = ex23::Gemm;
  if (ta != 0 || tb != 1 || tc != 0 || M % 8 || N % 8 || K % 8) return 1;
  typename G::Arguments args(cutlass::gemm::GemmUniversalMode::kGemm, {{M, N, K}}, 1, {{1.f, 0.f}}, a, b, d, d, r,
      int64_t(M) * K, int64_t(N) * K, int64_t(M) * N, int64_t(M) * N, M,
      ex23::LayoutInputA::packed(cutlass::MatrixCoord(M, K)).stride(0), ex23::LayoutInputB::packed(cutlass::MatrixCoord(K, N)).stride(0),
      ex23::LayoutOutput::packed(cutlass::MatrixCoord(M, N)).stride(0), ex23::LayoutOutput::packed(cutlass::MatrixCoord(M, N)).stride(0), M);
  return v2_run_op<G>(args);
}}
'''),
    "cutlass24_grouped": dict(units="K0465", blocks=[("ex24", E24, 1479, 1537, "using ElementA", "using GemmGrouped =")], entry=f'''
// {E24}:1479-1537: the example's grouped GEMM type (GemmGrouped over DefaultGemmGrouped, kDeviceOnly scheduling, its default);
// the problem-size, pointer and leading-dimension arrays as its TestbedGrouped builds them, here for the contract's groups
static v2grp_state<ex24::GemmGrouped> st_ex24;
extern "C" int v2ex24_setup(int const* d, void const* a, void const* b, void* c) {{ return v2grp_setup(st_ex24, d, a, b, c); }}
extern "C" int v2ex24_run() {{ return v2grp_run(st_ex24); }}
'''),
    "cutlass47_streamk": dict(units="K0466", blocks=[("ex47", E47, 116, 189, "using", "AlignmentB>;")], entry=f'''
// {E47}:339-368 (args_from_options): DeviceGemmStreamK arguments, split 1, avail_sms -1 (the example's default: all SMs);
// the example's layouts (RowMajor A, B and C) and its fp16 accumulator
extern "C" int v2ex47sk_run({SIG}, void* a, void* b, void* d) {{
  using G = ex47::DeviceGemmStreamK;
  if (ta != 1 || tb != 1 || tc != 1) return 1;
  typename G::Arguments args(cutlass::gemm::GemmUniversalMode::kGemm, {{M, N, K}}, 1,
      {{ex47::ElementAccumulator(1), ex47::ElementAccumulator(0)}}, a, b, d, d,
      int64_t(M) * K, int64_t(N) * K, int64_t(M) * N, int64_t(M) * N, K, N, N, N, -1);
  return v2_run_op<G>(args);
}}
'''),
    "cutlass47_res2": dict(units="K0467", blocks=[("ex47b", E47B, 99, 260, "using", "using DeviceGemmStreamK =")], entry=f'''
// {E47B}:427-474 (args_from_options): the epilogue-visitor tree's arguments (bias row broadcast, c1 and c2 auxiliary loads,
// d store) and DeviceGemmStreamK arguments, split 1, avail_sms -1; the example's layouts (RowMajor A, B, C1, C2, D)
extern "C" int v2ex47res2_run({SIG}, void* a, void* b, void* bias, void* c1, void* c2, void* d) {{
  using G = ex47b::DeviceGemmStreamK;
  using EC = ex47b::ElementC;
  if (ta != 1 || tb != 1 || tc != 1) return 1;
  int64_t mn = int64_t(M) * N;
  typename ex47b::EVTD::Arguments callback_args{{
    {{
      {{
        {{
          {{}},
          {{static_cast<EC*>(bias), EC(0), {{cute::_0{{}}, cute::_1{{}}, int32_t(N)}}}},
          {{}}
        }},
        {{static_cast<EC*>(c1), EC(0), {{int64_t(N), cute::_1{{}}, mn}}}},
        {{}}
      }},
      {{static_cast<EC*>(c2), EC(0), {{int64_t(N), cute::_1{{}}, mn}}}},
      {{}}
    }},
    {{static_cast<EC*>(d), {{int64_t(N), cute::_1{{}}, mn}}}}
  }};
  typename G::Arguments args(cutlass::gemm::GemmUniversalMode::kGemm, {{M, N, K}}, 1, callback_args, a, b, nullptr, nullptr,
      int64_t(M) * K, int64_t(N) * K, 0, 0, K, N, 0, 0, -1);
  return v2_run_op<G>(args);
}}
'''),
    "cute_sgemm_sm80": dict(units="K0108", blocks=[(None, ECUTE, 44, 430, "template <class ElementA,", "}")], entry=f'''
// {ECUTE}:326-430 (gemm_tn for cute::half_t, the tutorial's tensor-core path; its gemm_nt for half_t asserts "Not implemented"):
// A [M, K] (ldA = K), B stored [N, K] (ldB = K), C column-major (ldC = M); the tutorial's kernel has no residue handling, so the
// problem must be a multiple of its 128 x 128 x 64 tile
extern "C" int v2cute80_run({SIG}, void* a, void* b, void* d) {{
  if (ta != 1 || tb != 0 || tc != 0 || M % 128 || N % 128 || K % 64) return 1;
  gemm_tn(M, N, K, cute::half_t(1.0f), static_cast<cute::half_t const*>(a), K, static_cast<cute::half_t const*>(b), K,
          cute::half_t(0.0f), static_cast<cute::half_t*>(d), M);
  return cudaPeekAtLastError() == cudaSuccess ? 0 : 4;
}}
'''),
}

INC_RE = re.compile(r'^\s*#include\s+[<"]((?:cutlass|cute)/[^>"]+)[>"]', re.M)


def main(cu_tree, out_dir):
    commit = subprocess.run(["git", "-C", cu_tree, "log", "-1", "--format=%h"], capture_output=True, text=True).stdout.strip() or "?"
    index = {}
    for name, w in WRAPPERS.items():
        incs, body = [], []
        for ns, f, a, b, first, last in w["blocks"]:
            text = open(os.path.join(cu_tree, f)).read()
            for h in INC_RE.findall(text):
                if h not in incs:
                    incs.append(h)
            lines = text.split("\n")
            block = lines[a - 1:b]
            if not (block[0].strip().startswith(first) and block[-1].strip().startswith(last)):
                raise SystemExit(f"{f}:{a}-{b} does not run from '{first}' to '{last}' (the example changed?)")
            code = "\n".join(block)
            body.append(f"\n// {f}:{a}-{b}, verbatim\n" + (f"namespace {ns} {{\n{code}\n}}  // namespace {ns}\n" if ns else code + "\n"))
        head = (f"// GENERATED by inputs/expert_wrappers/v2/gen_gemm_examples.py from CUTLASS {commit}: do not edit.\n"
                f"// Corpus unit {w['units']}: the example's own code, verbatim (file:lines below), and an entry that builds the\n"
                f"// problem as the example's main() does.\n")
        src = head + "#include <cassert>\n" + "".join(f'#include "{h}"\n' for h in incs) + GGW.PRE + "".join(body) + w["entry"]
        with open(os.path.join(out_dir, name + ".cu"), "w") as fh:
            fh.write(src)
        index[name] = {"units": w["units"], "blocks": [f"{f}:{a}-{b}" for ns, f, a, b, first, last in w["blocks"]]}
    print(index)


if __name__ == "__main__":
    main(*sys.argv[1:3])
