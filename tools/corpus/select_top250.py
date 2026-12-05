#!/usr/bin/env python3
"""Select 250 of the 1,000 A100 corpus units: the ones most likely to show XLA a gap it can close.

  python3 -I tools/corpus/select_top250.py [REPO_ROOT]

Input:  inputs/expert_corpus_a100/corpus.json (the 1,000 sm80-native units of build_corpus.py) and
        each unit's own source text under third_party/kernel_refs. Sources are read as text only:
        nothing in them is imported, built or run.
Output: inputs/expert_corpus_a100/top250/
          selection.json     the 250 units: corpus record + mechanisms + value + why kept
          not_selected.json  the other 750: value + why not kept
          summary.json       counts by family, category, source and mechanism; input hashes
          README.md          the rule, the quotas with their reasons, the mechanism table, the list
          kernels/           each selected unit's own source: the TEST block (with its file's licence
                             header and includes), the FlashAttention instantiation file, or the
                             example program's main file

The rule (README.md has it in full):
  1. Exclude units no XLA program can reach: 1-bit GEMMs, the quaternion convolution, complex
     SIMT kernels inside real-valued families, a layout-printing utility, and grouped-GEMM
     scheduler tests that do no arithmetic.
  2. Tag every unit with the A100 mechanisms its own source uses: tensor-core instruction and data
     type, cp.async pipeline depth, tile shape, split-K / sliced-K / stream-K, epilogue and mainloop
     fusions, convolution iterators, attention variants. Each mechanism has a value from 0 to 5:
     how likely XLA v1 (openxla/xla@97b8433b) lacks it on the A100, times how often programs that
     XLA compiles from ML models need it. A unit's value adds its family's workload relevance,
     its mechanisms (largest first, each next one counted less), +2 when a harness contract
     already exists for it, +2 for an example program (runnable on its own).
  3. Each family has a quota (a judgment, written next to it in QUOTA). Inside a family units are
     taken greedily: a repeated mechanism set counts less each time (x0.6), a tile shape, data type,
     stage count or layout not yet kept earns a small bonus, and a unit with the same kernel
     configuration as a kept one (only fp16/bf16, output type, layout or iterator differ) is taken
     only when nothing else is left. So the kept units cover distinct mechanisms and shapes.
Deterministic: the same inputs give the same output.

Values and quotas are the selecting agent's judgment from A100 hardware facts, XLA v1's code paths
and the round r01 findings; they are not measurements. Which units actually show a gap is still
decided by pairing on the A100 (references/EXPERT_EVIDENCE.md, gate G5).
"""
import collections
import hashlib
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inventory_sm80 import split_tests, strip_comments  # noqa: E402  (this repository's text-scan helpers)

N_SELECT = 250
OUT_REL = os.path.join("inputs", "expert_corpus_a100", "top250")

# ------------------------------------------------------------------------------------------------
# 1. Quotas per corpus family: (units kept, reason). Families not listed keep none.
# ------------------------------------------------------------------------------------------------
_TRI = ("triangular or symmetric structure: one triangle computed, zero tiles skipped. XLA computes "
        "X.X^T (Gram matrices, Shampoo-type optimizers) and tril-masked products (chunked SSM scans, "
        "Mamba2 = KernelBench L3_48/49) in full")
QUOTA = {
    # attention ------------------------------------------------------------------------------
    "A01": (20, "attention backward (contract fam20). The r01 gap: XLA v1 stores the SxS probabilities and "
                "re-reads them; FA recomputes them on chip. One unit per configuration (head dim x causal x "
                "variant, FA2 and FA3's sm80 path); fp16/bf16 twins dropped, fp16 kept"),
    "A02": (24, "attention forward, prefill (contract fam11): FA2 and FA3's sm80 path with paged-KV, split, "
                "softcap and GQA-packing variants; one unit per configuration, fp16 preferred"),
    "A03": (19, "split-KV forward for decode (contract fam09, FlashDecoding): splitting the KV length over "
                "CTAs keeps the 108 SMs busy when a query has few rows; 21 configurations in the corpus"),
    # convolution ------------------------------------------------------------------------------
    "A23": (6, "conv2d data gradient fp16 = transposed conv (contract fam19): all kept (analytic vs optimized "
               "iterator, 2/4/8-element alignment, strided dgrad with CTA swizzle)"),
    "A24": (10, "conv2d data gradient, f32 output: unity-stride and strided dgrad, TF32, SIMT f32, "
                "deconvolution with a fused broadcast epilogue"),
    "A25": (1, "example 34, transposed conv2d (contract fam19)"),
    "A26": (5, "conv2d forward fp16 (contract fam17): all kept; in the test pairing the CUTLASS Ampere kernel "
               "was 1.55-3.01x faster than XLA v1 on all four training shapes"),
    "A27": (13, "conv2d forward, f16 in / f32 out and fp32: every few-channel (C = 1, 2, 4, 8) and fixed-channel "
                "kernel (the CNN stem, where XLA pads channels to 8 for cuDNN), plus TF32, SIMT f32 and "
                "broadcast-epilogue units"),
    "A28": (1, "example 28, conv2d forward with 3xTF32 (fp32 accuracy on TF32 tensor cores); the text scan "
               "labelled it integer"),
    "A29": (1, "example 16, Ampere tensor-op conv2d forward (contract fam17)"),
    "A30": (6, "int8/int4 conv2d forward, NHWC and interleaved NC32HW32/NC64HW64 (quantized CNN inference; "
               "XLA reaches cuDNN's int8 path through its vectorization pass): representative tiles"),
    "A32": (2, "conv2d weight gradient fp16: both kept"),
    "A33": (6, "conv2d weight gradient f32 output: TF32, f16 in, SIMT f32, 1-element alignment"),
    "A34": (1, "example 30, weight gradient with split-K (tiny output, huge reduction)"),
    "A35": (4, "conv3d data gradient (video models): f16, TF32, SIMT, deconv3d with broadcast epilogue"),
    "A36": (4, "conv3d forward"),
    "A37": (3, "conv3d weight gradient"),
    "A38": (1, "example 46, depthwise conv2d (direct, filter in registers): MobileNetV1 (L3_19) and ShuffleNet "
               "(L3_25) are in the model suite"),
    "A39": (8, "grouped conv2d forward, one or several groups per CTA: RegNet (L3_27) and ShuffleNet (L3_25) "
               "are in the model suite"),
    "A40": (1, "example 42, grouped conv2d"),
    # fusion examples: all kept --------------------------------------------------------------------
    "A41": (5, "fusion: back-to-back GEMMs/convs fp16, intermediate in registers or shared memory, grouped"),
    "A42": (4, "fusion: back-to-back GEMMs/convs int8"),
    "A43": (1, "fusion: conv forward + per-channel bias + ReLU"),
    "A44": (1, "fusion: GEMM + reduction of an operand along K"),
    "A45": (2, "fusion: BatchNorm apply (scale, bias, ReLU) in the conv forward mainloop, 2-D and 3-D"),
    "A46": (1, "fusion: BatchNorm apply in the weight-gradient mainloop"),
    "A47": (1, "fusion: GEMM + row softmax (contract fam16)"),
    "A48": (1, "fusion: gather rows of A and scatter rows of D inside the GEMM"),
    "A49": (1, "fusion: GEMM + LayerNorm + GEMM"),
    "A50": (1, "fusion: GEMM with fused permutation of its output"),
    "A51": (1, "fusion: multi-head attention, fixed sequence length"),
    "A52": (2, "fusion: multi-head attention, variable sequence length and backward"),
    "A53": (1, "fusion: dual GEMM sharing A with an elementwise product (SwiGLU/GeGLU)"),
    "A54": (1, "fusion: gather/scatter convolution (sparse conv)"),
    # GEMM -----------------------------------------------------------------------------------------
    "A55": (20, "fp16/bf16 GEMM (contract fam01). XLA v1 was at parity on plain GEMM in r01, so the kept units "
                "carry a mechanism beyond the tile: sliced-K, 6-10 stage pipelines, 16-32-row tiles (XLA's sm_80 "
                "tile list has no 32-row tile, r01), broadcast + GELU epilogue, grouped GEMM, CuTe / 3.x code "
                "paths, bf16, f16 accumulation; layout-only variants dropped"),
    "A56": (7, "f32 GEMM (contract fam04): true-f32 SIMT kernels are the fair comparison for XLA's "
               "HIGHEST-precision path; distinct tile shapes plus grouped and 3.x SIMT"),
    "A57": (5, "TF32 GEMM: relevant where a contract allows TF32; distinct tiles, the 10-stage pipeline, "
               "example 14"),
    "A58": (3, "f64 GEMM on the A100's FP64 tensor cores (DMMA): little ML use, kept as the f64 reference"),
    "A59": (10, "integer GEMM: int8 (m16n8k32) and int4 (m16n8k64) tiles incl. skinny ones; plus examples 27 "
                "(3xTF32 GEMM) and 18 (f64 GEMM on strided 'affine2' operands), which the text scan labelled "
                "integer"),
    "A60": (4, "grouped GEMM (contract fam14), stream-K, stream-K + broadcast epilogue, int8 GEMM with f16 "
               "output: all kept"),
    "A62": (2, "int8 x int4 mixed-input GEMM (W4A8): one per operand order"),
    "A63": (19, "mixed-input GEMM, 16-bit x 8-bit (W8A16 weight-only quantization): every data-type pairing, "
                "and the 16/32-column tiles of LLM decode"),
    "A64": (4, "complex GEMM: 3xTF32 example, planar complex fp16, Gaussian (3-multiply) cf64, TF32 cf32"),
    # structured sparse ---------------------------------------------------------------------------
    "A65": (4, "2:4 sparse fp16 on the A100's sparse tensor cores (mma.sp) and the blocked-ELL example; "
               "usable only with a contract that supplies pruned weights"),
    "A66": (1, "2:4 sparse TF32"),
    "A67": (4, "2:4 sparse examples (incl. epilogue visitor tree) and int8"),
    # BLAS-3: the structure mechanism, one unit each ---------------------------------------------
    "A11": (1, "SYRK with 3xTF32: " + _TRI),
    "A12": (1, "SYRK on TF32: " + _TRI),
    "A13": (1, "SYRK f64 (example 31 preferred): " + _TRI),
    "A16": (1, "SYMM on TF32: " + _TRI),
    "A18": (1, "example 33, SYMM with 3xTF32: " + _TRI),
    "A20": (1, "TRMM with 3xTF32: " + _TRI),
    "A21": (1, "TRMM on TF32: " + _TRI),
    "A22": (1, "TRMM f64 (example 32 preferred): " + _TRI),
}
ZERO_QUOTA_REASON = {
    "A04": "complex rank-2k update: no ML use; the structure mechanism is kept through SYRK/TRMM/SYMM units",
    "A05": "rank-2k update: the structure mechanism is kept through SYRK/TRMM/SYMM units",
    "A06": "rank-2k update: the structure mechanism is kept through SYRK/TRMM/SYMM units",
    "A07": "f64 rank-2k update: no ML use",
    "A08": "grouped rank-2k example: rank-2k updates are rare in ML programs",
    "A09": "rank-2k grouped scheduler tests",
    "A10": "complex rank-k update: no ML use",
    "A14": "complex symmetric matmul: no ML use",
    "A15": "symmetric matmul: one SYMM on TF32 and the 3xTF32 SYMM example are kept",
    "A17": "f64 symmetric matmul: no ML use",
    "A19": "complex triangular matmul: no ML use",
    "A31": "quaternion convolution: no XLA element type maps to it",
    "A61": "grouped-GEMM scheduler tests and a layout-printing utility: none computes a GEMM",
}

# ------------------------------------------------------------------------------------------------
# 2. Workload relevance per family (0-5): how often XLA-compiled ML programs contain the operator.
# ------------------------------------------------------------------------------------------------
REL = {}
for f in ("A01", "A02", "A03"):
    REL[f] = 5.0
for f in ["A%02d" % i for i in range(41, 55)]:
    REL[f] = 5.0
REL.update({"A55": 5.0, "A63": 4.0, "A60": 4.0, "A26": 4.5, "A27": 4.5, "A29": 4.5, "A28": 4.0, "A23": 3.5,
            "A24": 3.5, "A25": 3.5, "A32": 3.5, "A33": 3.5, "A34": 3.5, "A38": 4.0, "A39": 4.0, "A40": 4.0,
            "A35": 2.5, "A36": 2.5, "A37": 2.5, "A30": 2.0, "A56": 3.0, "A57": 3.0, "A59": 2.5, "A62": 2.5,
            "A61": 2.0, "A58": 0.5, "A64": 1.0, "A65": 1.5, "A66": 1.5, "A67": 1.5})
for f in ["A%02d" % i for i in range(4, 23)]:
    REL.setdefault(f, 1.0)

# ------------------------------------------------------------------------------------------------
# 3. Mechanisms: tag -> (value 0-5, what it is, why it can matter for XLA v1 on the A100)
# ------------------------------------------------------------------------------------------------
MECH = {
    # attention
    "fused_attention": (5.0, "Q.K^T, online softmax and P.V in one kernel; the SxS scores stay in registers and "
                             "shared memory", "XLA v1 runs fp16 attention as 7 kernels and moves four SxS tensors "
                                              "through HBM (r01 triage)"),
    "attention_bwd_recompute": (1.5, "backward recomputes P from Q, K and the saved log-sum-exp",
                                "XLA stores the SxS probabilities in the forward pass and re-reads them"),
    "causal_tile_skip": (1.5, "causal mask applied per tile; fully masked KV tiles are never loaded",
                         "XLA computes the full SxS product, then masks it"),
    "split_kv": (3.0, "KV length split over CTAs, partial softmax results combined after (FlashDecoding)",
                 "decode shapes have few query rows; without a KV split most of the 108 SMs idle"),
    "paged_kv": (1.5, "K and V read through a block table (paged KV cache)", "XLA materializes the gather"),
    "softcap": (1.0, "tanh soft-capping of the logits fused (Gemma-2)", "an extra elementwise pass over SxS in XLA"),
    "pack_gqa": (1.0, "query heads sharing one KV head packed into one tile (GQA)",
                 "XLA broadcasts K and V to every query head"),
    # fusion patterns
    "b2b_fusion": (5.0, "two GEMMs or convs back to back in one kernel; the intermediate stays in registers or "
                        "shared memory", "XLA never fuses a dot into a dot or a conv into a conv"),
    "dual_gemm": (5.0, "two GEMMs sharing operand A, elementwise product in the epilogue (SwiGLU / GeGLU)",
                  "XLA: two dots and a separate fusion"),
    "gemm_softmax": (5.0, "row softmax fused into the GEMM epilogue with a partial-reduction pass",
                     "XLA: a dot, then one or two softmax kernels (r01: 25-50% of attention time)"),
    "gemm_layernorm_gemm": (5.0, "LayerNorm statistics in GEMM 1's epilogue, normalization applied in GEMM 2's "
                                 "mainloop", "XLA: three kernels and two HBM round trips"),
    "gemm_permute": (3.0, "output permutation (head split / merge) fused into the GEMM's addressing",
                     "XLA emits a transpose copy unless layout assignment absorbs it"),
    "gather_scatter_fusion": (4.0, "row gather of A and scatter of D inside the GEMM or conv (MoE routing, "
                                   "sparse conv)", "XLA: gather, dot and scatter as separate kernels"),
    "mainloop_fusion": (4.0, "scale + bias + ReLU of the input (BatchNorm apply) done while loading the conv "
                             "operand", "XLA cannot fuse a producer into a cuDNN conv; it writes the normalized "
                                       "tensor to HBM first"),
    "operand_reduction": (4.0, "reduction of an operand along K computed in the GEMM mainloop",
                          "XLA: a separate reduce kernel re-reads the operand"),
    "epilogue_reduction": (3.0, "reduction of the output tile in the epilogue", "XLA: a separate reduce kernel"),
    "epilogue_visitor_tree": (2.5, "composable epilogue visitor tree (arbitrary elementwise/broadcast/reduce graph)",
                              "XLA's GEMM epilogue fusion takes elementwise ops only"),
    "epilogue_broadcast": (2.0, "bias-vector broadcast and activation in the epilogue, optional second output",
                           "partly present in XLA (cuBLASLt / Triton epilogues, cuDNN conv-bias-activation)"),
    "epilogue_residual": (2.0, "residual add fused into the epilogue", "XLA fuses it only into Triton GEMMs"),
    "epilogue_drelu": (1.5, "activation backward (dReLU) fused into the epilogue", "a separate kernel in XLA"),
    "per_channel_bias": (1.5, "per-channel bias + ReLU epilogue on a conv", "cuDNN conv-bias-activation covers part"),
    "epilogue_activation": (1.0, "ReLU / GELU / SiLU in the epilogue", "XLA fuses these into Triton GEMMs"),
    "int_requant_epilogue": (0.5, "int8 output with clamping (requantization)", ""),
    # scheduling and pipelining
    "stream_k": (3.5, "stream-K: the K iterations of all tiles divided evenly over CTAs, partial tiles fixed up",
                 "removes the wave-quantization tail on 108 SMs; XLA v1 has data-parallel tiles and split-K only"),
    "grouped_gemm": (3.5, "many GEMMs of different sizes in one persistent launch (MoE experts)",
                     "XLA pads to a batched dot or emits one dot per group"),
    "wgrad_split_k": (2.0, "split-K for weight gradients (tiny output, long reduction)", ""),
    "sliced_k": (2.5, "warps inside one CTA split K and reduce through shared memory",
                 "Triton, XLA's GEMM emitter, has no intra-CTA K split"),
    "split_k_serial": (1.5, "split-K with an in-kernel serial reduction", "XLA's Triton split-K needs a second kernel"),
    "deep_pipeline": (2.0, "5-10 stage cp.async pipeline (LDGSTS) with a small tile, to hide HBM latency",
                      "XLA's sm_80 Triton configurations use fewer stages"),
    "skinny_tile": (2.0, "tile with 16-32 rows or columns (decode, small batch, narrow N)",
                    "XLA's sm_80 tile list has no 32-row tile (r01, tuning opportunity T3)"),
    "large_tile": (1.0, "128x256 or 256x128 CTA tile, the shape that reaches peak on large problems",
                   "the reference XLA has to match on large shapes (r01: parity on large fp16 GEMMs)"),
    "swizzle_raster": (1.0, "CTA rasterization swizzle for L2 reuse (A100: 40 MB L2 in two partitions)", ""),
    # arithmetic
    "fast_f32_3xtf32": (4.5, "fp32-accurate GEMM/conv from three TF32 tensor-core products (big + small split)",
                        "at HIGHEST precision XLA runs f32 dots on CUDA cores (19.5 TFLOPS) unless an algorithm "
                        "is requested; 3xTF32 runs near a third of the 156 TFLOPS TF32 peak"),
    "fast_f32_bf16x3": (3.0, "fp32-accurate GEMM from bf16 big + small products", "XLA has it only on request"),
    "mixed_input_upcast": (3.5, "narrow operand (s8, u8, s4) loaded as is and converted in registers right before "
                                "mma.sync", "XLA fuses the convert into a Triton dot; conversion cost and operand "
                                            "layout decide the speed"),
    "tensor_core_16bit": (1.5, "fp16/bf16 operands on tensor cores (mma.sync m16n8k16), 312 TFLOPS dense",
                          "the path XLA's fp16/bf16 programs take; preferred over CUDA-core kernels of the same "
                          "operator"),
    "tf32_mma": (1.5, "TF32 tensor cores (mma m16n8k8), 156 TFLOPS", "XLA uses them only below HIGHEST precision"),
    "int8_imma": (1.5, "int8 tensor cores (mma m16n8k32), 624 TOPS", "XLA: cuBLASLt or Triton int8 dots"),
    "int4_imma": (1.0, "int4 tensor cores (mma m16n8k64), 1,248 TOPS", "XLA has little s4 x s4 support"),
    "simt_fp32": (1.0, "true fp32 FMA on CUDA cores", "the arithmetic of XLA's HIGHEST-precision path"),
    "dmma_f64": (0.5, "FP64 tensor cores (DMMA m8n8k4), 19.5 TFLOPS", "XLA: cuBLAS DGEMM, which uses them"),
    "sparse_2_4": (1.5, "2:4 structured-sparse tensor cores (mma.sp), twice the dense math rate",
                   "needs pruned weights: a semantics change, usable only with a sparse contract"),
    "blocked_ell": (1.5, "blocked-ELL block-sparse GEMM", "XLA has no block-sparse dot"),
    "complex_gaussian": (1.0, "complex GEMM with three real products (Gauss)", ""),
    "planar_complex": (1.5, "complex as separate real and imaginary planes on fp16 tensor cores", ""),
    "complex": (0.5, "complex arithmetic", ""),
    "fp16_accumulate": (0.5, "f16 accumulation (half the accumulator registers)", ""),
    "bf16": (0.5, "bf16 operands", ""),
    # convolution
    "few_channels": (3.5, "conv iterator for C = 1, 2, 4 or 8 input channels (CNN stem)",
                     "XLA pads C to a multiple of 8 for cuDNN's tensor-core path: extra pad kernels and up to 8x "
                     "wasted MMA work in the first layer"),
    "fixed_channels": (3.0, "conv iterator specialized to a fixed small channel count", "as for few_channels"),
    "depthwise_direct_conv": (4.0, "direct depthwise conv with filter and output tile in registers",
                              "XLA lowers it to a grouped conv with feature_group_count = C"),
    "grouped_conv_multi": (3.5, "several small groups packed into one CTA",
                           "cuDNN grouped convs with narrow groups run far below peak"),
    "grouped_conv_single": (2.5, "one group per CTA", ""),
    "strided_dgrad": (3.0, "data gradient / transposed conv with stride > 1, no zero insertion",
                      "fam19; UNet decoders (L3_45 is in the model suite)"),
    "unity_stride": (1.5, "data gradient specialized to stride 1", ""),
    "transposed_conv": (0.5, "deconvolution operator (CUTLASS runs the dgrad mainloop as a forward op)",
                        "the same computation as a data gradient"),
    "optimized_iterator": (1.0, "precomputed filter and activation offsets (Optimized iterator)", ""),
    "analytic_iterator": (0.0, "address arithmetic recomputed per access (Analytic iterator: the simple reference "
                               "path, recorded but given no value)", ""),
    "conv3d": (1.5, "3-D implicit-GEMM convolution", ""),
    "interleaved_int_layout": (1.0, "interleaved NC32HW32 / NC64HW64 layouts for int8 / int4 conv",
                               "XLA has a cuDNN vectorization pass for int8"),
    "unaligned_access": (2.5, "2- or 4-element vector access for dimensions not divisible by 8",
                         "XLA pads such operands to multiples of 8 before cuBLAS / cuDNN"),
    # structure, layout, code path
    "triangular_structure": (1.5, "one triangle computed or zero tiles skipped (SYRK, TRMM, SYMM)",
                             "XLA computes X.X^T and tril-masked products in full"),
    "affine_layout": (2.0, "operands with arbitrary strides in both dimensions, read without a copy",
                      "XLA inserts copies to normalize layouts"),
    "cute_sm80": (1.0, "CuTe / CUTLASS 3.x code path on sm_80 (swizzled smem layouts, ldmatrix, cp.async atoms)", ""),
    "batched": (0.5, "batched or array GEMM", ""),
}

# Example programs: path fragment -> tags (their mechanisms live in headers next to the main file).
EXAMPLE_TAGS = [
    ("13_two_tensor_op_fusion", {"b2b_fusion"}),
    ("15_ampere_sparse_tensorop_gemm", {"sparse_2_4", "int4_imma"}),
    ("16_ampere_tensorop_conv2dfprop", {"optimized_iterator"}),
    ("17_fprop_per_channel_bias", {"per_channel_bias"}),
    ("18_ampere_fp64_tensorop_affine2_gemm", {"dmma_f64", "affine_layout"}),
    ("19_tensorop_canonical", {"dmma_f64"}),
    ("23_ampere_gemm_operand_reduction_fusion", {"operand_reduction"}),
    ("24_gemm_grouped", {"grouped_gemm"}),
    ("25_ampere_fprop_mainloop_fusion", {"mainloop_fusion"}),
    ("26_ampere_wgrad_mainloop_fusion", {"mainloop_fusion"}),
    ("27_ampere_3xtf32_fast_accurate_tensorop_gemm", {"fast_f32_3xtf32"}),
    ("28_ampere_3xtf32_fast_accurate_tensorop_fprop", {"fast_f32_3xtf32"}),
    ("29_ampere_3xtf32_fast_accurate_tensorop_complex_gemm", {"fast_f32_3xtf32", "complex"}),
    ("30_wgrad_split_k", {"wgrad_split_k"}),
    ("31_basic_syrk", {"triangular_structure", "dmma_f64"}),
    ("32_basic_trmm", {"triangular_structure", "dmma_f64"}),
    ("33_ampere_3xtf32_tensorop_symm", {"fast_f32_3xtf32", "triangular_structure"}),
    ("34_transposed_conv2d", {"transposed_conv", "strided_dgrad"}),
    ("35_gemm_softmax", {"gemm_softmax"}),
    ("36_gather_scatter_fusion", {"gather_scatter_fusion"}),
    ("37_gemm_layernorm_gemm_fusion", {"gemm_layernorm_gemm"}),
    ("38_syr2k_grouped", {"grouped_gemm", "triangular_structure"}),
    ("39_gemm_permute", {"gemm_permute"}),
    ("41_fused_multi_head_attention", {"fused_attention"}),
    ("42_ampere_tensorop_group_conv", {"grouped_conv_single"}),
    ("43_ell_block_sparse_gemm", {"blocked_ell"}),
    ("45_dual_gemm", {"dual_gemm"}),
    ("46_depthwise_simt_conv2dfprop", {"depthwise_direct_conv"}),
    ("47_ampere_gemm_universal_streamk", {"stream_k"}),
    ("59_ampere_gather_scatter_conv", {"gather_scatter_fusion"}),
    ("cute/tutorial/sgemm_sm80", {"cute_sm80", "deep_pipeline"}),
]

# FlashAttention-2 tiles on the A100 (sm_80: 163 KB shared memory per block; is_sm8x is false),
# read from csrc/flash_attn/src/flash_{fwd,bwd}_launch_template.h at the pinned commit, no dropout.
FA2_FWD = {32: (128, 128, 4), 64: (128, 128, 4), 96: (128, 64, 4), 128: (128, 64, 4), 192: (128, 64, 8),
           256: (128, 64, 8)}
FA2_BWD = {32: (128, 128, 8), 64: (128, 128, 8), 96: (64, 128, 8), 128: (64, 128, 8), 192: (64, 64, 8),
           256: (64, 64, 8)}
HDIM_WEIGHT = {64: 1.0, 128: 1.0, 96: 0.6, 192: 0.6, 256: 0.6, 32: 0.2}


# ------------------------------------------------------------------------------------------------
# Source text of one unit
# ------------------------------------------------------------------------------------------------
def src_path(root, u):
    sub = "cutlass" if u["source"] == "CUTLASS" else "flash-attention"
    return os.path.join(root, "third_party", "kernel_refs", sub, u["file"])


def read(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def licence_header(text):
    m = re.match(r"\s*/\*.*?\*/", text, flags=re.S)
    return m.group(0).strip() + "\n" if m else ""


def unit_source(root, u):
    """(text used for tagging, text stored in kernels/, the unit file's own text, real line number).

    The corpus 'line' of a unit-test config counts lines of the comment-stripped file (inventory_sm80.py
    splits the stripped text), so the TEST is found by its position there and mapped to the real file."""
    path = src_path(root, u)
    text = read(path)
    if u["unit"] == "unit-test config":
        stripped = split_tests(strip_comments(text))
        idx = [i for i, (s_, n_, line, b_) in enumerate(stripped) if line == u["line"]]
        if len(idx) != 1 or "%s.%s" % stripped[idx[0]][:2] != u["name"]:
            raise SystemExit("TEST block not found: %s %s:%d" % (u["id"], u["file"], u["line"]))
        suite, name = stripped[idx[0]][:2]
        k = sum(1 for s_, n_, l_, b_ in stripped[:idx[0]] if (s_, n_) == (suite, name))
        raw = [x for x in split_tests(text) if (x[0], x[1]) == (suite, name)]
        _, _, line, body = raw[k]
        assert strip_comments(body).split() == stripped[idx[0]][3].split(), u["id"]
        lines = text.splitlines(keepends=True)
        start = sum(len(x) for x in lines[:line - 1])
        end = text.find(body, start) + len(body)
        block = text[start:end]
        includes = "".join(x for x in lines if x.startswith("#include"))
        return block, licence_header(text) + "\n" + includes + "\n" + block + "\n", text, line
    if u["source"] == "FlashAttention":
        inc = ""
        for m in re.finditer(r'#include\s+"([^"]+_sm80\.cu)"', text):
            p = os.path.join(os.path.dirname(path), m.group(1))
            if os.path.exists(p):
                inc += "\n// ---- included: %s ----\n%s" % (m.group(1), read(p))
        return text + inc, text, text, 1
    return text, text, text, 1


# ------------------------------------------------------------------------------------------------
# Tagging
# ------------------------------------------------------------------------------------------------
def parse_conv_name(name):
    """CUTLASS conv test names: ..., 128x128_64x3_64x64x64 -> tb (128,128,64), stages 3, warp (64,64,64)."""
    m = re.search(r"(\d+)x(\d+)_(\d+)x(\d+)_(\d+)x(\d+)x(\d+)", name)
    if not m:
        return None
    g = [int(x) for x in m.groups()]
    return {"threadblock_shape": [g[0], g[1], g[2]], "stages": g[3], "warp_shape": [g[4], g[5], g[6]]}


def cfg_of(u):
    cfg = dict(u.get("config") or {})
    if u["category"] == "conv" or "Conv" in u["name"] or "conv" in u["file"]:
        pc = parse_conv_name(u["name"])
        if pc:
            for k, v in pc.items():
                cfg.setdefault(k, v)
            if cfg.get("stages") is None:
                cfg["stages"] = pc["stages"]
    return cfg


def tags_flash(u, text, raw):
    fn = os.path.basename(u["file"])
    t = {"fused_attention"}
    info = {"impl": "FA2" if u["file"].startswith("csrc/") else "FA3 sm80 path",
            "direction": "bwd" if "_bwd_" in fn else "fwd"}
    hd = int(re.search(r"hdim(\d+)", fn).group(1))
    info["head_dim"] = hd
    info["dtype"] = "bf16" if "bf16" in fn else "fp16"
    if info["direction"] == "bwd":
        t.add("attention_bwd_recompute")
    if "causal" in fn:
        t.add("causal_tile_skip")
    if info["impl"] == "FA2":
        if "split" in fn:
            t.add("split_kv")
            bm, bn = 64, (256 if hd <= 64 else 128 if hd <= 128 else 64)
            if "split_align" in fn:
                bn = 128 if hd <= 64 else 64
                info["path"] = "split-KV kernel, num_splits = 1 path (run_mha_fwd_splitkv_align)"
            info["a100_tile"] = {"kBlockM": bm, "kBlockN": bn, "warps": 4}
        elif info["direction"] == "fwd":
            bm, bn, w = FA2_FWD[hd]
            info["a100_tile"] = {"kBlockM": bm, "kBlockN": bn, "warps": w}
        else:
            bm, bn, w = FA2_BWD[hd]
            info["a100_tile"] = {"kBlockM": bm, "kBlockN": bn, "warps": w}
    else:
        own = re.findall(r"run_mha_fwd_<\s*80\s*,\s*([\w:]+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(true|false)\s*,"
                         r"\s*(true|false)\s*,\s*(true|false)\s*,\s*(true|false)\s*>", text)
        for _t, _hd, _hdv, split, paged, softcap, packgqa in own:
            if split == "true":
                t.add("split_kv")
            if paged == "true":
                t.add("paged_kv")
            if softcap == "true":
                t.add("softcap")
            if packgqa == "true":
                t.add("pack_gqa")
        for _hd, _t, softcap in re.findall(r"run_mha_bwd_hdim(\d+)<\s*80\s*,\s*([\w:]+)\s*,\s*(true|false)\s*>", text):
            if softcap == "true":
                t.add("softcap")
        info["template_instantiations_sm80"] = sorted(set(
            re.findall(r"run_mha_(?:fwd_|bwd_hdim\d+)<\s*80\s*,[^>]*>", text)))
        bundled = re.findall(r'#include\s+"([^"]+_sm80\.cu)"', raw)
        if bundled and not re.search(r"run_mha_\w*<\s*80", raw):
            info["bundle_of"] = bundled  # a file that only #includes other instantiation files
    if info["dtype"] == "bf16":
        t.add("bf16")
    return t, info


def operand_types(u):
    """Operand element types in file-name order (A, B, C...), e.g. gemm_f16t_f16n_f32t_... -> [f16, f16, f32].
    For conv files the corpus 'file_elements' holds only the accumulator type, so the file name decides."""
    pat = (r"(?:^|_)(b?f16|tf32|f32|f64|s8|u8|s4|u4|cf32|cf64|b1)"
           r"(?:nhwc|ndhwc|ncxhwx|cxrskx|[tnchaw]{1,2})(?=_)")
    toks = re.findall(pat, os.path.basename(u["file"]).lower())
    if toks:
        return toks
    toks = re.findall(pat, u["name"].split(".")[0].lower() + "_")  # e.g. gemm_grouped_sm80.cu: types in the test name
    if toks:
        return toks
    if u["category"] != "conv":
        return list((u.get("config") or {}).get("file_elements") or [])
    return []


def tags_cutlass(u, text):
    s = strip_comments(text)
    p = u["file"]
    pl = p.lower()
    fname = os.path.basename(pl)
    n = u["name"]
    cfg = cfg_of(u)
    els = [e for e in (cfg.get("file_elements") or [])]
    ops = operand_types(u)
    t = set()
    info = {"operand_types": ops} if ops else {}
    if u["unit"] == "example program":
        for frag, tg in EXAMPLE_TAGS:
            if frag in p:
                t |= tg
        if "broadcast" in pl:
            t.add("epilogue_broadcast")
        if "with_visitor" in pl:
            t.add("epilogue_visitor_tree")
        if "grouped" in pl and "13_two" in p:
            t.add("grouped_gemm")
        # element types named in the example's own text
        ex_els = set(re.findall(r"\bElement\w*\s*=\s*(?:cutlass::)?(int4b_t|uint4b_t|int8_t|uint8_t|half_t|"
                                r"bfloat16_t|tfloat32_t|float|double)\b", s))
        if re.search(r"_s8_", pl) or ex_els & {"int8_t", "uint8_t"}:
            t.add("int8_imma")
        if ex_els & {"int4b_t", "uint4b_t"}:
            t.add("int4_imma")
        if "bfloat16_t" in ex_els:
            t.add("bf16")
        info["example_dir"] = os.path.dirname(p)
        info["element_types"] = sorted(ex_els)
    # arithmetic
    if re.search(r"OpMultiplyAddFastF32|OpMultiplyAddComplexFastF32", s) or "fast_f32" in pl:
        t.add("fast_f32_3xtf32")
    if "OpMultiplyAddFastBF16" in s:
        t.add("fast_f32_bf16x3")
    if "OpMultiplyAddMixedInputUpcast" in s or "mixed_input" in pl:
        t.add("mixed_input_upcast")
    if re.search(r"OpXorPopc|OpAndPopc", s) or "b1" in els:
        t.add("bmma_b1")
    if "OpMultiplyAddGaussianComplex" in s or "gaussian" in pl:
        t.add("complex_gaussian")
    if "PlanarComplex" in s or "planar_complex" in pl:
        t.add("planar_complex")
    if re.search(r"\bc(f32|f64)", fname) or re.search(r"_c(f32|f64)", fname) or "OpMultiplyAddComplex" in s \
            or "complex<" in s:
        t.add("complex")
    simt = "OpClassSimt" in s or "_simt" in pl
    tensor = "OpClassTensorOp" in s or "tensor_op" in pl or "tensorop" in pl
    a_type = ops[0] if ops else None
    if u["unit"] == "example program" and not ops:
        a_type = {"half_t": "f16", "bfloat16_t": "bf16", "tfloat32_t": "tf32", "float": "f32", "double": "f64"}.get(
            next((e for e in ("half_t", "bfloat16_t", "tfloat32_t") if e in info.get("element_types", [])), ""))
    if (a_type == "tf32" or (tensor and not simt and a_type == "f32")) \
            and "fast_f32_3xtf32" not in t and "complex" not in t:
        t.add("tf32_mma")  # on sm_80, tensor-core math on f32 operands is TF32 unless 3xTF32 is asked for
    if a_type == "cf32" and "tensor_op_tf32" in fname:
        t.add("tf32_mma")  # complex<float> on TF32 tensor cores
    if tensor and not simt and (a_type in ("f16", "bf16") or "mixed_input" in pl) and "complex" not in t:
        t.add("tensor_core_16bit")
    if simt and re.search(r"f32|sgemm", fname + " " + n.lower()) and "complex" not in t:
        t.add("simt_fp32")
    if tensor and not simt and ("f64" in els or re.search(r"(^|_)f64", fname)) and "complex" not in t:
        t.add("dmma_f64")
    if tensor and re.search(r"(^|_)[su]8", fname) and "mixed_input_upcast" not in t:
        t.add("int8_imma")
    if tensor and re.search(r"(^|_)[su]4", fname) and "mixed_input_upcast" not in t:
        t.add("int4_imma")
    if "bf16" in els or "bfloat16_t" in s:
        t.add("bf16")
    if re.search(r"tensor_op_f16(_|$)", fname.replace(".cu", "")):
        t.add("fp16_accumulate")
    # sparsity, structure, layout, code path
    if ("Sparse" in s or "_sparse" in pl) and "blocked_ell" not in t:
        t.add("sparse_2_4")
    if re.search(r"\b(Trmm|Syrk|Herk|Syr2k|Her2k|Symm|Hemm)\b", s) or re.search(
            r"(^|/)(trmm|syrk|herk|syr2k|her2k|symm|hemm)_", pl):
        t.add("triangular_structure")
    if "affine" in pl or "AffineRank" in s:
        t.add("affine_layout")
    if "CollectiveBuilder" in s or "cute::" in s or re.search(r"/sm80_gemm_", pl):
        t.add("cute_sm80")
    if re.search(r"GemmGrouped|Rank2KGrouped|SymmGrouped", s) or re.search(r"_grouped(_|\.)", pl):
        t.add("grouped_gemm")
    if re.search(r"GemmBatched|GemmArray", s):
        t.add("batched")
    # scheduling
    if re.search(r"StreamK|streamk", s + p):
        t.add("stream_k")
    if re.search(r"SplitKSerial\s*=\s*true|kSplitKSerial\s*=\s*true", s):
        t.add("split_k_serial")
    sw = re.findall(r"(?:GemmIdentityThreadblockSwizzle|StridedDgradIdentityThreadblockSwizzle)<(\d+)>", s)
    if any(int(x) >= 2 for x in sw) or re.search(r"swizzl(e|ing)[2-9]", pl + n.lower()):
        t.add("swizzle_raster")
    # epilogues
    if "EpilogueWithBroadcast" in s or "with_broadcast" in pl or "LinearCombinationBiasElementwise" in s:
        t.add("epilogue_broadcast")
    if "LinearCombinationResidualBlock" in s:
        t.add("epilogue_residual")
    if "LinearCombinationDRelu" in s:
        t.add("epilogue_drelu")
    if re.search(r"epilogue::thread::(ReLu|GELU|GELU_taylor|SiLu|Sigmoid|HardSwish)|LinearCombination(Relu|GELU|Silu|"
                 r"Sigmoid|HardSwish)", s) or re.search(r"GELU|Relu|ReLU", n):
        t.add("epilogue_activation")
    if re.search(r"EpilogueWithReduction|GemmWithReduction|GemmWithKReduction", s):
        t.add("epilogue_reduction")
    if re.search(r"EpilogueVisitor|Sm80EVT|VisitorAux", s):
        t.add("epilogue_visitor_tree")
    if re.search(r"LinearCombinationClamp|FastLinearCombinationClamp|OpMultiplyAddSaturate", s):
        t.add("int_requant_epilogue")
    # convolution
    conv = u["category"] == "conv" or "/conv/" in p
    if conv:
        if "kFewChannels" in s or "few_channels" in pl:
            t.add("few_channels")
        if "kFixedChannels" in s or "fixed_channels" in pl:
            t.add("fixed_channels")
        if "kOptimized" in s:
            t.add("optimized_iterator")
        elif "kAnalytic" in s:
            t.add("analytic_iterator")
        if "dgrad" in pl and ("StrideSupport::kStrided" in s or "strided_dgrad" in pl):
            t.add("strided_dgrad")
        if "StrideSupport::kUnity" in s or "unity_stride" in pl:
            t.add("unity_stride")
        if "GroupMode::kMultipleGroup" in s:
            t.add("grouped_conv_multi")
        elif "GroupMode::kSingleGroup" in s:
            t.add("grouped_conv_single")
        if "conv3d" in pl or "deconv3d" in pl or "ndhwc" in pl:
            t.add("conv3d")
        if "deconv" in pl:
            t.add("transposed_conv")
        if re.search(r"ncxhwx|cxrskx|Interleaved", p + s):
            t.add("interleaved_int_layout")
    m = re.search(r"_align(\d+)", n + " " + fname)
    if m:
        info["alignment_elements"] = int(m.group(1))
        if int(m.group(1)) < (8 if re.search(r"f16|bf16", fname) else 4):
            t.add("unaligned_access")
    # configuration-derived
    tb, wp, st = cfg.get("threadblock_shape"), cfg.get("warp_shape"), cfg.get("stages")
    if "sliced_k" in pl or "sliced_k" in n.lower() or (tb and wp and len(tb) == 3 and len(wp) == 3 and wp[2] < tb[2]):
        t.add("sliced_k")
    if isinstance(st, int) and st >= 5:
        t.add("deep_pipeline")
    if tb and len(tb) >= 2 and min(tb[0], tb[1]) <= 32 and max(tb[0], tb[1]) >= 64 and tb != [1, 1, 1]:
        t.add("skinny_tile")
    if tb and len(tb) >= 2 and tb[0] * tb[1] >= 128 * 256:
        t.add("large_tile")
    al = re.findall(r"(\d+),\s*//\s*Alignment([AB])", text)
    if al:
        info["alignment_ab"] = {k: int(v) for v, k in al}
    info["layouts"] = layout_key(u) or None
    # arithmetic class: kernels are "twins" only inside one class (fp16 vs bf16, output type, layout)
    if "mixed_input_upcast" in t:
        info["math_class"] = "mixed " + " x ".join(ops[:2])  # the pairing selects the conversion code
    elif "complex" in t:
        info["math_class"] = "complex"
    elif "fast_f32_3xtf32" in t:
        info["math_class"] = "3xTF32"
    elif simt:
        info["math_class"] = "CUDA-core " + (a_type or "")
    elif a_type in ("f16", "bf16"):
        info["math_class"] = "16-bit tensor core"
    elif a_type in ("tf32", "f32"):
        info["math_class"] = "TF32 tensor core"
    elif a_type in ("s8", "u8"):
        info["math_class"] = "int8 tensor core"
    elif a_type in ("s4", "u4"):
        info["math_class"] = "int4 tensor core"
    elif a_type == "f64" or "dmma_f64" in t:
        info["math_class"] = "f64 tensor core"
    else:
        info["math_class"] = a_type or "other"
    return t, info


# ------------------------------------------------------------------------------------------------
# Exclusions
# ------------------------------------------------------------------------------------------------
def exclusion(u, tags):
    if "03_visualize_layout" in u["file"]:
        return "a layout-printing utility, not a kernel"
    if "gemm_grouped_scheduler_sm80" in u["file"] or "rank_2k_grouped_scheduler" in u["file"] \
            or "GemmGrouped_scheduler" in u["name"]:
        return "scheduler test: checks tile schedules, does no GEMM arithmetic"
    if "bmma_b1" in tags:
        return "1-bit XOR/AND-popcount GEMM: no XLA element type maps to it"
    if "quaternion" in u["file"]:
        return "quaternion convolution: no XLA element type maps to it"
    if "complex" in tags and u["family"] not in ("A64",) and u["category"] != "blas3":
        return "complex-valued kernel inside a real-valued family"
    return None


# ------------------------------------------------------------------------------------------------
# Value and selection
# ------------------------------------------------------------------------------------------------
def unit_value(u, tags, info):
    """(base, mechanism value). value = base + mechanism value."""
    vals = sorted((MECH[x][0] for x in tags if x in MECH), reverse=True)
    mech = sum(v * (0.7 ** i) for i, v in enumerate(vals))
    base = REL.get(u["family"], 1.0)
    if u.get("harness_contract"):
        base += 2.0
    if u["unit"] == "example program":
        base += 2.0  # runs on its own (main() with a reference check), so it pairs without a test-harness wrapper
    if u["source"] == "FlashAttention":
        base += HDIM_WEIGHT.get(info.get("head_dim"), 0.0)
        if info.get("dtype") == "fp16":
            base += 1.0  # the attention contracts (fam09, fam11, fam20) are fp16
        if info.get("bundle_of"):
            base -= 3.0  # a file that only #includes other instantiation files
    return round(base, 3), round(mech, 3)


def config_key(u, info):
    """Everything that fixes the kernel except data type and layout."""
    if u["source"] == "FlashAttention":
        return ("FA", info["impl"], info["direction"], info["head_dim"], u["file"].count("causal"),
                re.sub(r"hdim\d+_(fp16|bf16)_?", "", os.path.basename(u["file"])))
    c = cfg_of(u)
    nm = re.sub(r"^SM80_Device_", "", u["name"])
    variant = nm.split(".")[0]
    variant = re.sub(r"(b?f16|f32|tf32|f64|s8|u8|s4|cf32|cf64)[tnch]?", "", variant)
    variant = re.sub(r"_?(Analytic|Optimized)_?", "_", variant)  # iterator choice: same kernel, other address path
    group = re.search(r"(Single|Multiple|Mutiple)GroupPerCTA", u["name"])  # after the '.' in grouped-conv names
    if group:
        variant += "_" + group.group(1).replace("Mutiple", "Multiple")
    # The arithmetic class (16-bit, TF32, int8, CUDA-core fp32 ...; for a mixed-input GEMM the operand pairing,
    # which selects the conversion code) is part of the kernel: twins differ only in fp16/bf16, output type,
    # layout or iterator.
    return ("CUTLASS", u["family"], json.dumps(c.get("threadblock_shape")), json.dumps(c.get("warp_shape")),
            json.dumps(c.get("instruction_shape")), c.get("stages"), variant, info.get("math_class"))


# Tags that describe a data type or a minor variant rather than a mechanism: they do not make two units
# "different mechanisms" for the diversity penalty.
NOT_A_MECHANISM = {"bf16", "fp16_accumulate", "analytic_iterator", "optimized_iterator", "int_requant_epilogue",
                   "batched"}


def mech_key(tags):
    return frozenset(t for t in tags if t not in NOT_A_MECHANISM)


def dtype_key(u, info):
    if u["source"] == "FlashAttention":
        return info["dtype"]
    return ",".join((u.get("config") or {}).get("file_elements") or []) or re.sub(r"[tnch]_", "_", u["file"])


def layout_key(u):
    return "".join(re.findall(r"(?:b?f16|f32|tf32|f64|s8|u8|s4|cf32|cf64)([tnch])", os.path.basename(u["file"])))


TWIN = 100.0


def tile_of(u, info):
    cfg = cfg_of(u)
    return json.dumps(cfg.get("threadblock_shape") or info.get("a100_tile") or info.get("head_dim"))


def select_family(cands, quota):
    """Greedy pick inside one family. At each step a unit is worth
         base + mechanism value x 0.6^(kept units with the same mechanism set)
         + novelty: tile shape +0.6, data type +0.6, stage count +0.3, layout +0.2 not yet kept.
    A unit with the same kernel configuration as a kept one (another data type, layout or iterator
    choice) is taken only when nothing else is left."""
    picked, why_not = [], {}
    seen = {"tagset": collections.Counter(), "ck": collections.Counter(),
            "tile": set(), "dtype": set(), "stages": set(), "layout": set()}
    pool = list(cands)

    def eff(c):
        u, tags, info, (base, mech) = c
        dk, lk = dtype_key(u, info), layout_key(u)
        e = base + mech * (0.6 ** seen["tagset"][mech_key(tags)])
        e += 0.6 * (tile_of(u, info) not in seen["tile"]) + 0.6 * (dk not in seen["dtype"])
        e += 0.3 * (cfg_of(u).get("stages") not in seen["stages"]) + 0.2 * (lk not in seen["layout"])
        if seen["ck"][config_key(u, info)]:
            e -= TWIN
        return e

    while len(picked) < quota and pool:
        e, best = sorted(((eff(c), c) for c in pool), key=lambda x: (-x[0], x[1][0]["id"]))[0]
        pool.remove(best)
        u, tags, info, _ = best
        seen["tagset"][mech_key(tags)] += 1
        seen["ck"][config_key(u, info)] += 1
        seen["tile"].add(tile_of(u, info))
        seen["dtype"].add(dtype_key(u, info))
        seen["stages"].add(cfg_of(u).get("stages"))
        seen["layout"].add(layout_key(u))
        picked.append((best, round(e + TWIN if e < -TWIN / 2 else e, 3), e < -TWIN / 2))
    for c in pool:
        u, tags, info, _ = c
        ck = config_key(u, info)
        twins = [p[0][0]["id"] for p in picked if config_key(p[0][0], p[0][2]) == ck]
        if twins:
            why_not[u["id"]] = ("same kernel configuration as kept %s (another data type, layout or iterator)"
                                % ", ".join(twins))
        else:
            why_not[u["id"]] = "family quota (%d) filled by units with higher value or more distinct mechanisms" % quota
    return picked, why_not


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)[:110]


def main():
    root = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", ".."))
    corpus_path = os.path.join(root, "inputs", "expert_corpus_a100", "corpus.json")
    corpus = json.load(open(corpus_path))
    units = corpus["units"]
    assert len(units) == 1000 and len({u["id"] for u in units}) == 1000
    assert sum(q for q, _ in QUOTA.values()) == N_SELECT, sum(q for q, _ in QUOTA.values())

    rows, stored = [], {}
    for u in units:
        assert u["static_class"] == "sm80-native", u["id"]
        tag_text, store_text, raw, real_line = unit_source(root, u)
        if u["source"] == "FlashAttention":
            tags, info = tags_flash(u, tag_text, raw)
        else:
            tags, info = tags_cutlass(u, tag_text)
        info["source_line"] = real_line
        stored[u["id"]] = store_text
        rows.append((u, tags, info))

    by_family = collections.defaultdict(list)
    not_selected = {}
    for u, tags, info in rows:
        ex = exclusion(u, tags)
        v = unit_value(u, tags, info)
        if ex:
            not_selected[u["id"]] = (u, tags, info, v, "excluded: " + ex)
            continue
        if u["family"] not in QUOTA:
            not_selected[u["id"]] = (u, tags, info, v, "family not kept: " + ZERO_QUOTA_REASON.get(
                u["family"], "low ML relevance"))
            continue
        by_family[u["family"]].append((u, tags, info, v))

    selected = []
    for fam in sorted(QUOTA):
        quota, reason = QUOTA[fam]
        cands = by_family.get(fam, [])
        assert len(cands) >= quota, (fam, len(cands), quota)
        picked, why_not = select_family(cands, quota)
        for (u, tags, info, v), e, as_twin in picked:
            if as_twin:
                info["kept_as_variant"] = "same configuration as another kept unit; taken because the family had no other unit left"
            selected.append((u, tags, info, v, e, reason))
        for c in cands:
            if c[0]["id"] in why_not:
                not_selected[c[0]["id"]] = (c[0], c[1], c[2], c[3], why_not[c[0]["id"]])
    assert len(selected) == N_SELECT and len(selected) + len(not_selected) == 1000

    out = os.path.join(root, OUT_REL)
    kdir = os.path.join(out, "kernels")
    os.makedirs(kdir, exist_ok=True)
    for f in os.listdir(kdir):
        os.remove(os.path.join(kdir, f))

    def mech_list(tags):
        return sorted((x for x in tags if x in MECH), key=lambda x: (-MECH[x][0], x))

    sel_rows = []
    for u, tags, info, v, e, reason in sorted(selected, key=lambda r: r[0]["id"]):
        ext = ".cu"
        fname = "%s__%s%s" % (u["id"], safe(u["name"]), ext)
        hdr = ("// %s  %s\n// Source: %s %s @ %s, %s line %d\n// Selected for the XLA v2 corpus by "
               "tools/corpus/select_top250.py. Read-only copy of upstream text; licence as upstream.\n"
               % (u["id"], u["name"], u["source"], "NVIDIA/cutlass" if u["source"] == "CUTLASS"
                  else "Dao-AILab/flash-attention", u["commit"][:12], u["file"], info["source_line"]))
        if info.get("a100_tile"):
            hdr += "// A100 tile from the launch template: %s\n" % json.dumps(info["a100_tile"])
        with open(os.path.join(kdir, fname), "w") as f:
            f.write(hdr + "\n" + stored[u["id"]])
        top = mech_list(tags)[:4]
        sel_rows.append(dict(u, **{
            "selection": {
                "value": round(v[0] + v[1], 3), "value_base": v[0], "value_mechanisms": v[1], "value_at_pick": e,
                "mechanisms": mech_list(tags),
                "kernel_info": info,
                "why_kept": "%s %s; mechanisms: %s" % (u["operator"], u["precision"],
                                                       ", ".join(top) if top else "baseline configuration"),
                "family_quota": QUOTA[u["family"]][0],
                "family_reason": reason,
                "stored_source": os.path.join("kernels", fname),
            }}))

    rej_rows = []
    for uid in sorted(not_selected):
        u, tags, info, v, why = not_selected[uid]
        rej_rows.append({"id": uid, "family": u["family"], "batch": u["batch"], "name": u["name"], "file": u["file"],
                         "value": round(v[0] + v[1], 3), "mechanisms": mech_list(tags), "why_not": why})

    script_path = os.path.abspath(__file__)
    summary = {
        "rule": "tools/corpus/select_top250.py",
        "script_sha256": sha256(script_path),
        "corpus_sha256": sha256(corpus_path),
        "corpus_rule": corpus.get("rule"), "corpus_seed": corpus.get("seed"),
        "n_corpus": len(units), "n_selected": len(sel_rows),
        "target_gpu": corpus.get("target_gpu"),
        "by_category": dict(sorted(collections.Counter(r["category"] for r in sel_rows).items())),
        "by_source": dict(sorted(collections.Counter(r["source"] for r in sel_rows).items())),
        "by_unit": dict(sorted(collections.Counter(r["unit"] for r in sel_rows).items())),
        "by_family": {f: {"kept": sum(1 for r in sel_rows if r["family"] == f),
                          "in_corpus": sum(1 for u in units if u["family"] == f)}
                      for f in sorted({u["family"] for u in units})},
        "by_batch": dict(sorted(collections.Counter(r["batch"] for r in sel_rows).items())),
        "with_harness_contract": sum(1 for r in sel_rows if r.get("harness_contract")),
        "by_mechanism": dict(sorted(collections.Counter(m for r in sel_rows for m in r["selection"]["mechanisms"])
                                    .items(), key=lambda kv: (-kv[1], kv[0]))),
        "excluded": sum(1 for r in rej_rows if r["why_not"].startswith("excluded")),
        "family_not_kept": sum(1 for r in rej_rows if r["why_not"].startswith("family not kept")),
    }
    with open(os.path.join(out, "selection.json"), "w") as f:
        json.dump({"rule": summary["rule"], "n_units": len(sel_rows), "units": sel_rows}, f, indent=1)
        f.write("\n")
    with open(os.path.join(out, "not_selected.json"), "w") as f:
        json.dump({"rule": summary["rule"], "n_units": len(rej_rows), "units": rej_rows}, f, indent=1)
        f.write("\n")
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
        f.write("\n")
    write_readme(out, sel_rows, rej_rows, summary, units)
    print("selected %d of %d units -> %s" % (len(sel_rows), len(units), os.path.relpath(out, root)))
    print(json.dumps({k: summary[k] for k in ("by_category", "by_source", "with_harness_contract", "excluded",
                                              "family_not_kept")}, indent=1))


def write_readme(out, sel, rej, summary, units):
    fam_meta = {}
    for u in units:
        fam_meta.setdefault(u["family"], (u["operator"], u["precision"], u["category"]))
    L = []
    L.append("# A100 expert corpus, v2: the 250 kernels kept for the XLA experiment\n")
    L.append("Generated by `tools/corpus/select_top250.py` from `inputs/expert_corpus_a100/corpus.json` (1,000 "
             "sm80-native units). Do not edit by hand; change the tool and rerun it:\n")
    L.append("```bash\npython3 -I tools/corpus/select_top250.py\n```\n")
    L.append("## What was kept\n")
    L.append("| | Units |\n|---|---|")
    for k, v in summary["by_category"].items():
        L.append("| %s | %d |" % (k, v))
    L.append("| **Total** | **%d** |\n" % summary["n_selected"])
    L.append("- Sources: %s. Unit kinds: %s." % (", ".join("%s %d" % kv for kv in summary["by_source"].items()),
                                                 ", ".join("%s %d" % kv for kv in summary["by_unit"].items())))
    L.append("- %d of the 250 already map to a harness contract (they can be paired now); the corpus had 179."
             % summary["with_harness_contract"])
    L.append("- Not kept: %d excluded by rule, %d in families kept at zero, the rest cut by family quotas and "
             "diversity (`not_selected.json` gives each unit's reason).\n"
             % (summary["excluded"], summary["family_not_kept"]))
    L.append("## How they were chosen\n")
    L.append("1. **Exclude** what no XLA program can reach: 1-bit GEMMs, the quaternion convolution, complex "
             "SIMT kernels inside real-valued families, a layout-printing utility, scheduler tests that do no "
             "arithmetic.")
    L.append("2. **Tag** each unit with the A100 mechanisms its own source uses (table below). The text of the "
             "unit is its TEST block, its FlashAttention instantiation file, or its example program; "
             "FlashAttention-2 units also carry the tile the launch template picks on an A100.")
    L.append("3. **Value** = base + mechanism value. Base: workload relevance of the family (0-5), +2 if a "
             "harness contract already exists (the unit can be paired now), +2 for an example program (it runs "
             "on its own, with a reference check, so it pairs without a test-harness wrapper); attention adds a "
             "head-dimension weight (64 and 128: 1.0; 96, 192, 256: 0.6; 32: 0.2), +1 for fp16 (the attention "
             "contracts are fp16) and -3 for a file that only `#include`s other instantiation files. Mechanism "
             "value: the unit's mechanism values, largest first, each next one weighted 0.7 times the one before.")
    L.append("4. **Quota per family** (table below). Inside a family units are taken greedily; at each step a unit "
             "is worth base + mechanism value x 0.6^(kept units with the same mechanism set) + 0.6 for a tile "
             "shape, 0.6 for a data type, 0.3 for a stage count and 0.2 for a layout not yet kept. Data type, "
             "accumulator type, iterator choice, int8 clamping and batching do not count as mechanisms here. A "
             "unit with the same kernel configuration as a kept one (same tile, warp tile, instruction, stages "
             "and arithmetic class; only fp16 vs bf16, output type, layout or Analytic vs Optimized iterator "
             "differ) is taken only when the family has nothing else left; `selection.json` marks those with "
             "`kept_as_variant`. For a mixed-input GEMM the operand pairing is part of the configuration, "
             "because it selects the conversion code.\n")
    L.append("Values and quotas are judgment, from A100 hardware facts, the code paths of XLA v1 "
             "(`openxla/xla@97b8433b`) and the round r01 findings; they are not measurements. Whether a kept "
             "kernel shows a gap is still decided by pairing it with XLA on the A100 "
             "(`references/EXPERT_EVIDENCE.md`, gate G5).\n")
    L.append("## Mechanisms and their values\n")
    L.append("| Mechanism | Value | What it is | Why it can matter for XLA v1 on the A100 | Kept units |")
    L.append("|---|---|---|---|---|")
    for k, (v, what, why) in sorted(MECH.items(), key=lambda kv: (-kv[1][0], kv[0])):
        L.append("| `%s` | %.1f | %s | %s | %d |" % (k, v, what, why or "", summary["by_mechanism"].get(k, 0)))
    L.append("")
    L.append("## Quotas per family\n")
    L.append("| Family | Operator | Precision | Kept / corpus | Why |")
    L.append("|---|---|---|---|---|")
    for f in sorted(fam_meta):
        op, prec, cat = fam_meta[f]
        k = summary["by_family"][f]
        why = QUOTA[f][1] if f in QUOTA else ZERO_QUOTA_REASON.get(f, "low ML relevance")
        L.append("| %s | %s | %s | %d / %d | %s |" % (f, op, prec, k["kept"], k["in_corpus"], why))
    L.append("")
    L.append("## The 250\n")
    L.append("| ID | Family | Batch | Kernel | Mechanisms (highest value first) | Value |")
    L.append("|---|---|---|---|---|---|")
    for r in sel:
        s = r["selection"]
        nm = r["name"]
        if r["source"] == "FlashAttention":
            nm = os.path.basename(r["file"])
            ti = s["kernel_info"].get("a100_tile")
            if ti:
                nm += " (A100 tile %dx%d, %d warps)" % (ti["kBlockM"], ti["kBlockN"], ti["warps"])
        L.append("| %s | %s | %s | `%s` | %s | %.2f |" % (r["id"], r["family"], r["batch"], nm,
                                                          ", ".join(s["mechanisms"][:5]), s["value"]))
    L.append("")
    L.append("## Files\n")
    L.append("| File | What |\n|---|---|")
    L.append("| `selection.json` | the 250 corpus records, each with `selection`: value, mechanisms, kernel info, "
             "why kept, family quota, stored source |")
    L.append("| `not_selected.json` | the other 750 with value, mechanisms and why not kept |")
    L.append("| `summary.json` | counts by category, family, batch and mechanism; hashes of the corpus and the tool |")
    L.append("| `kernels/` | each kept unit's own source text, with a header naming its upstream file, line and "
             "commit (read-only copies; licences as upstream: CUTLASS and FlashAttention are BSD-3-Clause) |")
    L.append("")
    with open(os.path.join(out, "README.md"), "w") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    main()
