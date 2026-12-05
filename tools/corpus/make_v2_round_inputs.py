#!/usr/bin/env python3
"""Round inputs of the v2 run: each unit of a batch gets its own training workload(s), so that the
speed-up of a round is measured on the workloads of the batch's expert kernels (the user's
instruction of 2026-11-26: "the speed-up should be tested by the expert kernels").

  python3 -I tools/corpus/make_v2_round_inputs.py

Reads   inputs/expert_corpus_a100/top250/batches_v2.json
Writes  inputs/expert_corpus_a100/top250/round_workloads_v2.json   unit -> family, shape, kinds, the side that runs the unit
        inputs/pairing_table.json   one record per workload family of the batches written so far: contract,
                                    contract_sha256, training shapes (one or more per unit), the units, status "unpaired"
        inputs/batches.json         the rounds r01..r05 (tools/suite.py intake format); a round whose
                                    families are not written yet has "families": [] and "contracts_written": false

Contracts of a batch are written before its round starts, from the units' sources and the
libraries' own documentation, never from a measurement. Batch B1 (round r01) is written here;
B2..B5 follow at their rounds' intake. Each workload sets the parameters of its unit (head size,
dtype, causal, softcap, grouped-query heads, cache kind, split regime), so that the unit's own
kernel is what the expert side runs; the size is a typical one for that use (prefill: 2k-token
sequences; decode: one to four new tokens over a 2k to 32k cache), with B x H large enough to fill
the A100, or small where the unit is the split-KV kernel, which exists for that case.
"""
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
TOP = os.path.join(REPO, "inputs", "expert_corpus_a100", "top250")
EVAL_SEED_BASE = 20262226      # differs from v1's 20262124, so that v2's evaluation shapes are not v1's

ATTN_COMMON = {
    "oracle": "float64 on the CPU, one (batch, head) at a time, query blocks of <= 512 rows (workloads_v2.attn64)",
    "tolerance": {"rule": "library",
                  "source": "FlashAttention tests/test_flash_attn.py: error <= 2 x the error of attention_ref(upcast=False) "
                            "(the same-dtype torch reference) + 1e-5; the same rule as the v1 contracts fam09/fam11/fam20",
                  "check": "per output: max |out - ref64| <= 2 * max |torch_lowp - ref64| + 1e-5, all finite; torch_lowp computed on the GPU "
                           "at case creation (workloads_v2.attn_lowp_ref) and stored in case.json"},
    "conventions": "scale 1/sqrt(D); grouped-query heads: query head h reads kv head h // (Hq/Hkv); causal masks bottom-right aligned "
                   "(query i sees key j iff j <= i + Sk - Sq); softcap c > 0: s -> c*tanh(s/c) before mask and softmax",
    "import_rule": "the module is the reference composition (logits in the input dtype rounded once, softmax in f32, probabilities "
                   "rounded to the input dtype, @ v), as v1's import rule for fp16 attention (harness/export.py SDPAReference); "
                   "grouped-query heads are expanded with expand + reshape as model code does (workloads_v2.repeat_kv)",
    "layout": "each side receives its native layout before the timed range (FlashAttention: [B, S, H, D] contiguous)",
}


def attn_contract(name, workload, dtype, inputs, outputs, size_range, extra=None):
    c = {"name": name, "workload": workload, "contract": dict(ATTN_COMMON, dtype=dtype, inputs=inputs, outputs=outputs,
                                                               size_range=size_range, **(extra or {}))}
    return c


CONTRACTS = {}
for dt, tname in (("f16", "fp16"), ("bf16", "bf16")):
    CONTRACTS[f"v2a_prefill_{dt}"] = attn_contract(
        f"Attention prefill, forward, {tname}", "o = attention(q, k, v); Sq = Sk = S",
        f"{tname} q, k, v; f32 softmax inside every side; {tname} o",
        {"q": "[B, Hq, S, D]", "k": "[B, Hkv, S, D]", "v": "[B, Hkv, S, D]"}, {"o": f"[B, Hq, S, D] {tname}"},
        {"shape": "[B, Hq, Hkv, S, D, causal, softcap]", "D": "the head sizes of the batch units", "S": "256 .. 4096",
         "B": "1 .. 8", "cap": "B*Hq*S*S <= 2**29"})
    CONTRACTS[f"v2a_dec_{dt}"] = attn_contract(
        f"Attention decode over a slotted KV cache, {tname}",
        "o = attention(q, k_cache[slot], v_cache[slot]); the new tokens' keys are already in the cache (Sq <= Sk)",
        f"{tname} q, caches; int32 slot; f32 softmax inside every side; {tname} o",
        {"q": "[B, Hq, Sq, D]", "k_cache": "[Bc, Hkv, Sk, D]", "v_cache": "[Bc, Hkv, Sk, D]", "slot": "[B] int32, distinct rows of the cache"},
        {"o": f"[B, Hq, Sq, D] {tname}"},
        {"shape": "[B, Hq, Hkv, Sq, Sk, D, causal, softcap, Bc]", "Sq": "1 .. 8 new tokens", "Sk": "1024 .. 32768", "B": "1 .. 16",
         "Bc": "2 B cache rows"},
        {"why_slot": "the decode step of a server that keeps each sequence in a row of a preallocated cache; it is also the call that "
                     "makes FlashAttention-2 run its split-KV kernels (fwd_kvcache with cache_batch_idx), split or not by its heuristic"})
    CONTRACTS[f"v2a_paged_{dt}"] = attn_contract(
        f"Attention over a paged KV cache, {tname}",
        "o = attention(q, gather(k_pages, page_table), gather(v_pages, page_table)); every page full; the new tokens are the last Sq of Sk",
        f"{tname} q, pages; int32 page table; f32 softmax inside every side; {tname} o",
        {"q": "[B, Hq, Sq, D]", "k_pages": "[P, page, Hkv, D]", "v_pages": "[P, page, Hkv, D]",
         "page_table": "[B, Sk/page] int32, a permutation of the P = B*Sk/page pages"},
        {"o": f"[B, Hq, Sq, D] {tname}"},
        {"shape": "[B, Hq, Hkv, Sq, Sk, D, causal, softcap, page]", "Sq": "1 (decode) .. 512 (chunked prefill)", "Sk": "1024 .. 16384",
         "page": "64"})
CONTRACTS["v2a_varlen_f16"] = attn_contract(
    "Attention forward over a batch of sequences of different lengths, fp16",
    "per sequence b: o[b, :, :len_b] = attention over its first len_b tokens; rows beyond len_b are 0",
    "fp16 q, k, v (padded to Smax); int32 lens; f32 softmax inside every side; fp16 o",
    {"q": "[B, H, Smax, D]", "k": "[B, H, Smax, D]", "v": "[B, H, Smax, D]", "lens": "[B] int32 in [Smax/4, Smax], lens[0] = Smax"},
    {"o": "[B, H, Smax, D] fp16, zero beyond each length"},
    {"shape": "[B, H, Smax, D, causal]", "Smax": "256 .. 2048", "B": "2 .. 16"},
    {"layout_note": "the padded batch is the contract's layout; packed (cu_seqlens) sides pack and unpack outside the timed call"})

# ---- batch B2 (round r02): attention backward (written 2026-11-27, at r02's intake)
for dt, tname in (("f16", "fp16"), ("bf16", "bf16")):
    CONTRACTS[f"v2b_bwd_{dt}"] = attn_contract(
        f"Attention backward (training step), {tname}",
        "dq, dk, dv = the gradients of o = attention(q, k, v) against do; Sq = Sk = S; grouped-query heads sum their gradients "
        "into their key/value head",
        f"{tname} q, k, v, do; f32 softmax and f32 dp/ds inside every side; {tname} dq, dk, dv",
        {"q": "[B, Hq, S, D]", "k": "[B, Hkv, S, D]", "v": "[B, Hkv, S, D]", "do": "[B, Hq, S, D]"},
        {"dq": f"[B, Hq, S, D] {tname}", "dk": f"[B, Hkv, S, D] {tname}", "dv": f"[B, Hkv, S, D] {tname}"},
        {"shape": "[B, Hq, Hkv, S, D, causal, softcap]", "D": "the head sizes of the batch units", "S": "256 .. 4096", "B": "1 .. 8",
         "cap": "B*Hq*S*S <= 2**28"},
        {"oracle": "float64 on the CPU, one (batch, query head) at a time over the whole sequence: the exact gradients of the "
                   "contract's attention (workloads_v2.attn_bwd64; checked against torch.autograd in float64)",
         "tolerance": dict(ATTN_COMMON["tolerance"],
                           check="per output (dq, dk, dv): max |grad - ref64| <= 2 * max |grad_torch_lowp - ref64| + 1e-5, all finite; "
                                 "grad_torch_lowp = torch.autograd through attention_ref(upcast=False) on the GPU at case creation "
                                 "(workloads_v2.attn_bwd_lowp_ref), as FlashAttention's tests compare gradients"),
         "import_rule": "the module is the backward of the reference composition, op by op, recomputing the forward from q, k, v "
                        "(v1's fam20, Amendment 3 A3.2, extended): s = cap((q / sqrt(D)) @ k^T) in the input dtype; p = softmax(mask(s)) "
                        "in f32; dv = p.to(dtype)^T @ do; dp = (do @ v^T) in f32; ds = p * (dp - rowsum(dp * p)) (times 1 - tanh^2 "
                        "under softcap) rounded to the input dtype; dq = ds @ k / sqrt(D); dk = ds^T @ q / sqrt(D); grouped heads: "
                        "k, v expanded as model code does, dk, dv summed over the group",
         "timed_range": "experts run their forward (o and the log-sum-exp their backward reads) and their backward inside the timed "
                        "call, as v1's fam20 does since its Amendment 7: the module recomputes the forward as well"})

# ---- batch B2 (round r02): convolution data and weight gradients (written 2026-11-27, at r02's intake)
CONV_DT_TEXT = {"f16": ("fp16 dy and w/x; fp16 result", "fp16"), "f16f32": ("fp16 dy and w/x; f32 result", "f32"),
                "f32": ("f32 dy and w/x; f32 result", "f32")}
for op in ("dgrad", "wgrad"):
    for nd in (2, 3):
        for dt in ("f16", "f16f32", "f32"):
            if nd == 3 and dt == "f16":
                continue
            sp, fl, osp = ("H, W", "R, S", "P, Q") if nd == 2 else ("D, H, W", "T, R, S", "Z, P, Q")
            dtext, otype = CONV_DT_TEXT[dt]
            what = "data gradient dx" if op == "dgrad" else "weight gradient dw"
            ins = {"dy": f"[N, {osp}, K] (the output gradient)"}
            ins.update({"w": f"[K, {fl}, C] (the filter)"} if op == "dgrad" else {"x": f"[N, {sp}, C] (the forward input)"})
            outs = {"dx": f"[N, {sp}, C] {otype}"} if op == "dgrad" else {"dw": f"[K, {fl}, C] {otype}"}
            CONTRACTS[f"v2c_{op}{nd}d_{dt}"] = {
                "name": f"Convolution {what}, {nd}-D, channels-last, {dtext}",
                "workload": f"the {what} of y = conv{nd}d(x, w) (cross-correlation, dilation 1, padding pad, stride stride) for the output "
                            f"gradient dy; {osp} = ({sp} + 2 pad - {fl}) // stride + 1",
                "contract": {
                    "dtype": dtext + ("; the f32 units' TF32 tensor-core math is allowed by the tolerance (torch's cuDNN default)"
                                      if dt == "f32" else "; f32 or fp16 accumulation inside a side"),
                    "inputs": ins, "outputs": outs,
                    "oracle": f"torch.nn.grad.conv{nd}d_{'input' if op == 'dgrad' else 'weight'} in float64 on the CPU (workloads_v2.conv_ref64)",
                    "tolerance": {"rule": "library-style",
                                  "check": "max |out - ref64| <= 2 * max |torch_same_dtype - ref64| + 1e-5, all finite; torch_same_dtype = the "
                                           "module's composition run by torch's own convolution kernels (cuDNN, with its default TF32 for f32) "
                                           "on the GPU at case creation; an expert that accumulates in fp16 can exceed it, which the pairing records"},
                    "size_range": ({"shape": "[N, H, W, C, K, R, S, stride, pad]", "H = W": "7 .. 112", "C, K": "16 .. 512, some not multiples of 8",
                                    "R = S": "1 or 3", "stride": "1 or 2", "pad": "R // 2"} if nd == 2 else
                                   {"shape": "[N, D, H, W, C, K, T, R, S, stride, pad]", "D": "4 .. 32", "H = W": "7 .. 56",
                                    "C, K": "16 .. 256", "T = R = S": "1 or 3", "stride": "1 or 2", "pad": "T // 2"}),
                    "import_rule": ("the module computes the gradient as the convolution that yields it, in the input dtype: "
                                    + ("conv_transpose(dy, w) with the output padding that restores the input size" if op == "dgrad" else
                                       "conv(x with channels as batch, dy with batch as channels, dilation = stride) cropped to the filter")
                                    + ("; the fp16 result widened to f32" if dt == "f16f32" else "")
                                    + "; exported at precision HIGHEST (tools/harness/export.py), so XLA uses no TF32 for f32"),
                    "expert": "CUTLASS unit-test kernel types, one side per unit (inputs/expert_wrappers/v2/cutlass_conv_units.json)"}}

GEMM_RULE = {"rule": "library-style",
             "check": "per output: max |out - ref64| <= 2 * max |torch_same_dtype - ref64| + 1e-5, all finite; the torch composition in the "
                      "contract dtype (cuBLAS, f32 accumulation) runs on the GPU at case creation (workloads_v2 extra)"}
CONTRACTS["v2_swiglu_bf16"] = {"name": "Gated MLP (SwiGLU): two GEMMs sharing their input and a SiLU-multiply epilogue, bf16",
                               "workload": "y = silu(x @ w0^T + b0) * (x @ w1^T + b1)",
                               "contract": {"dtype": "bf16 x, w0, b0, w1, b1 and y; f32 accumulation", "inputs": {"x": "[M, K]", "w0": "[N, K]", "b0": "[N]",
                                            "w1": "[N, K]", "b1": "[N]"}, "outputs": {"y": "[M, N] bf16"},
                                            "oracle": "float64 of the formula from the bf16 inputs", "tolerance": GEMM_RULE,
                                            "size_range": {"shape": "[M, N, K]", "M": "256 .. 8192 tokens", "K": "1024 .. 8192", "N": "2 .. 3.5 K"},
                                            "expert": "CUTLASS example 45 DualGemm, its bf16 element types, D0/D1 not stored (inputs/expert_wrappers/v2/cutlass45_swiglu.cu)"}}
CONTRACTS["v2_ln_gemm_f16"] = {"name": "GEMM, LayerNorm, GEMM (transformer projection, norm and FFN up-projection), fp16",
                               "workload": "y = LayerNorm(x @ w0^T; gamma, beta, eps 1e-6) @ w1^T; F = 4 H",
                               "contract": {"dtype": "fp16 x, w0, gamma, beta, w1, y; f32 accumulation; LayerNorm in f32, its output rounded to fp16",
                                            "inputs": {"x": "[T, H]", "w0": "[H, H]", "gamma": "[H]", "beta": "[H]", "w1": "[F, H]"},
                                            "outputs": {"y": "[T, F] fp16"}, "oracle": "float64 of the formula from the fp16 inputs",
                                            "tolerance": GEMM_RULE, "size_range": {"shape": "[T, H, F]", "T": "512 .. 16384", "H": "512 .. 2048", "F": "4 H"},
                                            "expert": "CUTLASS example 37 GemmLayernorm (wrapper to come: inputs/expert_wrappers/v2/cutlass37_ln_gemm.cu)"}}
CONTRACTS["v2_bmm_merge_f16"] = {"name": "Batched GEMM with the heads merged into the output rows (attention P @ V), fp16",
                                 "workload": "d = (a @ b) viewed [Bt, H, M, N], permuted to [Bt, M, H, N]; H = 12",
                                 "contract": {"dtype": "fp16 a, b, d; f32 accumulation", "inputs": {"a": "[Bt*H, M, K]", "b": "[Bt*H, K, N]"},
                                              "outputs": {"d": "[Bt, M, H, N] fp16"}, "oracle": "float64 batched GEMM and permute",
                                              "tolerance": GEMM_RULE, "size_range": {"shape": "[Bt, H, M, N, K]", "H": "12 (the expert's compile-time D1)",
                                                                                     "M = K": "128 .. 2048", "N": "64 or 128"},
                                              "expert": "CUTLASS example 39 TTTGemmBatchedPermuteD (inputs/expert_wrappers/v2/cutlass39_bmm_merge.cu)"}}
CONTRACTS["v2_gather_gemm_f16"] = {"name": "Gather rows, GEMM, scatter rows (token routing of a mixture-of-experts layer), fp16 in, f32 out",
                                   "workload": "d[idx] = x[idx] @ w + c[idx]; d = 0 elsewhere",
                                   "contract": {"dtype": "fp16 x, w; f32 c, d; int32 idx (distinct rows); f32 accumulation",
                                                "inputs": {"x": "[N, K]", "w": "[K, M]", "c": "[N, M]", "idx": "[I] int32"}, "outputs": {"d": "[N, M] f32"},
                                                "oracle": "float64 of the formula", "tolerance": GEMM_RULE,
                                                "size_range": {"shape": "[N, K, M, I]", "N": "2048 .. 32768", "I": "N/16 .. N/2"},
                                                "module_note": "x[idx].float() @ w.float(): the fp16 product with f32 accumulation and f32 output, written as "
                                                               "a model writes it; the f16-to-f32 conversion is exact, so a compiler may run it on fp16 tensor cores",
                                                "expert": "CUTLASS example 36 GemmUniversal with GatherB and ScatterD (inputs/expert_wrappers/v2/cutlass36_gather_gemm.cu)"}}

# ---- batch B1: every unit and its workload(s). (family, shape, kinds, the expert side that runs this unit)
P16, PB, DF, DB, GF, GB = "v2a_prefill_f16", "v2a_prefill_bf16", "v2a_dec_f16", "v2a_dec_bf16", "v2a_paged_f16", "v2a_paged_bf16"
B1 = {
    # A02 attention prefill (FA2 flash_fwd_hdim*, FA3 sm80 non-split non-paged)
    "K0314": [(P16, [2, 16, 16, 2048, 192, 0, 0], ["normal", "scaled"], "E_fa2_fwd")],
    "K0323": [(P16, [2, 16, 16, 2048, 256, 1, 0], ["normal"], "E_fa2_fwd")],
    "K0328": [(P16, [4, 32, 32, 2048, 64, 1, 0], ["normal"], "E_fa2_fwd")],
    "K0327": [(P16, [2, 16, 4, 2048, 192, 1, 50], ["normal"], "E_fa3_fwd")],
    "K0316": [(P16, [2, 16, 8, 2048, 256, 1, 50], ["normal"], "E_fa3_fwd")],
    "K0311": [(P16, [4, 32, 8, 2048, 64, 1, 0], ["normal"], "E_fa3_fwd")],
    "K0308": [(P16, [4, 32, 8, 2048, 96, 0, 0], ["normal"], "E_fa3_fwd")],
    "K0312": [(P16, [4, 32, 8, 2048, 96, 1, 50], ["normal"], "E_fa3_fwd")],
    "K0333": [(PB, [4, 32, 32, 2048, 32, 1, 0], ["normal", "scaled"], "E_fa2_fwd")],
    "K0331": [(PB, [2, 32, 8, 2048, 128, 1, 0], ["normal"], "E_fa3_fwd")],
    "K0325": [(PB, [2, 16, 4, 2048, 192, 1, 0], ["normal"], "E_fa3_fwd")],
    "K0322": [(PB, [2, 16, 4, 2048, 256, 0, 0], ["normal"], "E_fa3_fwd")],
    # CUTLASS example 41, fixed sequence length: its own defaults (batch 16, 12 heads, head size 64, 1024 tokens, not causal)
    "K0287": [(P16, [16, 12, 12, 1024, 64, 0, 0], ["normal"], "E_cutlass41_fixed")],
    # A03 FA2 split-KV decode: split_align (num_splits 1: B*H >= 0.8 * 2 * 108) and split (small B*H, long cache)
    "K0643": [(DF, [8, 32, 32, 1, 4096, 128, 0, 0, 16], ["normal", "scaled"], "E_fa2_kvcache")],
    "K0640": [(DF, [8, 32, 32, 4, 4096, 128, 1, 0, 16], ["normal"], "E_fa2_kvcache")],
    "K0639": [(DF, [8, 32, 32, 1, 2048, 256, 0, 0, 16], ["normal"], "E_fa2_kvcache")],
    "K0637": [(DF, [8, 32, 32, 4, 2048, 256, 1, 0, 16], ["normal"], "E_fa2_kvcache")],
    "K0631": [(DF, [16, 32, 32, 1, 8192, 32, 0, 0, 32], ["normal"], "E_fa2_kvcache")],
    "K0628": [(DF, [16, 32, 32, 1, 4096, 64, 0, 0, 32], ["normal"], "E_fa2_kvcache")],
    "K0613": [(DF, [16, 32, 32, 4, 4096, 64, 1, 0, 32], ["normal"], "E_fa2_kvcache")],
    "K0621": [(DF, [1, 16, 16, 1, 16384, 128, 0, 0, 2], ["normal"], "E_fa2_kvcache")],
    "K0626": [(DF, [1, 16, 16, 4, 16384, 128, 1, 0, 2], ["normal"], "E_fa2_kvcache")],
    "K0627": [(DF, [1, 16, 16, 1, 16384, 192, 0, 0, 2], ["normal"], "E_fa2_kvcache")],
    "K0620": [(DF, [1, 16, 16, 4, 16384, 192, 1, 0, 2], ["normal"], "E_fa2_kvcache")],
    "K0616": [(DF, [1, 16, 16, 1, 16384, 256, 0, 0, 2], ["normal"], "E_fa2_kvcache")],
    "K0614": [(DF, [1, 16, 16, 4, 16384, 256, 1, 0, 2], ["normal"], "E_fa2_kvcache")],
    "K0634": [(DF, [1, 16, 16, 4, 32768, 32, 1, 0, 2], ["normal"], "E_fa2_kvcache")],
    "K0632": [(DF, [1, 16, 16, 1, 16384, 96, 0, 0, 2], ["normal"], "E_fa2_kvcache")],
    "K0618": [(DF, [1, 16, 16, 4, 16384, 96, 1, 0, 2], ["normal"], "E_fa2_kvcache")],
    "K0641": [(DB, [8, 32, 32, 1, 2048, 192, 0, 0, 16], ["normal", "scaled"], "E_fa2_kvcache")],
    "K0622": [(DB, [8, 32, 32, 1, 4096, 96, 0, 0, 16], ["normal"], "E_fa2_kvcache")],
    "K0615": [(DB, [8, 32, 32, 4, 4096, 96, 1, 0, 16], ["normal"], "E_fa2_kvcache")],
    # A02 FA3 split (decode regime, grouped-query heads)
    "K0303": [(DF, [2, 32, 8, 1, 16384, 96, 0, 0, 4], ["normal"], "E_fa3_kvcache")],
    "K0301": [(DB, [1, 32, 8, 1, 16384, 128, 0, 50, 2], ["normal"], "E_fa3_kvcache")],
    "K0304": [(DB, [1, 16, 4, 1, 16384, 192, 0, 50, 2], ["normal"], "E_fa3_kvcache")],
    "K0324": [(DB, [2, 32, 8, 1, 16384, 64, 0, 50, 4], ["normal"], "E_fa3_kvcache")],
    # A02 FA3 paged: split (decode) and not split (chunked prefill of 512 tokens)
    "K0305": [(GF, [2, 16, 4, 1, 16384, 192, 0, 0, 64], ["normal", "scaled"], "E_fa3_paged")],
    "K0321": [(GF, [2, 32, 8, 1, 16384, 64, 0, 50, 64], ["normal"], "E_fa3_paged")],
    "K0310": [(GF, [2, 32, 8, 1, 16384, 96, 0, 0, 64], ["normal"], "E_fa3_paged")],
    "K0326": [(GF, [2, 32, 8, 4, 16384, 96, 1, 50, 64], ["normal"], "E_fa3_paged")],
    "K0329": [(GB, [4, 16, 4, 512, 4096, 192, 1, 0, 64], ["normal", "scaled"], "E_fa3_paged")],
    "K0302": [(GB, [4, 16, 8, 512, 4096, 256, 1, 0, 64], ["normal"], "E_fa3_paged")],
    "K0313": [(GB, [4, 16, 8, 512, 4096, 256, 1, 50, 64], ["normal"], "E_fa3_paged")],
    "K0307": [(GB, [4, 32, 8, 512, 4096, 64, 1, 0, 64], ["normal"], "E_fa3_paged")],
    # CUTLASS example 41, variable sequence length
    "K0644": [("v2a_varlen_f16", [8, 16, 1024, 64, 0], ["normal", "scaled"], "E_cutlass41_varlen")],
    # transformer-block fusions: the example's own default size, then a size of a current model
    "K0678": [("fam16", [32, 1024, 1024, 128], ["normal", "scaled"], "E1_cutlass35"), ("fam16", [96, 512, 512, 64], ["normal"], "E1_cutlass35")],
    "K0288": [("v2_swiglu_bf16", [4096, 4096, 8192], ["normal", "scaled"], "E_cutlass45"), ("v2_swiglu_bf16", [2048, 11008, 4096], ["normal"], "E_cutlass45")],
    "K0476": [("v2_ln_gemm_f16", [4096, 768, 3072], ["normal", "scaled"], "E_cutlass37"), ("v2_ln_gemm_f16", [8192, 1024, 4096], ["normal"], "E_cutlass37")],
    "K0889": [("v2_bmm_merge_f16", [8, 12, 384, 64, 384], ["normal", "scaled"], "E_cutlass39"), ("v2_bmm_merge_f16", [16, 12, 1024, 64, 1024], ["normal"], "E_cutlass39")],
    "K0578": [("v2_gather_gemm_f16", [8192, 4096, 4096, 2048], ["normal", "scaled"], "E_cutlass36"),
              ("v2_gather_gemm_f16", [16384, 2048, 5632, 4096], ["normal"], "E_cutlass36")],
}
# ---- batch B2: attention backward units. FlashAttention-2 units: multi-head; FlashAttention-3 units: grouped-query heads
# (group 4), the case its sm80 kernels pack (PackGQA). S = 2048 (training sequences); B * Hq = 64 at head sizes <= 128 and
# 32 above, so that B*Hq*S*S stays within the family's cap. FA3's sm80 instantiations serve causal and non-causal calls alike;
# two of its units are given the causal case.
BF, BB = "v2b_bwd_f16", "v2b_bwd_bf16"
B2 = {
    "K0144": [(BF, [2, 16, 16, 2048, 256, 1, 0], ["normal"], "E_fa2_fwdbwd")],
    "K0149": [(BF, [2, 16, 16, 2048, 192, 1, 0], ["normal"], "E_fa2_fwdbwd")],
    "K0150": [(BF, [2, 32, 32, 2048, 32, 1, 0], ["normal"], "E_fa2_fwdbwd")],
    "K0151": [(BF, [2, 32, 32, 2048, 64, 1, 0], ["normal", "scaled"], "E_fa2_fwdbwd")],
    "K0152": [(BF, [2, 16, 16, 2048, 256, 0, 0], ["normal"], "E_fa2_fwdbwd")],
    "K0154": [(BF, [2, 32, 32, 2048, 96, 1, 0], ["normal"], "E_fa2_fwdbwd")],
    "K0157": [(BF, [2, 32, 32, 2048, 96, 0, 0], ["normal"], "E_fa2_fwdbwd")],
    "K0164": [(BF, [2, 32, 32, 2048, 32, 0, 0], ["normal"], "E_fa2_fwdbwd")],
    "K0169": [(BF, [2, 16, 16, 2048, 192, 0, 0], ["normal"], "E_fa2_fwdbwd")],
    "K0147": [(BB, [2, 32, 32, 2048, 128, 0, 0], ["normal"], "E_fa2_fwdbwd")],
    "K0163": [(BB, [2, 32, 32, 2048, 64, 0, 0], ["normal", "scaled"], "E_fa2_fwdbwd")],
    "K0143": [(BF, [2, 32, 8, 2048, 96, 0, 0], ["normal"], "E_fa3_fwdbwd")],
    "K0146": [(BF, [2, 32, 8, 2048, 64, 1, 0], ["normal"], "E_fa3_fwdbwd")],
    "K0153": [(BF, [2, 32, 8, 2048, 128, 0, 0], ["normal"], "E_fa3_fwdbwd")],
    "K0165": [(BF, [2, 16, 4, 2048, 192, 0, 50], ["normal", "scaled"], "E_fa3_fwdbwd")],
    "K0168": [(BF, [2, 16, 4, 2048, 256, 0, 50], ["normal"], "E_fa3_fwdbwd")],
    "K0145": [(BB, [2, 16, 4, 2048, 256, 0, 0], ["normal"], "E_fa3_fwdbwd")],
    "K0161": [(BB, [2, 16, 4, 2048, 192, 1, 0], ["normal"], "E_fa3_fwdbwd")],
    "K0171": [(BB, [2, 32, 8, 2048, 64, 0, 50], ["normal"], "E_fa3_fwdbwd")],
    "K0172": [(BB, [2, 32, 8, 2048, 128, 0, 50], ["normal", "scaled"], "E_fa3_fwdbwd")],
}

# ---- batch B2: convolution gradient units (CUTLASS unit-test kernels, gen_conv_wrappers.py). Sizes of a ResNet-style
# network (batch 32 at 56x56 or 28x28, 3x3 and 1x1 filters; 3-D: batch 2-4, 16 frames at 28x28). Each workload matches its
# unit's purpose: unity-stride kernels get stride 1, strided-dgrad kernels stride 2, the align1/2/4 kernels channel counts
# that are multiples of 1/2/4 but not of 8. 2-D: [N, H, W, C, K, R, S, stride, pad]; 3-D: [N, D, H, W, C, K, T, R, S, stride, pad].
D16, D1632, D32 = "v2c_dgrad2d_f16", "v2c_dgrad2d_f16f32", "v2c_dgrad2d_f32"
W16, W1632, W32 = "v2c_wgrad2d_f16", "v2c_wgrad2d_f16f32", "v2c_wgrad2d_f32"
B2.update({
    "K0883": [(D16, [32, 56, 56, 64, 64, 3, 3, 1, 1], ["normal", "scaled"], "E_K0883")],
    "K0884": [(D16, [32, 56, 56, 64, 128, 3, 3, 2, 1], ["normal"], "E_K0884")],
    "K0885": [(D16, [32, 28, 28, 62, 62, 3, 3, 1, 1], ["normal"], "E_K0885")],
    "K0886": [(D16, [32, 28, 28, 60, 60, 3, 3, 1, 1], ["normal"], "E_K0886")],
    "K0887": [(D16, [16, 28, 28, 60, 124, 3, 3, 1, 1], ["normal"], "E_K0887")],
    "K0888": [(D16, [16, 56, 56, 128, 128, 3, 3, 1, 1], ["normal"], "E_K0888")],
    "K0910": [(D1632, [32, 56, 56, 128, 256, 3, 3, 2, 1], ["normal", "scaled"], "E_K0910")],
    "K0913": [(D1632, [32, 28, 28, 256, 256, 3, 3, 2, 1], ["normal"], "E_K0913")],
    "K0918": [(D1632, [32, 56, 56, 64, 64, 3, 3, 1, 1], ["normal"], "E_K0918")],
    "K0919": [(D1632, [32, 56, 56, 64, 128, 1, 1, 2, 0], ["normal"], "E_K0919")],
    "K0925": [(D1632, [32, 56, 56, 60, 124, 3, 3, 2, 1], ["normal"], "E_K0925")],
    "K0905": [(D32, [16, 56, 56, 64, 64, 3, 3, 1, 1], ["normal", "scaled"], "E_K0905")],
    "K0911": [(D32, [16, 56, 56, 60, 124, 3, 3, 2, 1], ["normal"], "E_K0911")],
    "K0477": [(W16, [32, 56, 56, 64, 64, 3, 3, 1, 1], ["normal", "scaled"], "E_K0477")],
    "K0478": [(W16, [16, 28, 28, 128, 128, 3, 3, 1, 1], ["normal"], "E_K0478")],
    "K0039": [(W1632, [32, 56, 56, 64, 256, 1, 1, 1, 0], ["normal", "scaled"], "E_K0039")],
    "K0042": [(W1632, [32, 28, 28, 60, 124, 3, 3, 1, 1], ["normal"], "E_K0042")],
    "K0047": [(W1632, [32, 56, 56, 128, 128, 3, 3, 2, 1], ["normal"], "E_K0047")],
    "K0037": [(W32, [16, 56, 56, 64, 64, 3, 3, 1, 1], ["normal", "scaled"], "E_K0037")],
    "K0040": [(W32, [16, 28, 28, 63, 63, 3, 3, 1, 1], ["normal"], "E_K0040")],
    "K0046": [(W32, [16, 28, 28, 64, 64, 3, 3, 1, 1], ["normal"], "E_K0046")],
    "K0758": [("v2c_dgrad3d_f16f32", [4, 16, 28, 28, 64, 64, 3, 3, 3, 1, 1], ["normal", "scaled"], "E_K0758")],
    "K0762": [("v2c_dgrad3d_f32", [4, 16, 28, 28, 64, 64, 3, 3, 3, 1, 1], ["normal", "scaled"], "E_K0762")],
    "K0765": [("v2c_dgrad3d_f32", [2, 16, 28, 28, 32, 64, 3, 3, 3, 2, 1], ["normal"], "E_K0765")],
    "K0469": [("v2c_wgrad3d_f16f32", [4, 16, 28, 28, 64, 128, 3, 3, 3, 1, 1], ["normal", "scaled"], "E_K0469")],
    "K0470": [("v2c_wgrad3d_f32", [2, 8, 28, 28, 64, 64, 3, 3, 3, 1, 1], ["normal"], "E_K0470")],
    "K0475": [("v2c_wgrad3d_f32", [4, 16, 28, 28, 64, 64, 3, 3, 3, 1, 1], ["normal", "scaled"], "E_K0475")],
})
# ---- batch B3 (round r03): convolution forward (written 2026-11-29, at r03's intake), from the units' CUTLASS sources
# (pinned tree e13f5cd: test/unit/conv/device, examples 13, 16, 17, 25, 26, 28, 34, 42, 46; read only). Channels-last as the
# units use them; dilation 1, cross-correlation. epi (the last shape field of the forward and transposed families): 0 none,
# 1 relu(conv + bias), 2 relu(conv + bias + residual), the epilogues of the units' LinearCombinationRelu (example 17),
# LinearCombinationBiasElementwise<ReLu> and LinearCombinationResidualBlock<Identity, plus, ReLu> (the *_with_broadcast tests).
FWD_TOL = {"rule": "library-style",
           "check": "max |out - ref64| <= 2 * max |torch_same_dtype - ref64| + 1e-5, all finite; torch_same_dtype = the module's "
                    "composition run by torch's own kernels (cuDNN, with its default TF32 for f32) on the GPU at case creation; an expert "
                    "that accumulates in fp16 or computes f32 in TF32 can exceed it, which the pairing records"}
FWD_DT_TEXT = {"f16": ("fp16 x and w; fp16 result", "fp16"), "f16f32": ("fp16 x and w; f32 result", "f32"),
               "f32": ("f32 x and w; f32 result", "f32")}
EPI_TEXT = ("epi 0: y = c; epi 1: y = relu(c + bias); epi 2: y = relu(c + bias + residual); c is the convolution, bias [channels] "
            "and residual [the output's shape] in the output dtype")


def _fwd_contract(op, nd, dt, epis):
    sp, fl, osp = ("H, W", "R, S", "P, Q") if nd == 2 else ("D, H, W", "T, R, S", "Z, P, Q")
    dtext, otype = FWD_DT_TEXT[dt]
    if op == "fprop":
        what, ins = "forward", {"x": f"[N, {sp}, C]", "w": f"[K, {fl}, C] (the filter)"}
        outs, ch = {"y": f"[N, {osp}, K] {otype}"}, "K"
        work = (f"c = conv{nd}d(x, w) (cross-correlation, dilation 1, padding pad, stride stride); {osp} = ({sp} + 2 pad - {fl}) "
                f"// stride + 1")
        mod = f"torch.nn.functional.conv{nd}d on channels-first views of x and w"
    else:  # the transposed convolution in CUTLASS's problem-size convention (conv2d_problem_size.h, Operator::kDeconv)
        what, ins = "transposed (deconvolution)", {"x": f"[N, {osp}, K] (the input)", "w": f"[C, {fl}, K] (the filter)"}
        outs, ch = {"y": f"[N, {sp}, C] {otype}"}, "C"
        work = (f"c = conv_transpose{nd}d(x, w), the adjoint of conv{nd}d with filter w[c, r, s, k] as its [K, {fl}, C] filter, stride "
                f"stride, padding pad, and the output padding that makes the output {sp}; {osp} = ({sp} + 2 pad - {fl}) // stride + 1")
        mod = f"torch.nn.functional.conv_transpose{nd}d on channels-first views, the filter permuted to [K, C, {fl}]"
    ins.update({"bias": f"[{ch}] (epi >= 1)", "residual": f"the output's shape (epi 2)"})
    shape = (f"[N, H, W, C, K, R, S, stride, pad, epi]" if nd == 2 else f"[N, D, H, W, C, K, T, R, S, stride, pad, epi]")
    return {"name": f"Convolution {what}, {nd}-D, channels-last, {dtext}, optional bias/residual/ReLU epilogue",
            "workload": work + "; " + EPI_TEXT,
            "contract": {"dtype": dtext + ("; the f32 units' TF32 tensor-core math is allowed by the tolerance (torch's cuDNN default)"
                                           if dt == "f32" else "; f32 or fp16 accumulation inside a side"),
                         "inputs": ins, "outputs": outs,
                         "oracle": f"torch.nn.functional.conv{'' if op == 'fprop' else '_transpose'}{nd}d and the epilogue in float64 on "
                                   f"the CPU (workloads_v2.fwd_ref64)",
                         "tolerance": FWD_TOL,
                         "size_range": {"shape": shape, "epi": epis, "spatial": "7 .. 224", "C, K": "1 .. 512",
                                        "filter": "1, 3 or 7", "stride": "1 or 2", "pad": "filter // 2"},
                         "import_rule": ("the module computes c with " + mod + " in the input dtype, then the epilogue in the output dtype"
                                         + ("; the fp16 c widened to f32 before the epilogue" if dt == "f16f32" else "")
                                         + "; exported at precision HIGHEST, so XLA uses no TF32 for f32"),
                         "expert": "CUTLASS unit-test kernel types (inputs/expert_wrappers/v2/cutlass_conv_units.json) and example "
                                   "programs (inputs/expert_wrappers/v2/cutlass_fwd_examples.cu)"}}


for (_op, _nd, _dt, _epis) in (("fprop", 2, "f16", [0]), ("fprop", 2, "f16f32", [0, 1]), ("fprop", 2, "f32", [0, 1, 2]),
                                ("fprop", 3, "f16f32", [0]), ("fprop", 3, "f32", [0, 2]),
                                ("deconv", 2, "f32", [0, 1, 2]), ("deconv", 2, "f16", [0])):
    CONTRACTS[f"v2d_{_op}{_nd}d_{_dt}"] = _fwd_contract(_op, _nd, _dt, _epis)

for _dt in ("f16", "f16f32"):
    dtext, otype = FWD_DT_TEXT[_dt]
    CONTRACTS[f"v2d_group2d_{_dt}"] = {
        "name": f"Grouped convolution forward, 2-D, channels-last, {dtext}",
        "workload": "y = conv2d(x, w, groups g): output channel k reads the input channels of its group k // (K/g); cross-correlation, "
                    "dilation 1, padding pad, stride stride",
        "contract": {"dtype": dtext + "; f32 accumulation", "inputs": {"x": "[N, H, W, C]", "w": "[K, R, S, C/g]"},
                     "outputs": {"y": f"[N, P, Q, K] {otype}"}, "oracle": "torch.nn.functional.conv2d(groups=g) in float64 on the CPU",
                     "tolerance": FWD_TOL,
                     "size_range": {"shape": "[N, H, W, C, K, R, S, stride, pad, groups]", "groups": "2 .. 8",
                                    "C/g, K/g": "16 .. 256", "filter": "3", "stride": "1 or 2", "pad": "1"},
                     "import_rule": "torch.nn.functional.conv2d(groups=g) on channels-first views in fp16"
                                    + ("; the fp16 result widened to f32" if _dt == "f16f32" else ""),
                     "expert": "CUTLASS group-conv unit tests (Single/MultipleGroupPerCTA) and example 42"}}
CONTRACTS["v2d_depthwise2d_f16"] = {
    "name": "Depthwise convolution forward, 2-D, channels-last, fp16",
    "workload": "y[n, p, q, c] = sum_{r,s} x[n, p*stride + r - pad, q*stride + s - pad, c] * w[c, r, s] (groups = C, one filter per channel)",
    "contract": {"dtype": "fp16 x, w and y; f32 or fp16 accumulation inside a side", "inputs": {"x": "[N, H, W, C]", "w": "[C, R, S, 1]"},
                 "outputs": {"y": "[N, P, Q, C] fp16"}, "oracle": "torch.nn.functional.conv2d(groups=C) in float64 on the CPU",
                 "tolerance": FWD_TOL,
                 "size_range": {"shape": "[N, H, W, C, R, S, stride, pad]", "C": "16 .. 512", "filter": "3", "stride": "1", "pad": "1"},
                 "import_rule": "torch.nn.functional.conv2d(groups=C) on channels-first views in fp16",
                 "expert": "CUTLASS example 46 (DepthwiseDirect2dConvFprop, 3x3 filter, stride and dilation 1)"}}
CONTRACTS["v2d_b2b2d_f16"] = {
    "name": "Two back-to-back convolutions (3x3 then 1x1, each with bias and ReLU), 2-D, channels-last, fp16",
    "workload": "h = relu(conv2d(x, w0, pad 1) + b0); y = relu(conv2d(h, w1) + b1); w0 [K0, 3, 3, C], w1 [K1, 1, 1, K0], stride 1",
    "contract": {"dtype": "fp16 x, w0, b0, w1, b1, h and y; f32 or fp16 accumulation inside a side",
                 "inputs": {"x": "[N, H, W, C]", "w0": "[K0, 3, 3, C]", "b0": "[K0]", "w1": "[K1, 1, 1, K0]", "b1": "[K1]"},
                 "outputs": {"y": "[N, H, W, K1] fp16"}, "oracle": "float64 of the formula on the CPU", "tolerance": FWD_TOL,
                 "size_range": {"shape": "[N, H, W, C, K0, K1]", "C = K0": "64", "K1": "128 or 256", "H = W": "14 .. 112"},
                 "import_rule": "the two torch convolutions in fp16, h rounded to fp16 between them, as the model writes it",
                 "expert": "CUTLASS example 13 (B2bImplicitGemmConvolution, register-file and shared-memory variants)"}}
for _nd in (2, 3):
    sp, fl = ("H, W", "R, S") if _nd == 2 else ("D, H, W", "T, R, S")
    CONTRACTS[f"v2d_ssr_fprop{_nd}d_f16"] = {
        "name": f"Convolution forward of a scaled, shifted and ReLU-activated input, {_nd}-D, channels-last, fp16 in, f32 out",
        "workload": f"a = relu(x * scale + shift) per input channel (the previous layer's normalization applied); y = conv{_nd}d(a, w)",
        "contract": {"dtype": "fp16 x, w, scale, shift and a; f32 result; f32 accumulation",
                     "inputs": {"x": f"[N, {sp}, C]", "w": f"[K, {fl}, C]", "scale": "[C]", "shift": "[C]"},
                     "outputs": {"y": "the output [N, out..., K] f32"}, "oracle": "float64 of the formula on the CPU", "tolerance": FWD_TOL,
                     "size_range": {"shape": "[N, H, W, C, K, R, S, stride, pad]" if _nd == 2 else "[N, D, H, W, C, K, T, R, S, stride, pad]",
                                    "C, K": "16 .. 256", "filter": "3", "stride": "1", "pad": "1"},
                     "import_rule": "a in fp16 as torch computes it, the convolution in fp16, its result widened to f32",
                     "expert": "CUTLASS example 25 (ImplicitGemmConvolutionFusion: scale+bias+relu of A in the mainloop)"}}
CONTRACTS["v2c_ssr_wgrad2d_f16"] = {
    "name": "Weight gradient of a convolution whose input is scaled, shifted and ReLU-activated, 2-D, channels-last, fp16 in, f32 out",
    "workload": "a = relu(x * scale + shift) per channel; dw = the weight gradient of y = conv2d(a, w) for the output gradient dy",
    "contract": {"dtype": "fp16 dy, x, scale, shift and a; f32 result; f32 accumulation",
                 "inputs": {"dy": "[N, P, Q, K]", "x": "[N, H, W, C]", "scale": "[C]", "shift": "[C]"},
                 "outputs": {"dw": "[K, R, S, C] f32"}, "oracle": "torch.nn.grad.conv2d_weight of the float64 a, on the CPU", "tolerance": FWD_TOL,
                 "size_range": {"shape": "[N, H, W, C, K, R, S, stride, pad]", "C, K": "16 .. 256", "filter": "3", "stride": "1", "pad": "1"},
                 "import_rule": "a in fp16 as torch computes it, then the r02 weight-gradient composition (conv of x as batch with dy), "
                                "its fp16 result widened to f32",
                 "expert": "CUTLASS example 26 (ImplicitGemmConvolutionFusion: scale+bias+relu of B in the mainloop)"}}

# ---- batch B3: every unit and its training workload. Sizes of a ResNet-style network (batch 32 at 56x56 or 28x28, 3x3 and 1x1
# filters; f32 SIMT units batch 16 or smaller; 3-D: batch 2-4, 8-16 frames at 28x28); each workload matches its unit's purpose:
# few/fixed-channel kernels get a 224x224 stem with C = their channel count, alignN kernels input channel counts C that are
# multiples of N but not of 8 and output channel counts K that are multiples of 8 (their epilogues store 8 elements per access,
# as their tests' problems: C 12 and 28, K 8; corrected 2026-11-29 before the intake, after the smoke test showed the kernels
# refusing K 60 and 62), unity-stride kernels stride 1, group kernels the per-group sizes their tests use (single group per CTA: K/g a
# multiple of the tile N; multiple groups per CTA: the tile N a multiple of K/g), example programs a size of their use.
F16, F1632, F32 = "v2d_fprop2d_f16", "v2d_fprop2d_f16f32", "v2d_fprop2d_f32"
B3 = {
    "K0282": [(F16, [32, 56, 56, 60, 128, 3, 3, 1, 1, 0], ["normal", "scaled"], "E_K0282")],
    "K0283": [(F16, [32, 28, 28, 62, 128, 3, 3, 1, 1, 0], ["normal"], "E_K0283")],
    "K0284": [(F16, [32, 28, 28, 58, 120, 3, 3, 2, 1, 0], ["normal"], "E_K0284")],
    "K0285": [(F16, [32, 56, 56, 64, 64, 3, 3, 1, 1, 0], ["normal"], "E_K0285")],
    "K0286": [(F16, [32, 28, 28, 128, 128, 3, 3, 1, 1, 0], ["normal"], "E_K0286")],
    "K0753": [(F16, [32, 56, 56, 256, 64, 1, 1, 1, 0, 0], ["normal", "scaled"], "E_K0753")],
    "K0744": [(F16, [32, 224, 224, 1, 64, 7, 7, 2, 3, 0], ["normal"], "E_K0744")],
    "K0739": [(F16, [32, 224, 224, 4, 64, 7, 7, 2, 3, 0], ["normal"], "E_K0739")],
    "K0748": [(F16, [32, 224, 224, 8, 64, 7, 7, 2, 3, 0], ["normal"], "E_K0748")],
    "K0757": [(F16, [32, 224, 224, 2, 64, 7, 7, 2, 3, 0], ["normal"], "E_K0757")],
    "K0755": [(F16, [16, 224, 224, 4, 64, 7, 7, 2, 3, 0], ["normal"], "E_K0755")],
    "K0746": [(F16, [16, 224, 224, 8, 64, 7, 7, 2, 3, 0], ["normal"], "E_K0746")],
    "K0754": [(F1632, [32, 56, 56, 64, 128, 3, 3, 1, 1, 0], ["normal", "scaled"], "E_K0754")],
    "K0289": [(F1632, [32, 28, 28, 256, 256, 3, 3, 1, 1, 0], ["normal"], "E_cutlass16")],
    "K0958": [(F1632, [32, 56, 56, 64, 64, 3, 3, 1, 1, 1], ["normal", "scaled"], "E_cutlass17")],
    "K0741": [(F32, [16, 56, 56, 62, 120, 3, 3, 1, 1, 0], ["normal"], "E_K0741")],
    "K0751": [(F32, [16, 56, 56, 64, 64, 3, 3, 1, 1, 0], ["normal", "scaled"], "E_K0751")],
    "K0752": [(F32, [16, 28, 28, 64, 64, 3, 3, 1, 1, 0], ["normal"], "E_K0752")],
    "K0891": [(F32, [16, 56, 56, 64, 128, 3, 3, 2, 1, 0], ["normal"], "E_cutlass28")],
    "K0742": [(F32, [16, 28, 28, 64, 64, 3, 3, 1, 1, 1], ["normal"], "E_K0742")],
    "K0743": [(F32, [16, 28, 28, 64, 64, 3, 3, 1, 1, 2], ["normal", "scaled"], "E_K0743")],
    "K0269": [("v2d_fprop3d_f16f32", [4, 16, 28, 28, 64, 64, 3, 3, 3, 1, 1, 0], ["normal", "scaled"], "E_K0269")],
    "K0271": [("v2d_fprop3d_f32", [2, 8, 28, 28, 32, 64, 3, 3, 3, 1, 1, 0], ["normal"], "E_K0271")],
    "K0275": [("v2d_fprop3d_f32", [4, 16, 28, 28, 64, 64, 3, 3, 3, 1, 1, 0], ["normal", "scaled"], "E_K0275")],
    "K0274": [("v2d_fprop3d_f32", [2, 8, 28, 28, 32, 32, 3, 3, 3, 1, 1, 2], ["normal"], "E_K0274")],
    "K0915": [("v2d_deconv2d_f32", [16, 56, 56, 64, 64, 3, 3, 1, 1, 0], ["normal", "scaled"], "E_K0915")],
    "K0912": [("v2d_deconv2d_f32", [16, 28, 28, 64, 128, 3, 3, 1, 1, 1], ["normal"], "E_K0912")],
    "K0909": [("v2d_deconv2d_f32", [16, 56, 56, 32, 64, 3, 3, 1, 1, 2], ["normal"], "E_K0909")],   # StrideSupport::kUnity
    "K0890": [("v2d_deconv2d_f16", [32, 56, 56, 64, 128, 3, 3, 2, 1, 0], ["normal", "scaled"], "E_cutlass34")],
    "K0874": [("v2d_group2d_f16", [32, 28, 28, 256, 256, 3, 3, 1, 1, 2], ["normal", "scaled"], "E_K0874")],
    "K0877": [("v2d_group2d_f16", [32, 28, 28, 256, 512, 3, 3, 1, 1, 2], ["normal"], "E_K0877")],
    "K0879": [("v2d_group2d_f16", [32, 56, 56, 256, 256, 3, 3, 2, 1, 2], ["normal"], "E_K0879")],
    "K0880": [("v2d_group2d_f16", [32, 56, 56, 128, 128, 3, 3, 1, 1, 2], ["normal"], "E_K0880")],
    "K0881": [("v2d_group2d_f16", [32, 28, 28, 256, 256, 3, 3, 1, 1, 4], ["normal"], "E_K0881")],
    "K0875": [("v2d_group2d_f16", [32, 56, 56, 128, 128, 3, 3, 1, 1, 4], ["normal", "scaled"], "E_K0875")],
    "K0878": [("v2d_group2d_f16", [32, 28, 28, 256, 256, 3, 3, 1, 1, 8], ["normal"], "E_K0878")],
    "K0882": [("v2d_group2d_f16", [32, 56, 56, 128, 128, 3, 3, 1, 1, 8], ["normal"], "E_K0882")],
    "K0300": [("v2d_group2d_f16f32", [32, 56, 56, 128, 128, 3, 3, 1, 1, 2], ["normal", "scaled"], "E_cutlass42")],
    "K0299": [("v2d_depthwise2d_f16", [32, 112, 112, 64, 3, 3, 1, 1], ["normal", "scaled"], "E_cutlass46")],
    "K0607": [("v2d_b2b2d_f16", [32, 56, 56, 64, 64, 128], ["normal", "scaled"], "E_cutlass13_rf")],
    "K0610": [("v2d_b2b2d_f16", [32, 56, 56, 64, 64, 256], ["normal"], "E_cutlass13_shmem")],
    "K0431": [("v2d_ssr_fprop2d_f16", [32, 56, 56, 64, 64, 3, 3, 1, 1], ["normal", "scaled"], "E_cutlass25")],
    "K0432": [("v2d_ssr_fprop3d_f16", [4, 16, 28, 28, 32, 32, 3, 3, 3, 1, 1], ["normal", "scaled"], "E_cutlass25_3d")],
    "K0174": [("v2c_ssr_wgrad2d_f16", [32, 56, 56, 64, 64, 3, 3, 1, 1], ["normal", "scaled"], "E_cutlass26")],
}
# ---- batch B4 (round r04): dense GEMM (written 2026-11-30, at r04's intake), from the units' CUTLASS sources (pinned tree e13f5cd:
# test/unit/gemm/device, examples 14, 18, 19, 23, 24, 27, 47 and cute/tutorial/sgemm_sm80.cu; read only). The operand layouts the
# units use are shape flags: ta 1 = A stored [M, K] (CUTLASS RowMajor, "t"), 0 = stored [K, M] (ColumnMajor, "n"); tb 1 = B stored
# [K, N] ("t"), 0 = stored [N, K] ("n"); tc 1 = D stored [M, N], 0 = stored [N, M]. alpha 1 and beta 0: no C operand is read.
GEMM_TOL = {"rule": "library-style",
            "check": "max |out - ref64| <= 2 * max |torch_same_dtype - ref64| + 1e-5 per output, all finite; torch_same_dtype = the "
                     "module's composition run by torch's own kernels (cuBLAS; no TF32 for f32, torch's default) on the GPU at case "
                     "creation; an expert that accumulates in fp16 or computes f32 in TF32 can exceed it, which the pairing records"}
F32_TOL = {"rule": "relative Frobenius",
           "check": "||out - ref64||_F <= 1e-4 ||ref64||_F per output, all finite: the f32 GEMM rule of the v1 contract "
                    "families fam04/fam05 (tools/harness/workloads.py rel_frob_rule); full-f32 and 3xTF32 kernels pass it in any "
                    "summation order, TF32 math does not (relative error about 2^-11)"}
INT_TOL = {"rule": "exact", "check": "every element equal to the oracle's (integer results; an fp16 result is the oracle's exact integer "
                                     "rounded once to fp16)"}
GEMM_DT_TEXT = {"f16": ("fp16 A and B; fp16 D", "fp16"), "f16f32": ("fp16 A and B; f32 D", "f32"),
                "bf16": ("bf16 A and B; bf16 D", "bf16"), "bf16f32": ("bf16 A and B; f32 D", "f32"),
                "f32": ("f32 A, B and D", "f32"), "f64": ("f64 A, B and D", "f64")}
GEMM_LAYOUT_IN = {"a": "[M, K] if ta else [K, M] (A transposed)", "b": "[K, N] if tb else [N, K] (B transposed)"}
GEMM_SIZE = {"shape": "[M, N, K, ta, tb, tc]", "M": "16 .. 8192", "N": "16 .. 16384", "K": "16 .. 16384",
             "layouts": "the (ta, tb, tc) of the family's units"}
GEMM_EXPERT = ("CUTLASS unit-test kernel types (inputs/expert_wrappers/v2/cutlass_gemm_units.json) and example programs "
               "(inputs/expert_wrappers/v2/cutlass<NN>_*.cu, cute_sgemm_sm80.cu)")


def _gemm_contract(dt):
    dtext, otype = GEMM_DT_TEXT[dt]
    widen = dt in ("f16f32", "bf16f32")
    size = dict(GEMM_SIZE, **({"M, N, K": "16 .. 4096"} if dt == "f64" else {}))
    return {"name": f"Dense GEMM, {dtext}, operand layouts as shape flags",
            "workload": "D = A @ B for the logical operands A [M, K] and B [K, N], stored as the flags say; no C operand",
            "contract": {"dtype": dtext + ("; the f32 units' TF32 tensor-core math is outside the tolerance (torch's cuBLAS default is "
                                           "full f32)" if dt == "f32" else "; f32 or fp16 accumulation inside a side"),
                         "inputs": dict(GEMM_LAYOUT_IN), "outputs": {"d": f"[M, N] if tc else [N, M] {otype}"},
                         "oracle": "torch.matmul in float64 on the CPU (workloads_v2.gemm_ref64)",
                         "tolerance": F32_TOL if dt == "f32" else GEMM_TOL,
                         "size_range": size,
                         "import_rule": ("torch.matmul in the input dtype on the views the flags give (a.t() for ta 0, b.t() for tb 0), "
                                         "the result transposed for tc 0" + ("; the 16-bit result widened to f32" if widen else "")
                                         + "; exported at precision HIGHEST, so XLA uses no TF32 for f32"),
                         "expert": GEMM_EXPERT}}


for _dt in ("f16", "f16f32", "bf16", "bf16f32", "f32", "f64"):
    CONTRACTS[f"v2e_gemm_{_dt}"] = _gemm_contract(_dt)
_INT_IMPORT = ("the module upcasts A and B to int32 and multiplies (torchax has no lowering for torch._int_mm, and an int8 "
               "torch.matmul exports as a dot with an int8 result that wraps around), so XLA receives dot(convert(s8), convert(s8))")
CONTRACTS["v2e_gemm_s8s32"] = {
    "name": "Integer GEMM, s8 A and B, s32 D, operand layouts as shape flags",
    "workload": "D = A @ B in exact integer arithmetic (s32 accumulation; no overflow at the contract's sizes and input range)",
    "contract": {"dtype": "s8 A and B (uniform integers in [-128, 127]); s32 D", "inputs": dict(GEMM_LAYOUT_IN),
                 "outputs": {"d": "[M, N] if tc else [N, M] s32"}, "oracle": "torch.matmul in float64 on the CPU (exact integers)",
                 "tolerance": INT_TOL, "size_range": dict(GEMM_SIZE, **{"M, N": "32 .. 8192", "K": "256 .. 16384"}),
                 "import_rule": _INT_IMPORT, "expert": GEMM_EXPERT}}
CONTRACTS["v2e_gemm_s8f16"] = {
    "name": "Integer GEMM, s8 A and B, fp16 D, operand layouts as shape flags",
    "workload": "D = fp16(A @ B): the exact integer product rounded once to fp16 (the units' LinearCombination with alpha 1, beta 0)",
    "contract": {"dtype": "s8 A and B (uniform integers in [-8, 7], so that |D| stays far below fp16's 65504 at K <= 16384); fp16 D",
                 "inputs": dict(GEMM_LAYOUT_IN), "outputs": {"d": "[M, N] if tc else [N, M] fp16"},
                 "oracle": "torch.matmul in float64 on the CPU, rounded to fp16", "tolerance": INT_TOL,
                 "size_range": dict(GEMM_SIZE, **{"M, N": "32 .. 8192", "K": "256 .. 16384"}),
                 "import_rule": _INT_IMPORT + "; then a conversion to fp16", "expert": GEMM_EXPERT}}
CONTRACTS["v2e_gemm_s8"] = {
    "name": "Integer GEMM with a requantizing epilogue, s8 A, B and D, operand layouts as shape flags",
    "workload": "D = clamp(round_half_even(float(A @ B) * 2^-s), -128, 127) as s8: the units' LinearCombinationClamp with alpha 2^-s, "
                "beta 0 (a power of two, so that alpha * acc is exact in f32 and every side rounds the same value)",
    "contract": {"dtype": "s8 A and B (uniform integers in [-128, 127]); s8 D", "inputs": dict(GEMM_LAYOUT_IN),
                 "outputs": {"d": "[M, N] if tc else [N, M] s8"}, "oracle": "the formula in float64 on the CPU (exact)",
                 "tolerance": INT_TOL,
                 "size_range": dict(GEMM_SIZE, **{"shape": "[M, N, K, ta, tb, tc, s]", "M, N": "32 .. 8192 (multiples of 32)",
                                                  "K": "256 .. 16384", "s": "round(log2(sqrt(K) * 5461 / 24)): about 24 / 127 of the "
                                                                              "range is the result's standard deviation"}),
                 "import_rule": _INT_IMPORT + "; then the scale, torch.round, torch.clamp and a conversion to int8",
                 "expert": GEMM_EXPERT}}
for _dt in ("f16", "f32", "f64"):
    dtext, otype = {"f16": ("fp16 A, B and D", "fp16"), "f32": ("f32 A, B and D", "f32"), "f64": ("f64 A, B and D", "f64")}[_dt]
    CONTRACTS[f"v2e_grouped_{_dt}"] = {
        "name": f"Grouped GEMM: G independent problems with their own row counts and shared N and K, {dtext}",
        "workload": "D_i = A_i @ B_i for i = 0 .. G-1; m_i = 8 * ceil(Mmax * (i + 1) / (8 G)) (a ramp of row counts, as the tokens "
                    "routed to the experts of a mixture-of-experts layer); A_i are packed along M, B_i stacked",
        "contract": {"dtype": dtext + "; f32 accumulation for fp16", "inputs": {
                         "a": "[sum m_i, K] if ta else [K, sum m_i] (A_i = rows, or columns, off_i .. off_i + m_i)",
                         "b": "[G, K, N] if tb else [G, N, K]"},
                     "outputs": {"d": f"[sum m_i, N] if tc else [N, sum m_i] {otype}"},
                     "oracle": "torch.matmul per group in float64 on the CPU", "tolerance": F32_TOL if _dt == "f32" else GEMM_TOL,
                     "size_range": {"shape": "[G, Mmax, N, K, ta, tb, tc]", "G": "2 .. 32", "Mmax": "64 .. 4096",
                                    "N, K": "64 .. 8192", "layouts": "the (ta, tb, tc) of the family's units"},
                     "import_rule": "one torch.matmul per group on slices of a, concatenated along M (torch.cat)",
                     "expert": GEMM_EXPERT}}
CONTRACTS["v2e_gemm_bias_gelu_f16"] = {
    "name": "GEMM with a bias and GELU epilogue that also stores the pre-activation, fp16",
    "workload": "t = A @ B + bias (bias [N], one per column of D); z = gelu_tanh(t) = 0.5 t (1 + tanh(sqrt(2/pi) (t + 0.044715 t^3))) "
                "(CUTLASS's GELU_taylor, torch's approximate='tanh'); both stored, as a training forward pass keeps t for the backward",
    "contract": {"dtype": "fp16 A, B, bias, t and z; f32 accumulation", "inputs": dict(GEMM_LAYOUT_IN, bias="[N]"),
                 "outputs": {"z": "[M, N] if tc else [N, M] fp16", "t": "as z"},
                 "oracle": "the formula in float64 on the CPU", "tolerance": GEMM_TOL, "size_range": dict(GEMM_SIZE),
                 "import_rule": "torch.matmul in fp16, + bias in fp16, torch.nn.functional.gelu(approximate='tanh') in fp16",
                 "expert": "CUTLASS GemmWithBroadcast unit test (LinearCombinationBiasElementwise with GELU_taylor)"}}
CONTRACTS["v2e_gemm_kreduce_bf16"] = {
    "name": "GEMM fused with the K-reduction of its A operand, bf16",
    "workload": "D = A @ B and r[m] = sum_k A[m, k] (CUTLASS example 23, ReduceKForA: the row sums of A computed from the tiles the "
                "GEMM loads)",
    "contract": {"dtype": "bf16 A, B, D and r; f32 accumulation", "inputs": dict(GEMM_LAYOUT_IN),
                 "outputs": {"d": "[M, N] if tc else [N, M] bf16", "r": "[M] bf16"},
                 "oracle": "the formula in float64 on the CPU", "tolerance": GEMM_TOL, "size_range": dict(GEMM_SIZE),
                 "import_rule": "torch.matmul in bf16 and a.sum over K in bf16 (torch accumulates the sum in f32)",
                 "expert": "CUTLASS example 23 (GemmWithKReduction)"}}
CONTRACTS["v2e_gemm_bias_res2_f16"] = {
    "name": "GEMM with a bias and two residual additions in the epilogue, fp16",
    "workload": "D = ((A @ B + bias) + c1) + c2, bias [N] (one per column), c1 and c2 of D's shape and layout (CUTLASS example 47's "
                "epilogue-visitor tree: row broadcast, two auxiliary loads, three additions)",
    "contract": {"dtype": "fp16 A, B, bias, c1, c2 and D; fp16 or f32 accumulation inside a side (the example accumulates in fp16)",
                 "inputs": dict(GEMM_LAYOUT_IN, bias="[N]", c1="D's shape", c2="D's shape"),
                 "outputs": {"d": "[M, N] if tc else [N, M] fp16"}, "oracle": "the formula in float64 on the CPU",
                 "tolerance": GEMM_TOL, "size_range": dict(GEMM_SIZE),
                 "import_rule": "torch.matmul in fp16, then the three additions in fp16, left to right",
                 "expert": "CUTLASS example 47 (stream-K GEMM with an epilogue-visitor tree)"}}

# ---- batch B4: every unit and its training workload. Sizes of current models (hidden 1024-5120, FFN 4096-11008, 2k-8k tokens a
# step for prefill and training, 32-128 rows for decode) chosen by each unit's purpose: wide-N or tall-M tiles (32x256, 256x16)
# get the skinny problems they are built for, sliced-K and small-tile kernels small outputs with a long K, deep pipelines
# (6-10 stages) a long K, large tiles large problems; example programs their own default size. Layout flags are the unit's own.
# The 4 int4 units have no workload: torch has no 4-bit integer dtype, so the frontend cannot state s4 operands.
G16, G1632, GB16, GB1632, G32, G64 = (f"v2e_gemm_{d}" for d in ("f16", "f16f32", "bf16", "bf16f32", "f32", "f64"))
B4 = {
    # fp16 -> fp16, f32 accumulation
    "K0113": [(G16, [32, 11008, 4096, 1, 0, 1], ["normal"], "E_K0113")],          # 32x256 tile: decode rows
    "K0125": [(G16, [64, 4096, 4096, 1, 0, 1], ["normal"], "E_K0125")],
    "K0133": [(G16, [128, 8192, 2048, 0, 1, 1], ["normal"], "E_K0133")],
    "K0138": [(G16, [8192, 16, 4096, 1, 0, 1], ["normal"], "E_K0138")],           # 256x16 tile: a 16-wide output (router)
    # fp16 -> fp16, fp16 accumulation
    "K0116": [(G16, [2048, 8192, 1024, 0, 1, 1], ["normal"], "E_K0116")],
    "K0119": [(G16, [512, 512, 8192, 0, 1, 1], ["normal"], "E_K0119")],           # sliced K: small output, long K
    "K0129": [(G16, [1024, 11008, 4096, 1, 0, 1], ["normal"], "E_K0129")],
    "K0132": [(G16, [2048, 2048, 2048, 0, 1, 1], ["normal"], "E_K0132")],
    "K0139": [(G16, [4096, 8192, 4096, 1, 0, 1], ["normal", "scaled"], "E_K0139")],
    "K0466": [(G16, [2048, 2048, 2048, 1, 1, 1], ["normal", "scaled"], "E_cutlass47_streamk")],
    # the tutorial's default size; its fp16 path exists for TN only (gemm_nt for half_t asserts "Not implemented"; main's
    # default is NT), so the workload takes the TN layouts of its tensor-core kernel: A [M, K], B stored [N, K], C column-major
    "K0108": [(G16, [5120, 5120, 4096, 1, 0, 0], ["normal"], "E_cute_sgemm_sm80")],
    # fp16 -> f32
    "K0111": [(G1632, [4096, 4096, 4096, 1, 0, 1], ["normal", "scaled"], "E_K0111")],
    "K0114": [(G1632, [2048, 4096, 4096, 1, 0, 1], ["normal"], "E_K0114")],
    "K0118": [(G1632, [8192, 1024, 4096, 1, 0, 1], ["normal"], "E_K0118")],
    "K0124": [(G1632, [4096, 2048, 2048, 1, 1, 0], ["normal"], "E_K0124")],
    "K0128": [(G1632, [1024, 1024, 4096, 1, 0, 1], ["normal"], "E_K0128")],
    # bf16
    "K0130": [(GB16, [1024, 2048, 8192, 1, 1, 1], ["normal"], "E_K0130")],        # 10 stages: a long K
    "K0135": [(GB16, [4096, 4096, 4096, 1, 1, 1], ["normal", "scaled"], "E_K0135")],
    "K0120": [(GB1632, [2048, 4096, 2048, 0, 0, 1], ["normal", "scaled"], "E_K0120")],
    # f32 (HIGHEST): SIMT, TF32 and 3xTF32 kernels
    "K0436": [(G32, [2048, 2048, 2048, 0, 0, 1], ["normal"], "E_K0436")],
    "K0440": [(G32, [256, 512, 1024, 1, 0, 1], ["normal"], "E_K0440")],
    "K0447": [(G32, [1024, 1024, 1024, 0, 0, 0], ["normal"], "E_K0447")],
    "K0449": [(G32, [2048, 4096, 1024, 1, 0, 1], ["normal", "scaled"], "E_K0449")],
    "K0451": [(G32, [1024, 1024, 1024, 0, 1, 1], ["normal"], "E_K0451")],
    "K0536": [(G32, [1024, 1024, 2048, 1, 0, 1], ["normal"], "E_K0536")],
    "K0541": [(G32, [2048, 2048, 2048, 1, 0, 1], ["normal"], "E_K0541")],
    "K0542": [(G32, [4096, 4096, 2048, 0, 0, 1], ["normal"], "E_K0542")],
    "K0544": [(G32, [1024, 1024, 4096, 0, 1, 1], ["normal"], "E_K0544")],
    "K0535": [(G32, [5120, 4096, 4096, 1, 0, 1], ["normal"], "E_cutlass14_tf32")],
    "K0810": [(G32, [3456, 4096, 4096, 1, 0, 1], ["normal", "scaled"], "E_cutlass27_3xtf32")],
    # f64
    "K0779": [(G64, [1024, 1024, 1024, 0, 1, 1], ["normal", "scaled"], "E_K0779")],
    "K0809": [(G64, [1024, 512, 1024, 0, 1, 1], ["normal"], "E_cutlass18_affine2")],
    "K0768": [(G64, [27, 31, 17, 1, 0, 1], ["normal"], "E_cutlass19_canonical")],     # the example's fixed warp-level problem
    # integer (s8)
    "K0828": [("v2e_gemm_s8s32", [4096, 4096, 4096, 1, 0, 0], ["normal"], "E_K0828")],
    "K0468": [("v2e_gemm_s8f16", [2048, 4096, 4096, 1, 0, 1], ["normal"], "E_K0468")],
    "K0812": [("v2e_gemm_s8", [32, 8192, 4096, 1, 0, 1, 14], ["normal"], "E_K0812")],
    "K0816": [("v2e_gemm_s8", [512, 512, 8192, 1, 0, 1, 14], ["normal"], "E_K0816")],
    "K0837": [("v2e_gemm_s8", [4096, 4096, 4096, 1, 0, 1, 14], ["normal"], "E_K0837")],   # interleaved-32 kernel (reordered in setup)
    # grouped
    "K0115": [("v2e_grouped_f16", [8, 1024, 4096, 4096, 1, 0, 1], ["normal", "scaled"], "E_K0115")],
    "K0465": [("v2e_grouped_f16", [15, 2048, 1024, 1024, 0, 0, 0], ["normal"], "E_cutlass24_grouped")],
    "K0442": [("v2e_grouped_f32", [8, 512, 1024, 1024, 1, 1, 0], ["normal"], "E_K0442")],
    "K0448": [("v2e_grouped_f32", [16, 1024, 512, 512, 1, 1, 0], ["normal", "scaled"], "E_K0448")],
    "K0773": [("v2e_grouped_f64", [8, 512, 512, 512, 1, 1, 0], ["normal", "scaled"], "E_K0773")],
    # epilogue and operand fusions
    "K0112": [("v2e_gemm_bias_gelu_f16", [4096, 4096, 1024, 1, 1, 1], ["normal", "scaled"], "E_K0112")],
    "K0173": [("v2e_gemm_kreduce_bf16", [1024, 1024, 1024, 0, 1, 0], ["normal", "scaled"], "E_cutlass23_kreduce")],
    "K0467": [("v2e_gemm_bias_res2_f16", [2048, 2048, 2048, 1, 1, 1], ["normal", "scaled"], "E_cutlass47_res2")],
}
# ---- batch B5 (round r05): beyond dense GEMM (written 2026-12-01, at r05's intake), from the units' CUTLASS sources (pinned tree
# e13f5cd: test/unit/gemm/device, examples 13, 15, 29, 31, 32, 33, 43 and 59; read only). Layout flags as batch B4.
B5_EXPERT = ("CUTLASS unit-test kernel types (inputs/expert_wrappers/v2/cutlass_b5_units.json) and example programs "
             "(inputs/expert_wrappers/v2/cutlass<NN>_*.cu)")
_MIXED_TEXT = {"bf16": ("bf16 and an 8-bit integer operand; bf16 D; f32 accumulation", "bf16"),
               "bf16f32": ("bf16 and an 8-bit integer operand; f32 D; f32 accumulation", "f32"),
               "f16": ("fp16 and an 8-bit integer operand; fp16 D; f32 or fp16 accumulation inside a side (the units accumulate in "
                       "fp16, which the tolerance may not admit)", "fp16")}
for _dt, (_txt, _ot) in _MIXED_TEXT.items():
    CONTRACTS[f"v2f_mixed_{_dt}"] = {
        "name": f"Mixed-input GEMM: {_txt.split(';')[0]}, operand layouts and the integer side as shape flags",
        "workload": "D = A @ B where one operand holds 8-bit integers (s8 or u8) and is converted exactly to the other's 16-bit "
                    "float type (CUTLASS's mixed-input upcast: weight-only quantized GEMMs without a scale)",
        "contract": {"dtype": _txt, "inputs": {"a": GEMM_LAYOUT_IN["a"] + "; integer if qa", "b": GEMM_LAYOUT_IN["b"] + "; integer if not qa"},
                     "outputs": {"d": f"[M, N] if tc else [N, M] {_ot}"}, "oracle": "torch.matmul in float64 on the CPU (exact operands)",
                     "tolerance": GEMM_TOL,
                     "size_range": dict(GEMM_SIZE, **{"shape": "[M, N, K, ta, tb, tc, qa, qs]", "qa": "1: A is the integer operand, 0: B",
                                                      "qs": "1: s8 (uniform in [-128, 127]), 0: u8 (uniform in [0, 255])"}),
                     "import_rule": "the integer operand .to(the float type), then torch.matmul in that type on the views the flags give"
                                    + ("; the result widened to f32" if _dt == "bf16f32" else "")
                                    + " (exported as convert + dot_general)",
                     "expert": B5_EXPERT}}
_SPARSE_TEXT = {"f16": ("fp16 A and B; fp16 D; f32 accumulation", "fp16", GEMM_TOL),
                "f16f32": ("fp16 A and B; f32 D; f32 accumulation", "f32", GEMM_TOL),
                "f32": ("f32 A, B and D (the unit computes in TF32, which the f32 rule does not admit)", "f32", F32_TOL),
                "s8s32": ("s8 A and B (uniform in [-128, 127]), s32 C and D; D = A @ B + C", "s32", INT_TOL)}
for _dt, (_txt, _ot, _tol) in _SPARSE_TEXT.items():
    _ins = dict(GEMM_LAYOUT_IN)
    _ins["a"] += "; structured sparse along K, passed dense"
    if _dt == "s8s32":
        _ins["c"] = "D's stored shape, s32 (uniform in [-2^20, 2^20))"
    CONTRACTS[f"v2f_sparse_{_dt}"] = {
        "name": f"Structured-sparse GEMM (the A100's sparse tensor-core pattern), {_txt.split(';')[0]}, operand layouts as shape flags",
        "workload": ("D = A @ B" + (" + C" if _dt == "s8s32" else "") + " where A has the A100 sparse tensor cores' structured "
                     "sparsity along K: in every row, " + ("each pair of consecutive K elements holds at most 1 nonzero (32-bit types)"
                                                          if _dt == "f32" else "each group of 4 consecutive K elements holds at most "
                                                          "2 nonzeros (16- and 8-bit types)") + "; positions uniform per group. A is "
                     "passed dense (the frontend has no sparse operand); a sparse side compresses it in its setup, untimed, as a "
                     "pruned weight is compressed once"),
        "contract": {"dtype": _txt, "inputs": _ins, "outputs": {"d": f"[M, N] if tc else [N, M] {_ot}"},
                     "oracle": "the formula in float64 on the CPU", "tolerance": _tol,
                     "size_range": dict(GEMM_SIZE, **{"M, N": "16 .. 16384 (multiples of 32)", "K": "256 .. 16384 (multiples of 128)"}),
                     "import_rule": ("torch.matmul on the dense operands as the flags give them" + (
                         " after an upcast to int32, + c" if _dt == "s8s32" else "") + ("; the fp16 result widened to f32"
                                                                                       if _dt == "f16f32" else "")),
                     "expert": B5_EXPERT}}
CONTRACTS["v2f_ell_f16"] = {
    "name": "Block-sparse GEMM (blocked ELL), fp16",
    "workload": "D = A @ B where A [M, K] is block sparse: each of its M / block row blocks holds ell_cols / block nonzero block x block "
                "blocks at distinct block columns (uniform), every other element 0; A passed dense, a blocked-ELL side packs it "
                "(values and block-column indices) in its setup, untimed",
    "contract": {"dtype": "fp16 A, B and D; f32 accumulation",
                 "inputs": dict(GEMM_LAYOUT_IN, a=GEMM_LAYOUT_IN["a"] + "; block sparse, passed dense"),
                 "outputs": {"d": "[M, N] if tc else [N, M] fp16"}, "oracle": "torch.matmul in float64 on the CPU", "tolerance": GEMM_TOL,
                 "size_range": dict(GEMM_SIZE, **{"shape": "[M, N, K, ta, tb, tc, ell_cols, block]", "block": "16 or 32", "M, N, K": "multiples of 128",
                                                  "ell_cols": "a multiple of block, 1/8 .. 1/2 of K"}),
                 "import_rule": "torch.matmul in fp16 on the dense operands", "expert": B5_EXPERT}}
for _dt, _txt in (("c64", "complex64 (f32 parts)"), ("c128", "complex128 (f64 parts)")):
    CONTRACTS[f"v2f_cgemm_{_dt}"] = {
        "name": f"Complex GEMM, {_txt}, operand layouts and conjugation as shape flags",
        "workload": "D = op(A) @ op(B), op the complex conjugate where the flag ca (for A) or cb (for B) is 1",
        "contract": {"dtype": f"{_txt} A, B and D" + ("; the TF32 unit's math is outside the tolerance" if _dt == "c64" else ""),
                     "inputs": dict(GEMM_LAYOUT_IN), "outputs": {"d": f"[M, N] if tc else [N, M] {_dt}"},
                     "oracle": "torch.matmul in complex128 on the CPU",
                     "tolerance": dict(F32_TOL if _dt == "c64" else GEMM_TOL, applied_to="the real and imaginary parts (torch.view_as_real)"),
                     "size_range": dict(GEMM_SIZE, **{"shape": "[M, N, K, ta, tb, tc, ca, cb]", "M, N, K": "16 .. 8192" if _dt == "c64" else "16 .. 4096"}),
                     "import_rule": "torch.conj where flagged and torch.matmul on complex tensors (exported as a complex dot_general; "
                                    "precision HIGHEST)", "expert": B5_EXPERT}}
CONTRACTS["v2f_cgemm_planar_f16"] = {
    "name": "Planar complex GEMM, fp16 real and imaginary planes, operand layouts and conjugation as shape flags",
    "workload": "D = op(A) @ op(B) on complex matrices stored as separate fp16 real and imaginary planes (CUTLASS's planar complex), "
                "op the conjugate where ca / cb is 1",
    "contract": {"dtype": "fp16 planes; f32 accumulation inside a side",
                 "inputs": {"ar, ai": GEMM_LAYOUT_IN["a"], "br, bi": GEMM_LAYOUT_IN["b"]},
                 "outputs": {"dr": "[M, N] if tc else [N, M] fp16", "di": "as dr"},
                 "oracle": "the formula in float64 on the CPU", "tolerance": GEMM_TOL,
                 "size_range": dict(GEMM_SIZE, **{"shape": "[M, N, K, ta, tb, tc, ca, cb]"}),
                 "import_rule": "four real fp16 GEMMs (Ar Br, Ai Bi, Ar Bi, Ai Br) combined in fp16 with the signs the conjugations give "
                                "(torchax has no 16-bit complex type)", "expert": B5_EXPERT}}
for _dt in ("f32", "f64"):
    _tol = F32_TOL if _dt == "f32" else GEMM_TOL
    _tf = "; the units that compute in TF32 are outside the f32 rule, 3xTF32 inside" if _dt == "f32" else ""
    CONTRACTS[f"v2f_syrk_{_dt}"] = {
        "name": f"Symmetric rank-k update (SYRK), {_dt}",
        "workload": "D = tri(A A^T) for A [N, K]: the fill triangle (lower or upper, diagonal included) of the symmetric product; the "
                    "other triangle of D is 0 (the units write the fill triangle only; their side zeroes the rest, untimed)",
        "contract": {"dtype": f"{_dt} A and D{_tf}", "inputs": {"a": "[N, K] if ta else [K, N]"},
                     "outputs": {"d": f"[N, N] (stored transposed if tc is 0) {_dt}"}, "oracle": "the formula in float64 on the CPU",
                     "tolerance": _tol, "size_range": {"shape": "[N, K, ta, tc, lower]", "N": "64 .. 8192", "K": "64 .. 8192"},
                     "import_rule": "torch.matmul(A, A.t()), torch.tril or torch.triu (exported as dot_general and iota/compare/select)",
                     "expert": B5_EXPERT}}
    if _dt == "f32":     # SYMM: f32 units only
      CONTRACTS[f"v2f_symm_{_dt}"] = {
          "name": f"Symmetric matrix multiply (SYMM), {_dt}",
          "workload": "D = sym(A) @ B (left) or B @ sym(A) (right), A square, only its fill triangle read: sym(A) = tri(A) + the "
                      "transpose of tri(A) without its diagonal; A's other triangle holds independent values, so a side that reads it "
                      "fails",
          "contract": {"dtype": f"{_dt} A, B and D{_tf}", "inputs": {"a": "[S, S], S = M (left) or N (right), stored transposed if ta is 0",
                                                                       "b": "[M, N] if tb else [N, M]"},
                       "outputs": {"d": f"[M, N] if tc else [N, M] {_dt}"}, "oracle": "the formula in float64 on the CPU",
                       "tolerance": _tol, "size_range": {"shape": "[M, N, left, lower, ta, tb, tc]", "M, N": "64 .. 8192"},
                       "import_rule": "torch.tril / triu, a transpose and an addition, then torch.matmul", "expert": B5_EXPERT}}
    CONTRACTS[f"v2f_trmm_{_dt}"] = {
        "name": f"Triangular matrix multiply (TRMM), {_dt}",
        "workload": "D = T @ B (left) or B @ T (right), T = tri(A) (lower or upper; unit 1: its diagonal taken as 1), A square with "
                    "independent values in its other triangle",
        "contract": {"dtype": f"{_dt} A, B and D{_tf}", "inputs": {"a": "[S, S], S = M (left) or N (right), stored transposed if ta is 0",
                                                                     "b": "[M, N] if tb else [N, M]"},
                     "outputs": {"d": f"[M, N] if tc else [N, M] {_dt}"}, "oracle": "the formula in float64 on the CPU",
                     "tolerance": _tol, "size_range": {"shape": "[M, N, left, lower, unit, ta, tb, tc]", "M, N": "64 .. 8192"},
                     "import_rule": "torch.tril / triu (and the unit diagonal), then torch.matmul", "expert": B5_EXPERT}}
CONTRACTS["v2f_b2b_gemm_f16"] = {
    "name": "Back-to-back GEMMs with bias and ReLU (a two-layer MLP), fp16",
    "workload": "h = relu(x @ w0^T + b0); y = relu(h @ w1^T + b1); h rounded to fp16 (a fused side keeps it on chip; the composition "
                "writes it)",
    "contract": {"dtype": "fp16 x, weights, biases, h and y; fp16 or f32 accumulation inside a side (the units accumulate in fp16)",
                 "inputs": {"x": "[M, K0]", "w0": "[N0, K0]", "b0": "[N0]", "w1": "[N1, N0]", "b1": "[N1]"},
                 "outputs": {"y": "[M, N1] fp16"}, "oracle": "the formula in float64 on the CPU", "tolerance": GEMM_TOL,
                 "size_range": {"shape": "[M, K0, N0, N1]", "M": "256 .. 131072", "K0": "64 .. 2048", "N0": "32 .. 256", "N1": "32 .. 512"},
                 "import_rule": "torch.nn.functional.linear and torch.relu in fp16", "expert": "CUTLASS example 13 (B2bGemm)"}}
CONTRACTS["v2f_b2b_grouped_f16"] = {
    "name": "Grouped back-to-back GEMMs (one two-layer MLP per group, as the experts of a mixture-of-experts layer), fp16",
    "workload": "G problems; problem i takes the m_i = 8 ceil(Mmax (i + 1) / (8 G)) rows of x at its offset and its own weights: "
                "y_i = relu(relu(x_i w0[i]^T + b0[i]) w1[i]^T + b1[i]), packed along M as x",
    "contract": {"dtype": "fp16; fp16 or f32 accumulation inside a side",
                 "inputs": {"x": "[sum m_i, K0]", "w0": "[G, N0, K0]", "b0": "[G, N0]", "w1": "[G, N1, N0]", "b1": "[G, N1]"},
                 "outputs": {"y": "[sum m_i, N1] fp16"}, "oracle": "the formula in float64 on the CPU", "tolerance": GEMM_TOL,
                 "size_range": {"shape": "[G, Mmax, K0, N0, N1]", "G": "2 .. 32", "Mmax": "64 .. 4096", "K0": "64 .. 2048",
                                "N0": "32 .. 256", "N1": "32 .. 512"},
                 "import_rule": "per group: the slices and the two-layer composition; torch.cat",
                 "expert": "CUTLASS example 13 (grouped B2bGemm)"}}
_RQ = ("h = sat8(rne(relu(2^-s0 acc0 + b0))), y = sat8(rne(relu(2^-s1 acc1 + b1))): acc0 and acc1 the exact s32 products, rne round "
       "half to even, sat8 the clamp to [-128, 127] (the units' requantizing ReLU epilogue with alpha 2^-s, a power of two, so that "
       "every f32 step is exact)")
CONTRACTS["v2f_b2b_gemm_s8"] = {
    "name": "Back-to-back integer GEMMs with requantizing ReLU epilogues, s8",
    "workload": "acc0 = x @ w0^T, acc1 = h @ w1^T; " + _RQ,
    "contract": {"dtype": "s8 x, w0, w1, b1 and y (uniform in [-128, 127]; biases in [-8, 7]); b0 f32 holding integers (the fused "
                          "kernel's built-in bias)",
                 "inputs": {"x": "[M, K0]", "w0": "[N0, K0]", "b0": "[N0] f32", "w1": "[N1, N0]", "b1": "[N1] s8"},
                 "outputs": {"y": "[M, N1] s8"}, "oracle": "the formula in float64 on the CPU (exact)", "tolerance": INT_TOL,
                 "size_range": {"shape": "[M, K0, N0, N1, s0, s1]", "M": "256 .. 131072 (multiples of 32)", "K0": "64 .. 1024",
                                "N0": "32 .. 256", "N1": "32 .. 512", "s0, s1": "about the result's standard deviation at 24"},
                 "import_rule": _INT_IMPORT + "; then the scale, + bias, torch.relu, torch.round, torch.clamp and int8, twice",
                 "expert": "CUTLASS example 13 (interleaved B2bGemm, int8)"}}
CONTRACTS["v2f_b2b2d_s8"] = {
    "name": "Back-to-back integer convolutions (3x3, then 1x1) with requantizing ReLU epilogues, s8, NHWC",
    "workload": "acc0 = conv3x3(x, w0, padding 1), acc1 = conv1x1(h, w1); " + _RQ,
    "contract": {"dtype": "s8 x, w0, w1, b1 and y (uniform in [-128, 127]; biases in [-8, 7]); b0 f32 holding integers",
                 "inputs": {"x": "[N, H, W, C]", "w0": "[K0, 3, 3, C]", "b0": "[K0] f32", "w1": "[K1, 1, 1, K0]", "b1": "[K1] s8"},
                 "outputs": {"y": "[N, H, W, K1] s8"}, "oracle": "the formula in float64 on the CPU (exact)", "tolerance": INT_TOL,
                 "size_range": {"shape": "[N, H, W, C, K0, K1, s0, s1]", "N": "1 .. 64", "H, W": "7 .. 112", "C": "32 .. 96 "
                                "(multiples of 32: 9 C <= 1024 keeps the f32 steps exact)", "K0": "32 .. 128", "K1": "32 .. 256"},
                 "import_rule": "the operands converted to float32 (exact integers), torch.nn.functional.conv2d at precision HIGHEST "
                                "(torch has no integer convolution; exact at these sizes), then the requantization in f32",
                 "expert": "CUTLASS example 13 (interleaved B2bImplicitGemmConvolution, int8)"}}
CONTRACTS["v2f_gather_conv3d_f32"] = {
    "name": "Gather-convolve-scatter: a 3-D convolution over voxels gathered and scattered by index, f32",
    "workload": "xg[v] = x[gi[v]] over the N D H W input voxels (rows of C channels), o = conv3d(xg, w) (stride 1, no padding), "
                "y[si[u]] = o[u] over the N Z P Q output voxels (rows of K channels); gi and si permutations (the index buffers of a "
                "sparse-convolution layer, as CUTLASS example 59's IndexedGather layouts read them)",
    "contract": {"dtype": "f32 x, w and y (the example computes in TF32, outside the f32 rule); int32 indices",
                 "inputs": {"x": "[N, D, H, W, C]", "w": "[K, T, R, S, C]", "gi": "[N D H W] int32", "si": "[N Z P Q] int32"},
                 "outputs": {"y": "[N, Z, P, Q, K] f32 (Z = D-T+1, P = H-R+1, Q = W-S+1)"},
                 "oracle": "the formula in float64 on the CPU", "tolerance": F32_TOL,
                 "size_range": {"shape": "[N, D, H, W, C, K, T, R, S]", "N": "4 .. 65536 (multiples of 4)",
                                "D, H, W, C, K, T, R, S": "the example's static shape (6, 4, 4, 64, 128, 3, 3, 3)"},
                 "import_rule": "torch.index_select on the voxel rows, torch.nn.functional.conv3d at precision HIGHEST, index_copy "
                                "on the output voxel rows",
                 "expert": "CUTLASS example 59 (CuTe Ampere convolution with gather/scatter layouts)"}}

# ---- batch B5: every unit and its training workload. Mixed-input units: weight-only quantized projections of current models
# (int8 weights as A with tokens as N for the s8t-bf16n units, whose 16- and 32-wide tiles serve decode; as B with tokens as M
# for the bf16t-s8n units); other units their tile's purpose or the example's own default size. The 4 int4 units have no
# workload: torch has no 4-bit integer dtype (as in round 4).
MB, MB32, MF = "v2f_mixed_bf16", "v2f_mixed_bf16f32", "v2f_mixed_f16"
B5 = {
    "K0048": [(MB, [4096, 4096, 4096, 1, 0, 1, 0, 1], ["normal"], "E_K0048")],
    "K0049": [(MB, [11008, 32, 4096, 1, 0, 1, 1, 1], ["normal"], "E_K0049")],      # 128x32 tile, 8 stages: decode
    "K0052": [(MB, [4096, 2048, 4096, 1, 0, 1, 1, 0], ["normal"], "E_K0052")],
    "K0058": [(MB, [8192, 64, 4096, 1, 0, 1, 1, 1], ["normal"], "E_K0058")],
    "K0060": [(MB, [2048, 4096, 4096, 1, 0, 1, 0, 0], ["normal"], "E_K0060")],
    "K0062": [(MB, [4096, 128, 4096, 1, 0, 1, 1, 1], ["normal"], "E_K0062")],
    "K0063": [(MB, [4096, 4096, 4096, 1, 0, 1, 1, 1], ["normal", "scaled"], "E_K0063")],
    "K0066": [(MB, [1024, 4096, 4096, 1, 0, 1, 0, 1], ["normal"], "E_K0066")],
    "K0067": [(MB, [512, 2048, 2048, 1, 0, 1, 0, 1], ["normal"], "E_K0067")],
    "K0068": [(MB, [2048, 1024, 4096, 1, 0, 1, 1, 1], ["normal"], "E_K0068")],
    "K0070": [(MB, [4096, 16, 4096, 1, 0, 1, 1, 1], ["normal"], "E_K0070")],       # 128x16 tile: 16 tokens
    "K0071": [(MB, [1024, 512, 2048, 1, 0, 1, 1, 1], ["normal"], "E_K0071")],
    "K0075": [(MB, [11008, 16, 4096, 1, 0, 1, 1, 1], ["normal"], "E_K0075")],
    "K0061": [(MB32, [4096, 1024, 4096, 1, 0, 1, 1, 1], ["normal"], "E_K0061")],
    "K0078": [(MB32, [2048, 4096, 4096, 1, 0, 1, 0, 1], ["normal", "scaled"], "E_K0078")],
    "K0053": [(MF, [4096, 2048, 4096, 1, 0, 1, 1, 1], ["normal"], "E_K0053")],
    "K0055": [(MF, [4096, 2048, 4096, 1, 0, 1, 1, 0], ["normal"], "E_K0055")],
    "K0076": [(MF, [2048, 4096, 4096, 1, 0, 1, 0, 1], ["normal", "scaled"], "E_K0076")],
    "K0079": [(MF, [2048, 4096, 4096, 1, 0, 1, 0, 0], ["normal"], "E_K0079")],
    # structured sparse
    "K0410": [("v2f_sparse_f16", [2048, 2048, 8192, 0, 0, 1], ["normal", "scaled"], "E_K0410")],    # 10 stages: a long K
    "K0406": [("v2f_sparse_f16f32", [8192, 256, 4096, 0, 1, 1], ["normal", "scaled"], "E_K0406")],
    "K0429": [("v2f_sparse_f16f32", [512, 8192, 4096, 1, 0, 1], ["normal"], "E_K0429")],
    "K0928": [("v2f_sparse_f32", [4096, 64, 4096, 1, 0, 1], ["normal"], "E_K0928")],
    "K0340": [("v2f_sparse_s8s32", [512, 8192, 4096, 1, 0, 1], ["normal"], "E_K0340")],
    "K0336": [("v2f_sparse_s8s32", [512, 512, 1024, 1, 0, 1], ["normal"], "E_cutlass15_visitor")],
    "K0398": [("v2f_ell_f16", [1024, 1024, 1024, 1, 0, 0, 512, 16], ["normal", "scaled"], "E_cutlass43_ell")],
    # complex
    "K0519": [("v2f_cgemm_c64", [2048, 2048, 2048, 1, 0, 1, 0, 0], ["normal"], "E_K0519")],
    "K0503": [("v2f_cgemm_c64", [3456, 4096, 4096, 0, 1, 1, 0, 0], ["normal", "scaled"], "E_cutlass29_3xtf32")],
    "K0516": [("v2f_cgemm_c128", [1024, 1024, 1024, 1, 1, 0, 1, 0], ["normal", "scaled"], "E_K0516")],
    "K0505": [("v2f_cgemm_planar_f16", [2048, 2048, 2048, 1, 0, 1, 1, 1], ["normal", "scaled"], "E_K0505")],
    # BLAS-3
    "K0182": [("v2f_syrk_f32", [4096, 2048, 0, 1, 1], ["normal", "scaled"], "E_K0182")],
    "K0686": [("v2f_syrk_f32", [2048, 4096, 0, 1, 1], ["normal"], "E_K0686")],
    "K0892": [("v2f_syrk_f64", [128, 128, 0, 0, 1], ["normal", "scaled"], "E_cutlass31_syrk")],
    "K0082": [("v2f_symm_f32", [2048, 2048, 0, 0, 0, 0, 0], ["normal"], "E_K0082")],
    "K0204": [("v2f_symm_f32", [4096, 4096, 1, 1, 0, 0, 0], ["normal", "scaled"], "E_cutlass33_symm")],
    "K0960": [("v2f_trmm_f32", [4096, 4096, 1, 1, 0, 0, 1, 1], ["normal", "scaled"], "E_K0960")],
    "K0367": [("v2f_trmm_f32", [2048, 2048, 0, 0, 0, 0, 1, 1], ["normal"], "E_K0367")],
    "K0707": [("v2f_trmm_f64", [128, 128, 1, 1, 0, 0, 0, 0], ["normal", "scaled"], "E_cutlass32_trmm")],
    # back-to-back fusions (example 13's default sizes)
    "K0608": [("v2f_b2b_gemm_f16", [81920, 576, 64, 128], ["normal", "scaled"], "E_cutlass13_gemm_rf")],
    "K0611": [("v2f_b2b_gemm_f16", [81920, 576, 64, 256], ["normal"], "E_cutlass13_gemm_shmem")],
    "K0609": [("v2f_b2b_grouped_f16", [15, 2048, 1024, 64, 128], ["normal", "scaled"], "E_cutlass13_grouped")],
    "K0035": [("v2f_b2b_gemm_s8", [81920, 576, 64, 128, 12, 9], ["normal"], "E_cutlass13_s8_gemm_rf")],
    "K0034": [("v2f_b2b_gemm_s8", [81920, 576, 64, 256, 12, 9], ["normal"], "E_cutlass13_s8_gemm_shmem")],
    "K0033": [("v2f_b2b2d_s8", [32, 56, 56, 64, 64, 128, 12, 9], ["normal"], "E_cutlass13_s8_conv_rf")],
    "K0036": [("v2f_b2b2d_s8", [32, 56, 56, 64, 64, 256, 12, 9], ["normal"], "E_cutlass13_s8_conv_shmem")],
    # gather / scatter convolution (example 59's default image count and its static shape)
    "K0290": [("v2f_gather_conv3d_f32", [4320, 6, 4, 4, 64, 128, 3, 3, 3], ["normal"], "E_cutlass59_gather")],
}

BATCH_UNITS = {"B1": B1, "B2": B2, "B3": B3, "B4": B4, "B5": B5}


def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def main():
    batches = json.load(open(os.path.join(TOP, "batches_v2.json")))
    units = {u["id"]: dict(u, batch=b["batch"]) for b in batches["batches"] for u in b["units"]}
    fams, unit_rows, rounds = {}, [], []
    for b in batches["batches"]:
        table = BATCH_UNITS.get(b["batch"])
        rnd = {"round": b["round"], "corpus_batch": f"v2-{b['batch']}", "theme": b["theme"], "n_units": b["n_units"],
               "eval_seed": EVAL_SEED_BASE + 1000 * (int(b["round"][1:]) - 1)}
        if table is None:
            rounds.append(dict(rnd, families=[], contracts_written=False,
                               note="contracts and workloads of this batch are written before its round starts"))
            continue
        ids = {u["id"] for u in b["units"]}
        missing = sorted(ids - set(table))
        rnd_fams = []
        for uid in sorted(table):
            if uid not in ids:
                raise SystemExit(f"{uid} is not a unit of {b['batch']}")
            for fam, shape, kinds, side in table[uid]:
                f = fams.setdefault(fam, {"family": fam, "units": [], "shapes": [], "round": b["round"]})
                if fam not in rnd_fams:
                    rnd_fams.append(fam)
                f["units"].append(uid)
                f["shapes"].append({"shape": shape, "role": f"unit {uid}", "kinds": kinds})
                unit_rows.append({"unit": uid, "batch": b["batch"], "round": b["round"], "family": fam, "shape": shape, "kinds": kinds,
                                  "unit_side": side, "unit_name": units[uid]["name"], "unit_file": units[uid]["file"],
                                  "unit_kind": units[uid]["unit"], "mechanisms": units[uid]["mechanisms"]})
        rounds.append(dict(rnd, families=sorted(rnd_fams), contracts_written=not missing,
                           units_without_workload=missing))
    out_fams = []
    for fam in sorted(fams):
        f = fams[fam]
        if fam.startswith("fam"):
            # a v1 contract family: its contract is the IREE part's, byte-identical (contract_sha256), from inputs/reference;
            # only the contract is taken from there (no shapes, no timings); the shapes are this batch's units'
            ref = {r["family"]: r for r in json.load(open(os.path.join(REPO, "inputs", "reference", "iree_sm120_pairing_table.json")))["families"]}[fam]
            if sha(ref["contract"]) != ref["contract_sha256"]:
                raise SystemExit(f"{fam}: contract hash differs from the reference table")
            c = ref["contract"]
        elif fam in CONTRACTS:
            c = CONTRACTS[fam]
        else:
            raise SystemExit(f"{fam}: no contract text")
        out_fams.append({"family": fam, "name": c["name"], "category": "attention_softmax" if fam.startswith(("v2a_", "v2b_")) else ("convolution" if fam.startswith(("v2c_", "v2d_")) else "gemm_fusion"),
                         "round": f["round"], "status": "unpaired",
                         "status_note": "contract and training shapes are frozen; no A100 measurement yet (tools/pair.py)",
                         "contract": c, "contract_sha256": sha(c),
                         "experts_a100": {"rule": "config/experiment.json expert_filter: sm80-native units of the A100 corpus only",
                                          "tuned_for": "sm_80 family", "unit_ids": f["units"], "n_units": len(f["units"]),
                                          "sides": "tools/harness/references_v2.py SIDES_V2[family]"},
                         "experts": [], "references": [], "shapes": f["shapes"], "outcome": None})
    with open(os.path.join(TOP, "round_workloads_v2.json"), "w") as fh:
        json.dump({"written_by": "tools/corpus/make_v2_round_inputs.py", "batches_v2_sha256": sha(batches), "workloads": unit_rows}, fh, indent=1)
        fh.write("\n")
    with open(os.path.join(REPO, "inputs", "pairing_table.json"), "w") as fh:
        json.dump({"written_by": "tools/corpus/make_v2_round_inputs.py", "run": "v2", "compiler": "XLA v1 (config/experiment.json xla_v1)",
                   "gpu": "NVIDIA A100 (sm_80)", "timing": "none yet: every family is unpaired",
                   "note": "v2 run: workload families of the 250-unit batches (inputs/expert_corpus_a100/top250/batches_v2.json); every unit has "
                           "its own training workload (round_workloads_v2.json). No held-out family is removed: the 250 units were drawn from the "
                           "whole corpus, so v1's hidden held-out split cannot serve as an untouched test of v2 (told to the user, 2026-11-26)",
                   "heldout_removed": False, "families": out_fams}, fh, indent=1)
        fh.write("\n")
    with open(os.path.join(REPO, "inputs", "batches.json"), "w") as fh:
        json.dump({"rule": "v2: one round per batch of inputs/expert_corpus_a100/top250/batches_v2.json, in batch order; eval_seed is the seed "
                           "tools/suite.py make-eval uses for that round", "run": "v2", "rounds": rounds}, fh, indent=1)
        fh.write("\n")
    print(json.dumps({"families": {f["family"]: len(f["shapes"]) for f in out_fams},
                      "rounds": [(r["round"], r["families"], r.get("units_without_workload")) for r in rounds]}, indent=1))


if __name__ == "__main__":
    main()
