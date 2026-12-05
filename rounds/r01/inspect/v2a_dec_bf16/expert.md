# v2a_dec_bf16 — expert mechanisms (r01, S2 Inspect, expert side)

Same as `../v2a_dec_f16/expert.md` (dispatch traces, heuristics, checklist, aliases) except: bf16 operands (MMA atom `SM80_16x8x16_F32BF16BF16F32_TN`, F2tr:30-34, F3ml:60-66; CU `include/cutlass/arch/mma_sm80.h:385`), the three FA3 units carry **softcap 50**, and the units below. Shape = [B, Hq, Hkv, Sq, Sk, D, causal, softcap, Bc].

## Units and the kernels that run

| unit | shape | side | kernel instantiation | tile; grid | splits (F2: F2api:282-316 with 216 "SMs"; F3: F3heur:25-59 with 108) | flags |
|---|---|---|---|---|---|---|
| K0301 | [1,32,8,1,16384,128,0,50,2] | E_fa3_kvcache | `run_mha_fwd_<80,bf16,128,128,Split=1,PagedKVNonTMA=0,Has_softcap=1,PackGQA=1>` (from `flash_fwd_hdim128_bf16_split_softcapall_sm80.cu`, which `#include`s the corpus file `..._split_softcap_sm80.cu`) + combine<kBlockM=8,kBlockK=128,LogMaxSplits=5> | 128x64, 4 warps, 1 stage (F3ts:66-68); SingleTile grid (1,12*8,1)=96 CTAs; 22 KV blocks/split, last 14; combine grid (4,1,1) x 256 | **12**: total_mblocks = 1*8*ceil(4/128) = 8 < 86.4; 256 blocks; eff(12) = 96/108 = 0.889, eff(11) = 0.815; max 1.0 (s=27) | softcap, PackGQA x4 (4 of 128 rows) |
| K0304 | [1,16,4,1,16384,192,0,50,2] | E_fa3_kvcache | `run_mha_fwd_<80,bf16,192,192,1,0,1,1>` + combine<8,128,5> | 128x96, 8 warps, 2 stages, Q_in_regs/Share_QV_Smem (F3ts:69-71; F3ml:157-173); grid (1,23*4,1)=92; 8 KV blocks/split (ceil(171/23)), split 21 has 3, **split 22 is empty** (176 >= 171: returns false, F3ml:334-336, and stores O=0, LSE=-inf, F3k:205-207); combine grid (2,2,1) | **23**: total = 1*4*1 = 4; ceil(16384/96) = 171 blocks; eff(23) = 92/108 = 0.852 >= 0.85, eff(22) = 0.815 | softcap, PackGQA x4 |
| K0324 | [2,32,8,1,16384,64,0,50,4] | E_fa3_kvcache | `run_mha_fwd_<80,bf16,64,64,1,0,1,1>` + combine<kBlockM=16,kBlockK=64,LogMaxSplits=4> | 128x112, 4 warps, 1 stage (F3ts:62-63); grid (1,6*8,2)=96; 25 blocks/split (ceil(147/6)), last 22; combine (2,1,2) | **6**: total = 2*8*1 = 16; 147 blocks; eff(6) = 0.889, eff(5) = 0.741 | softcap, PackGQA x4 |
| K0615 | [8,32,32,4,4096,96,1,0,16] | E_fa2_kvcache | `run_mha_fwd_splitkv_align<bf16,96,true>`: `flash_fwd_splitkv_kernel<traits<96,64,64,4>,Is_causal=1,Split=0>` (F2lt:174-179) | 64x64, 4 warps; (1,8,32)=256 CTAs, 64 KV blocks each | **1**: B*H = 256 >= 172.8 | causal Sq=4 (bottom-right) |
| K0622 | [8,32,32,1,4096,96,0,0,16] | E_fa2_kvcache | `splitkv_align<bf16,96,false>` | 64x64; 256 | **1** | Sq=1 |
| K0641 | [8,32,32,1,2048,192,0,0,16] | E_fa2_kvcache | `splitkv_align<bf16,192,false>`, traits<192,64,64,4> | 64x64; 256, 32 KV blocks each | **1** | Sq=1 |

The FA2 units run the split-kernel template only because `cache_batch_idx` forces it (F2api:1509-1511); with num_splits=1 that is the "align" variant (kBlockN 64 for D>64, no combine; F2lt:165-191). FA3 combine: kBlockK = 64 if dv<=64 else 128 (F3api:462-467), kBlockM = 8 for kBlockK 128 and 16 for 64, LogMaxSplits 4 only when kBlockM>=16 and splits<=16 (F3cmbl:64-86); bf16 output (F3api:1244-1246); grid (ceil(Sq*Hq/kBlockM), ceil(dv/kBlockK), B) (F3cmb:228-232).

## Differences from the f16 file
- **Softcap (FA3 units).** The API stores the raw cap (F3api:195); the mainloop folds it: `softcap_val = softmax_scale / cap`, `softmax_scale_log2 = cap * log2e` (F3ml:283-299), so each score costs one FMUL + `tanh.approx.f32` (F3ut:606-609; CU `include/cutlass/fast_math.h:922-927`) and the cap*log2e factor rides in the exp2 FFMA (F3sm:77-86). It is applied to S right after Q.K^T and before the mask (F3ml:564-568,605), so masked -inf entries stay -inf.
- **Slot indexing.** FA3 `bidb_kv = kv_batch_idx[bidb]` selects the cache row inside the mainloop (F3ml:346-352); the K/V tensor batch extent is b_k = Bc (F3lt:88; F3api:839,1152-1158). FA2 `bidb_cache = cache_batch_idx[bidb]` (F2k:595-606).
- **GQA.** FA3 units: PackGQA x4 (forced on sm80, F3api:442,494). FA2 units: Hq=Hkv; `seqlenq_ngroups_swapped` (F2api:1320-1326) does not fire for them. If E_fa2_kvcache is also timed on K0301/K0304/K0324's shapes (Sq=1, Hq=4*Hkv, non-causal), FA2 would swap: q viewed as [B, 4, Hkv, D] with seqlen_q=4 and H=Hkv (F2api:1321-1326); not computed here (not a unit side).
- **hdim 192 (K0304).** Q_in_regs: Q to registers, smem reused for V; K and V double-buffered (kStages=2; F3ml:510-527,570-621). The 23rd split doing no work is an artifact of the heuristic (no eligibility filter in F3heur:45-57, unlike FA2's F2api:294-296).

## Mechanisms XLA would need to match
1. Split-KV decode with the wave-efficiency split count (6/12/23 splits for B*Hkv = 16/8/4), fp32 partial O + LSE, and a logsumexp combine kernel (F3blk:47-56; F3epi:364-399; F3cmb:594-693).
2. Cache-row selection by the int32 slot inside the kernel, no gather copy (F3ml:346-352; F2k:595-606).
3. GQA packing: one 128-row tile holds the 4 q heads of a KV head (Sq=1), each K/V block read once per KV head (F3pg:58-122).
4. Softcap fused as pre-scale + tanh.approx + post-scale folded into exp2, before masking (F3ml:283-299,564-568).
5. Online softmax with P kept in registers (F3ml:609-618), as in prefill.
