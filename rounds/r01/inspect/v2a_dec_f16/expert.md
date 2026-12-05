# v2a_dec_f16 — expert mechanisms (r01, S2 Inspect, expert side)

Shape = [B, Hq, Hkv, Sq, Sk, D, causal, softcap, Bc]: q [B,Hq,Sq,D], k/v cache [Bc,Hkv,Sk,D] (passed as [Bc,Sk,Hkv,D]), slot [B] int32 = cache row of each sequence (contract `tools/harness/workloads_v2.py:150-171`). A100 sm_80, 108 SMs.
Aliases and the CUTLASS-submodule caveat: see `../v2a_prefill_f16/expert.md` (F2api, F2lt, F2k, F2tr, F2sm, F2mask, F3api, F3lt, F3ts, F3ml, F3blk, F3sch, F3epi, F3pg, RV2, WR), plus F3heur `FA3/heuristics.h`, F3cmb `FA3/flash_fwd_combine_kernel.h`, F3cmbl `FA3/flash_fwd_combine_launch_template.h`, F2bi `FA2/src/block_info.h`.

## Dispatch traces
**FA2 (`E_fa2_kvcache`).** `fwd_kvcache` = `mha_fwd_kvcache` called with cache_batch_idx=slot, no seqlens_k, no k_new/v_new, no block_table, num_splits=0 (RV2:149-150). Sq==1 turns causal off (F2api:1315). `set_params_splitkv` (F2api:1495-1497) runs the heuristic because num_splits<1: `num_splits_heuristic(B*H*ceil(Sq/64), 2*num_SMs=216, ceil(Sk/block_n), 128)` with block_n = 256/128/64 for D<=64/<=128/else (F2api:323-336). `run_mha_fwd(..., force_split_kernel = cache_batch_idx present)` (F2api:1509-1511) always takes `run_mha_fwd_splitkv_dispatch` (F2api:269): num_splits==1 -> `run_mha_fwd_splitkv_align` = split kernel with kBlockM=64, kBlockN = 128 (D<=64) or 64, Split=false (F2lt:165-179,187-191; the `flash_fwd_split_align_*` instantiations); num_splits>1 -> split kernel with kBlockN=block_n, Split=true, then `flash_fwd_splitkv_combine_kernel` (F2lt:181-194,138-162).
Heuristic (F2api:282-316): if B*H*1 >= 0.8*216 = 172.8 -> 1. Else eff(s) = w/ceil(w), w = 16*s/216, over s whose ceil(nblk/s) differs from ceil(nblk/(s-1)); pick the smallest s with eff >= 0.85*max. For B*H = 16: s=27 (exactly 2 waves) is ineligible (ceil(256/27) = ceil(256/26) = 10; same for 128 blocks), so max = 0.963 at s=13 (208/216); s=12 gives 192/216 = 0.889 >= 0.819, s=11 gives 0.815 -> **12 splits**.
**FA3 (`E_fa3_kvcache`).** `ops.fwd` with kv_batch_idx=slot, num_splits=0, pack_gqa=None (RV2:75-80,168). Not varlen (no cu_seqlens/seqused_k, F3api:917). `get_num_splits` (F3api:507-536) -> `num_splits_heuristic(B*Hkv*ceil(Sq*Hq/Hkv/kBlockM), 108, ceil(Sk/kBlockN), ...)` (F3heur:25-59, no eligibility filter, threshold 0.8*108 = 86.4); PackGQA forced (F3api:494,442); `run_mha_fwd_<80,half,96,96,Split=1,PagedKVNonTMA=0,softcap=0,PackGQA=1>` (compiled from `flash_fwd_hdim96_fp16_split_softcapall_sm80.cu`, WR `build_fa3_sm80.sh:64-66`) then `run_mha_fwd_combine` (F3api:1243-1258).

## Units and the kernels that run (FA2: 64-row CTA tile, 4 warps, single K and V smem buffer; Is_even_MN=0 since Sq%64!=0, F2lt:110,122)

| unit | shape | side | kernel instantiation | tile; grid | splits | flags |
|---|---|---|---|---|---|---|
| K0613 | [16,32,32,4,4096,64,1,0,32] | E_fa2_kvcache | `splitkv_align<half,64,causal>`: `flash_fwd_splitkv_kernel<traits<64,64,128,4>,Is_causal=1,Split=0>` | 64x128; (1,16,32)=512 CTAs, 32 KV blocks each | 1 (B*H=512) | causal Sq=4 |
| K0628 | [16,32,32,1,4096,64,0,0,32] | E_fa2_kvcache | `splitkv_align<half,64,false>` | 64x128; 512 | 1 (512) | |
| K0631 | [16,32,32,1,8192,32,0,0,32] | E_fa2_kvcache | `splitkv_align<half,32,false>`, traits<32,64,128,4> | 64x128; 512, 64 KV blocks each | 1 (512) | |
| K0637 | [8,32,32,4,2048,256,1,0,16] | E_fa2_kvcache | `splitkv_align<half,256,true>`, traits<256,64,64,4> | 64x64; (1,8,32)=256 | 1 (256) | causal Sq=4 |
| K0639 | [8,32,32,1,2048,256,0,0,16] | E_fa2_kvcache | `splitkv_align<half,256,false>` | 64x64; 256 | 1 (256) | |
| K0640 | [8,32,32,4,4096,128,1,0,16] | E_fa2_kvcache | `splitkv_align<half,128,true>`, traits<128,64,64,4> | 64x64; 256, 64 KV blocks each | 1 (256) | causal Sq=4 |
| K0643 | [8,32,32,1,4096,128,0,0,16] | E_fa2_kvcache | `splitkv_align<half,128,false>` | 64x64; 256 | 1 (256) | |
| K0614 | [1,16,16,4,16384,256,1,0,2] | E_fa2_kvcache | `splitkv_dispatch<half,256,true>`: traits<256,64,64,4>, Split=1 + combine<kBlockM=4,Log_max_splits=4> | 64x64; (1,12,16)=192, 22 KV blocks/split (last 14); combine 16 CTAs x128 thr | 12 (256 blocks) | causal Sq=4 |
| K0616 | [1,16,16,1,16384,256,0,0,2] | E_fa2_kvcache | same, non-causal | 192; combine 4 CTAs | 12 | |
| K0620 | [1,16,16,4,16384,192,1,0,2] | E_fa2_kvcache | traits<192,64,64,4>, Split=1 + combine<kBlockM=8> | 64x64; 192, 22/split; combine 8 | 12 (256) | causal Sq=4 |
| K0627 | [1,16,16,1,16384,192,0,0,2] | E_fa2_kvcache | same, non-causal | 192; combine 2 | 12 | |
| K0621 | [1,16,16,1,16384,128,0,0,2] | E_fa2_kvcache | traits<128,64,128,4>, Split=1 + combine<kBlockM=4> | 64x128; 192, 11/split (last 7); combine 4 | 12 (128) | |
| K0626 | [1,16,16,4,16384,128,1,0,2] | E_fa2_kvcache | same, causal | 192; combine 16 | 12 | causal Sq=4 |
| K0618 | [1,16,16,4,16384,96,1,0,2] | E_fa2_kvcache | traits<96,64,128,4>, Split=1 + combine<kBlockM=16> | 64x128; 192, 11/split; combine 4 | 12 (128) | causal Sq=4 |
| K0632 | [1,16,16,1,16384,96,0,0,2] | E_fa2_kvcache | same, non-causal | 192; combine 1 | 12 | |
| K0634 | [1,16,16,4,32768,32,1,0,2] | E_fa2_kvcache | traits<32,64,256,4>, Split=1 + combine<kBlockM=16> | 64x256; 192, 11/split (128 blocks); combine 4 | 12 (128) | causal Sq=4 |
| K0303 | [2,32,8,1,16384,96,0,0,4] | E_fa3_kvcache | FA3 Split=1, PackGQA=1 (above) + `FlashAttnFwdCombine<kBlockM=8,kBlockK=128,LogMaxSplits=5>` | 128x64, 4 warps, 1 stage (F3ts:64-65); SingleTile grid (1, 6*8, 2) = 96 CTAs (F3sch:65-67); 43 KV blocks/split, last 41 (F3blk:47-56); combine grid (4,1,2) x 256 thr (F3cmb:228-232) | 6: total_mblocks = 2*8*ceil(1*4/128) = 16 < 86.4; 256 blocks > 4; eff(6) = 96/108 = 0.889 >= 0.85*1.0 (max at s=27), eff(5) = 0.741 | PackGQA x4: 4 valid rows of the 128-row tile |

Combine kBlockM (FA2) = 4/8/16 for D%128==0 / D%64==0 / else (F2lt:142); grid ceil(B*H*Sq/kBlockM) (F2lt:143).

## Checklist
**Work decomposition.** FA2 split kernel: grid (ceil(Sq/64), s>1 ? s : B, s>1 ? B*H : H) (F2lt:107-108); a CTA owns one (b, q head) and one contiguous range of `n_blocks_per_split = ceil(ceil(Sk/kBlockN)/s)` KV blocks (F2k:537-545, 1108-1118); kBlockM=64 is fixed for all split kernels (F2lt:176,183), so 1 (Sq=1) or 4 (Sq=4) of the 64 rows are real. FA3: a tile is (m_block, KV head, batch, split) with M rows = (4 q heads x Sq tokens) packed (F3ml:266-275), split range from F3blk:47-56.
**Data staging.** The cache row is selected inside the kernel: `bidb_cache = cache_batch_idx[bidb]` (F2k:595) feeds the K/V base offset `bidb_cache*k_batch_stride` (F2k:599-606; F2bi:33-36); FA3 `bidb_kv = kv_batch_idx[bidb]` and `mK(_,_,bidh_kv,bidb_kv)` (F3ml:346-352), with K/V batch extent b_k (F3lt:88). No gathered copy of the cache is made. K/V tiles: 16-byte cp.async into swizzled smem, ldmatrix to registers (F2tr:79-133; F3ml:82-122). Q rows beyond Sq are not loaded (F2k:800-801); the first (last-in-sequence) K block is predicated on seqlen_k and V's first block zero-fills OOB rows (F2k:835-839,884-887).
**Instructions.** m16n8k16 fp16->fp32 (F2tr:30-34; F3ml:60-68); exp2f with folded scale (F2sm:66-92; F3sm:77-86); no softcap in this family's units.
**Reductions.** Within a split: online softmax as in prefill (F2sm:136-186; F2k:865-1005). Split=1 writes fp32 partial O and LSE (LSE = -inf for an empty split) to `oaccum [s,B,H,Sq,d_rounded]`, `lseaccum [s,B,H,Sq]` (F2api:338-343; F2k:546-588,1009-1082). Combine (one CTA per kBlockM rows of B*H*Sq, 128 threads): LSEs of all splits to smem, max, sum of expf, `lse = logf(sum)+max`, weights expf(lse_s - lse), O = sum_s w_s*O_s in fp32, cast to fp16 (F2k:1122-1304; F2lt:138-162). FA3 combine: 256 threads, 4-stage cp.async over the partials, same logsumexp math (F3cmb:36,594-619,669-693; F3cmbl:64-89).
**Layout and fusion.** Scale folded into exp2; causal (Sq=4) is bottom-right aligned: column limit `row + 1 + Sk - Sq` (F2mask:173) and n_block_max clipped (F2k:542-545). GQA: the FA2 units have Hq=Hkv. FA2's `seqlenq_ngroups_swapped` (Sq==1, Hq>Hkv, no window, F2api:1320-1326) applies to none of the FA2 units; it would apply if E_fa2_kvcache is run on K0303's shape (q viewed as [B, 4, 8, D], seqlen_q=4 per KV head). FA3 PackGQA x4 for K0303 (F3pg:79-122).
**Remainders.** Is_even_MN=0 for every decode shape (Sq < 64, F2lt:110): predicated Q/K/V/O copies and the seqlen column mask on the last KV block (F2mask:159-161 non-causal, 188-192 causal); Is_even_K=1 (D equals kHeadDim).
**Launch config vs shape.** Split count from F2api:282-316 (SMs x2 "hard-code the fact that we're using 128 threads per block", F2api:335) and F3heur:25-59; block_n in the heuristic must match the split kernel's kBlockN (F2api:323-324, F2lt:186); the num_splits==1 path uses the smaller "standard" kBlockN (F2lt:165-178).

## Mechanisms XLA would need to match
1. Split-KV decode: when B*H*m_blocks is under ~0.8 x (2 x 108), split the key sequence (12 splits for the B=1 units here), write fp32 partial O + LSE, and combine in a second small kernel (F2api:282-343; F2k:1122-1304).
2. Index the cache by the slot inside the attention kernel (pointer offset per CTA) instead of materializing `k_cache[slot]` (F2k:595-606; F3ml:346-352).
3. A decode-sized query tile (64 rows in FA2 with 1-4 real; FA3 packs heads to fill rows) and no S/P materialization (online softmax, P in registers, F2k:934-939).
4. For GQA decode (K0303): pack the q heads of a KV group into one tile so each K/V block is read once per KV head (F3lt:148-152; F3pg:58-122).
