# v2a_paged_bf16 — expert mechanisms (r01, S2 Inspect, expert side)

Same as `../v2a_paged_f16/expert.md` (FA3 paged dispatch trace, non-TMA page-table loader, checklist, aliases) except: bf16 operands (MMA `SM80_16x8x16_F32BF16BF16F32_TN`, F3ml:60-66), and these units are **causal prefill-style chunks over a paged cache** (Sq=512 queries against Sk=4096 keys) for which the split heuristic returns 1, so there is **no split and no combine kernel**. Shape = [B, Hq, Hkv, Sq, Sk, D, causal, softcap, page]; only expert side E_fa3_paged (RV2:290-292).

## Units and the kernels that run

| unit | shape | kernel | tile, warps, stages; schedule | splits | flags |
|---|---|---|---|---|---|
| K0302 | [4,16,8,512,4096,256,1,0,64] | `run_mha_fwd_<80,bf16,256,256,Split=0,PagedKVNonTMA=1,softcap=0,PackGQA=1>` (from `flash_fwd_hdim256_bf16_paged_softcapall_sm80.cu`) | 128x96, 8 warps, 1 stage (F3ts:72-73); M rows per KV head = 512*2 = 1024 -> 8 m-blocks; DynamicPersistent: 8*8*4 = 256 tiles on 108 CTAs (8 warps -> 1 CTA/SM target, F3k:63,138); ceil(4096/96) = 43 KV blocks | **1**: total_mblocks = 4*8*8 = 256 >= 86.4; size_one_kv_head = 4096*(256+256)*2 B = 4 MB < 50 MB L2 rule (F3heur:29-37) | causal, PackGQA x2 |
| K0307 | [4,32,8,512,4096,64,1,0,64] | `run_mha_fwd_<80,bf16,64,64,0,1,0,1>` | 128x112, 4 warps, 1 stage (F3ts:62-63); 2048 rows -> 16 m-blocks; 16*8*4 = 512 tiles on 216 CTAs (128 threads -> 2/SM); 37 KV blocks | **1** (512 >= 86.4; 1 MB per KV head) | causal, PackGQA x4 |
| K0313 | [4,16,8,512,4096,256,1,50,64] | `run_mha_fwd_<80,bf16,256,256,0,1,Has_softcap=1,1>` | as K0302: 128x96, 8 warps; 256 tiles / 108 CTAs | **1** | causal, softcap 50, PackGQA x2 |
| K0329 | [4,16,4,512,4096,192,1,0,64] | `run_mha_fwd_<80,bf16,192,192,0,1,0,1>` | 128x64 (paged -> kBlockN 64, F3ts:69-71), 8 warps, 2 stages, Q_in_regs off; 16 m-blocks; 16*4*4 = 256 tiles / 108 CTAs; 64 KV blocks (one page each) | **1** (256; 3 MB) | causal, PackGQA x4 |

Scheduler: `UsePersistentScheduler = (Is_causal && !Varlen) || (Varlen && Split)` on sm80 (F3lt:75) -> `DynamicPersistentTileScheduler` (F3lt:63-69): grid = num_SMs x (2 if 128 threads else 1) (F3k:63,138; F3sch:277-279); tiles are handed out by `atomicAdd` on a zeroed counter (F3sch:338; F3api:1057-1059,1082-1084), m_block reversed so the longest causal rows go first (F3sch:309-310), and (head, batch) pairs grouped into L2 sections of `swizzle = 2^floor(log2(32 MB / size_one_kv_head))` heads (F3sch:254-273): 8 for K0302/K0313 (4 MB) and K0329 (3 MB), 32 for K0307 (1 MB).

## Differences from the f16 paged file
- **Causal with Sq < Sk (bottom-right aligned) and PackGQA.** For a packed tile, `m_idx_max = ((m_block+1)*128 - 1)/qhead_per_khead + 1` tokens, `n_block_max = ceil((m_idx_max + Sk - Sq)/kBlockN)` (F3blk:24-33). Example K0302 (qhead_per_khead 2, kBlockN 96): m_block 0 -> 64 tokens -> ceil((64+3584)/96) = 38 of 43 KV blocks; m_block 7 -> 512 tokens -> all 43. Only the KV blocks that cross the diagonal are masked: the loop splits into a first masked step, causal-mask steps down to `n_block_min_causal_local_mask`, then unmasked steps (F3ml:623-643; F3blk:104-118); the mask compares the column with `token + 1 + Sk - Sq` where token = packed row / qhead_per_khead, computed once per row group and shared by `__shfl_sync` (F3mask:79-101).
- **Pages per KV tile.** kBlockN 96 (D=256) and 112 (D=64) straddle 64-row pages; the per-row page lookup handles it (F3pkv:133-153,207-244). kBlockN 64 (D=192) maps one tile to one page.
- **Softcap (K0313).** As in the f16 file: `tanh.approx(S*scale/cap)`, `cap*log2e` folded into exp2, before the causal mask (F3ml:283-299,564-568).
- **Output.** No partials: O (bf16) and LSE are written directly through the PackGQA row mapping (F3epi:332-363).

## Checklist pointers
Work decomposition F3ml:69-72,266-275, F3sch:220-311; staging F3pkv:116-252, F3pg:79-122, F3ml:420-475,518-551 (2-stage K/V for D=192, F3ts:71); instructions F3ml:60-68, F3sm:77-86, F3ut:606-609; reductions F3sm:101-166 (fp32 online softmax, P rounded to bf16 before P.V, F3ml:612-618); fusion as above; remainders F3ml:431-475,623 (Seqlenk mask on the first step only); launch config F3ts:57-79, F3heur:25-59, F3lt:61-76.

## Mechanisms XLA would need to match
1. Paged K/V read through the page table inside the attention kernel (row -> (page, offset) by divmod, async 16-byte copies), no gathered copy of the cache (F3pkv:133-244).
2. Causal chunked prefill over a cache (Sq < Sk, bottom-right diagonal): skip KV blocks past each tile's diagonal and mask only the crossing blocks (F3blk:24-33,104-118; F3ml:623-643).
3. GQA packing (2 or 4 q heads per KV head in the 128-row tile), each K/V page read once per KV head per m-block (F3pg; F3lt:148-152).
4. Longest-first persistent scheduling with L2 head sections for causal tiles of unequal length (F3sch:220-311).
5. Fused fp32 online softmax with P in registers and folded scale/softcap (F3ml:564-621).
