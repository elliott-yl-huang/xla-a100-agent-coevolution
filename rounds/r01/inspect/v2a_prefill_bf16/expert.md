# v2a_prefill_bf16 — expert mechanisms (r01, S2 Inspect, expert side)

Same as `../v2a_prefill_f16/expert.md` (read it for the full checklist, legend of aliases F2*/F3*/RV2/WR, and the CUTLASS-submodule caveat), except for the element type and the units below.
Shape = [B, Hq, Hkv, S, D, causal, softcap]; A100 sm_80, 108 SMs.

## Units and the kernels that run

| unit | shape | side | kernel that runs (dispatch) | CTA tile, warps, stages, grid | splits | flags |
|---|---|---|---|---|---|---|
| K0322 | [2,16,4,2048,256,0,0] | E_fa3_fwd | `ops.fwd` (num_splits=1, RV2:108) -> `run_mha_fwd` (F3api:432-450) -> Arch 80 -> `run_mha_fwd_<80,bfloat16_t,256,256,Split=0,PagedKVNonTMA=0,softcap=0,PackGQA=1>` (F3api:356-357; F3lt:201-226) | 128x96, 8 warps, 1 stage (F3ts:72-73); SingleTileScheduler grid (64,4,2)=512 (F3lt:75-76; F3sch:65-67) | 1 | non-causal, PackGQA x4 (M tile = 32 tokens x 4 heads) |
| K0325 | [2,16,4,2048,192,1,0] | E_fa3_fwd | same chain, hdim 192, Is_causal=1 (F3api:344-354) | 128x96, 8 warps, 2 stages, Q_in_regs (F3ts:69-71); DynamicPersistent: 512 tiles on 108 CTAs (8 warps -> 1 CTA/SM target, F3k:63,138) | 1 | causal, PackGQA x4 |
| K0331 | [2,32,8,2048,128,1,0] | E_fa3_fwd | hdim 128, causal (F3api:341-342) | 128x64, 4 warps, 1 stage (F3ts:66-68: use_8_warps = sm86_or_89 OR varlen_and_split, false on A100); 1024 tiles on 216 CTAs | 1 | causal, PackGQA x4 |
| K0333 | [4,32,32,2048,32,1,0] | E_fa2_fwd | `fwd`=`mha_fwd` (RV2:91) -> `run_mha_fwd` (F2api:262-274; FP16_SWITCH picks `cutlass::bfloat16_t`, FA2/src/static_switch.h:79-88) -> `run_mha_fwd_hdim32<bf16,true>` -> `flash_fwd_kernel<Flash_fwd_kernel_traits<32,128,128,4,...,bf16>, Is_causal=1, Is_even_MN=1, Is_even_K=1>` (F2lt:196-202,80) | 128x128, 4 warps; smem 8 KB Q + 16 KB K,V (F2tr:107-109); grid (16,4,32)=2048 | 1 (B*H*ceil(S/64)=4096 >= 172.8, F2api:284,336) | causal, 1 masking step (F2k:307-309) |

FA3 refuses hdim 32 (RV2:102-103), so K0333 has no FA3 counterpart. As in f16: FA2 `seqlenq_ngroups_swapped` (F2api:432) cannot apply (S=2048, and K0333 has Hq=Hkv); FA3 PackGQA is forced on sm80 for all three FA3 units (F3api:442,494).

## Differences from the f16 file
- **Instruction:** the MMA atom is `SM80_16x8x16_F32BF16BF16F32_TN` (F2tr:30-34; F3ml:60-66), PTX `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` (CU `include/cutlass/arch/mma_sm80.h:385`); accumulation stays fp32, P is rounded to bf16 before P.V (F2k:356; F3ml:612-614), O written as bf16.
- **K0325 (hdim 192, non-paged):** `Q_in_regs` = true makes `Share_QV_Smem` = true: Q is loaded, copied to registers, then its smem is reused for V (F3ml:157-173,510-527); K and V are double-buffered (kStages=2, F3ml:92-98,570-621).
- **K0331 (hdim 128):** 4-warp tile 128x64; the 8-warp 128x128 variant is only chosen for sm86/89 or varlen+split (F3ts:66-68).
- **K0322 (hdim 256, non-causal):** no persistent scheduler on sm80 for non-causal (`UsePersistentScheduler = (Is_causal && !Varlen) || (Varlen && Split)`, F3lt:75); one CTA per (m_block, KV head, batch).

## Checklist pointers (all as in the f16 file)
Work decomposition F2lt:63-64, F2tr:74-77, F3ml:69-72,266-275, F3sch:220-311; staging F2tr:79-133, F3ml:82-122,431-475,518-551; instructions F2sm:66-92, F3sm:77-86; reductions F2sm:136-186, F3sm:101-166; fusion (P in registers, causal tile skip, PackGQA) F2ut:164-182, F2k:94-96,307-309, F3blk:24-33, F3pg:58-122, F3epi:360-363; remainders F2lt:66-80, F3ml:431-475; launch config F2lt:196-327, F3ts:57-79, F3lt:61-76.

## Mechanisms XLA would need to match
Same list as f16 (fused flash attention with fp32 online softmax and no S/P materialization; P as register A operand; exp2 with folded scale; causal tile skipping with longest-first persistent order; GQA packing into the M tile; head-dim-specific tiles with cp.async/ldmatrix/m16n8k16), with bf16 operands into an fp32-accumulating bf16 MMA.
