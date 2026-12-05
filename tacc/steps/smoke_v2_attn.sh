# v2 node step: end-to-end smoke test of the batch-1 attention families on small shapes (NOT round data):
# case + oracle, XLA v1 export/compile/check, every expert and vendor side run and checked, ABBA timing (tools/pair.py run).
export CUDA_VISIBLE_DEVICES=0 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds CUDA_HOME=/opt/apps/cuda/12.8
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
MPY=$ROOT/venvs/main/bin/python
OUT=$ROOT/validation/v2_smoke_attn/pairing; mkdir -p $OUT/logs
echo "## FA3 module: lazy load and operators"
$MPY -I - <<'PYX'
import os, sys, torch
sys.path.insert(0, "tools")
from harness import references_v2 as R
ops = R.fa3_ops(os.environ["EXPERT_BUILDS"] + "/flash_attn3_sm80/flash_attn_3_C.so")
print("ops:", [n for n in ("fwd", "bwd", "fwd_combine", "get_scheduler_metadata") if hasattr(ops, n)])
q = torch.randn(1, 256, 8, 64, device="cuda", dtype=torch.float16); k = torch.randn(1, 256, 2, 64, device="cuda", dtype=torch.float16)
o = R._fa3_fwd(ops, q, k, k.clone(), 64 ** -0.5, True, 0.0, 1)
torch.cuda.synchronize(); print("fa3 fwd ok", tuple(o.shape), o.dtype, bool(torch.isfinite(o).all()))
PYX
echo "## families registered"
$MPY -I -c "import sys; sys.path.insert(0,'tools'); from harness import workloads as W, references as R, shapes as S; v=[k for k in W.FAMILIES if k.startswith('v2')]; print(v); print({k: sorted(R.SIDES[k]) for k in v}); print([k for k in S.GEN if k.startswith('v2')])"
for w in v2a_prefill_f16/1x8x2x256x64x1x50/normal v2a_prefill_bf16/1x8x8x256x32x1x0/normal v2a_dec_f16/2x8x8x4x1024x128x1x0x4/normal \
         v2a_dec_bf16/1x8x2x1x2048x64x0x50x2/normal v2a_paged_f16/2x8x2x4x1024x96x1x50x64/normal v2a_paged_bf16/1x8x8x128x1024x192x1x0x64/normal \
         v2a_varlen_f16/4x4x256x64x1/normal; do
  echo "--- $w"; LOG=$OUT/logs/$(echo $w | tr / _).log
  $PY tools/pair.py run $w --xla $ROOT/snapshots/v1 --out $OUT >> $LOG 2>&1 < /dev/null; echo "rc=$?" >> $LOG
  grep -a -v "^rc=" $LOG | tail -1 | cut -c1-2500
done
