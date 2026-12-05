# v2 node step: end-to-end smoke test of the batch-2 attention-backward families on small shapes (NOT round data):
# case + float64 oracle, XLA v2 (the current version after r01) export/compile/check, every expert and vendor side run and
# checked, ABBA timing (tools/pair.py run). Shapes cover FlashAttention-2 (head 32, multi-head, causal) and -3 (grouped-query,
# softcap, head 64 to 192). Written 2026-11-27 at r02's intake.
export CUDA_VISIBLE_DEVICES=0 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds CUDA_HOME=/opt/apps/cuda/12.8
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
MPY=$ROOT/venvs/main/bin/python
OUT=$ROOT/validation/v2_smoke_bwd/pairing; mkdir -p $OUT/logs
[ -f $ROOT/snapshots/v2/lib/xla_cuda_plugin.so ] || { echo "no v2 snapshot"; exit 2; }
echo "## families and sides registered"
$MPY -I -c "import sys; sys.path.insert(0,'tools'); from harness import workloads as W, references as R, shapes as S; v=[k for k in W.FAMILIES if k.startswith('v2b')]; print(v); print({k: sorted(R.SIDES[k]) for k in v}); print([k for k in S.GEN if k.startswith('v2b')])"
for w in v2b_bwd_f16/1x8x8x256x32x1x0/normal v2b_bwd_f16/1x8x2x256x64x1x50/normal v2b_bwd_bf16/1x8x8x256x128x0x0/normal \
         v2b_bwd_bf16/1x8x2x512x192x1x50/normal v2b_bwd_f16/1x8x8x256x96x0x0/scaled; do
  echo "--- $w"; LOG=$OUT/logs/$(echo $w | tr / _).log
  $PY tools/pair.py run $w --xla $ROOT/snapshots/v2 --out $OUT >> $LOG 2>&1 < /dev/null; echo "rc=$?" >> $LOG
  grep -a -v "^rc=" $LOG | tail -1 | cut -c1-2500
done
echo "## done"
