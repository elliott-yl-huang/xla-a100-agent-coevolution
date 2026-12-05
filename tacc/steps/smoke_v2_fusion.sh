# v2 node step: end-to-end smoke test of the batch-1 fusion families on small shapes (NOT round data)
export CUDA_VISIBLE_DEVICES=0 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds CUDA_HOME=/opt/apps/cuda/12.8
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
OUT=$ROOT/validation/v2_smoke_fusion/pairing; mkdir -p $OUT/logs
for w in v2_swiglu_bf16/256x512x256/normal v2_ln_gemm_f16/256x256x1024/normal v2_bmm_merge_f16/2x12x128x64x128/normal \
         v2_gather_gemm_f16/1024x256x512x256/normal fam16/4x128x256x64/normal; do
  echo "--- $w"; LOG=$OUT/logs/$(echo $w | tr / _).log
  $PY tools/pair.py run $w --xla $ROOT/snapshots/v1 --out $OUT >> $LOG 2>&1 < /dev/null; echo "rc=$?" >> $LOG
  grep -a -v "^rc=" $LOG | tail -1 | cut -c1-2500
done
