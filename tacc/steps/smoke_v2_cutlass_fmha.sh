# v2 node step: rebuild the variable-length CUTLASS FMHA wrapper (example 41; element types now read from the kernel
# class) and smoke-test both CUTLASS FMHA sides end to end on small shapes (NOT round data), into a fresh directory.
export CUDA_VISIBLE_DEVICES=0 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds CUDA_HOME=/opt/apps/cuda/12.8
module load cuda/12.8 >/dev/null 2>&1
w=cutlass41_fmha_varlen
echo "--- build $w"
bash tools/capped.sh 32G $ROOT/expert_builds/logs/$w.log -- bash inputs/expert_wrappers/v2/build_v2_sm80.sh $w | tail -1
grep -a -E "^exit=|HMMA|error" $ROOT/expert_builds/logs/$w.log | head -8
PY=$ROOT/venvs/xla/bin/python
OUT=$ROOT/validation/v2_smoke_cutlass_fmha/pairing; mkdir -p $OUT/logs
for w in v2a_prefill_f16/1x8x8x256x64x1x0/normal v2a_varlen_f16/4x4x256x64x1/normal; do
  echo "--- $w"; LOG=$OUT/logs/$(echo $w | tr / _).log
  $PY tools/pair.py run $w --xla $ROOT/snapshots/v1 --out $OUT >> $LOG 2>&1 < /dev/null; echo "rc=$?" >> $LOG
  grep -a -v "^rc=" $LOG | tail -1 | cut -c1-2500
done
