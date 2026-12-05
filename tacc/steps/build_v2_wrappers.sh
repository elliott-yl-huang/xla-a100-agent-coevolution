# v2 node step: build the CUTLASS expert wrappers of batch 1 (G1), one at a time, through capped.sh
export EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds CUDA_HOME=/opt/apps/cuda/12.8
module load cuda/12.8 >/dev/null 2>&1
mkdir -p $ROOT/expert_builds/logs
for w in ${WRAPPERS:-cutlass45_swiglu cutlass39_bmm_merge cutlass36_gather_gemm cutlass41_fmha_fixed cutlass41_fmha_varlen cutlass37_ln_gemm}; do
  echo "--- $w"
  bash tools/capped.sh 32G $ROOT/expert_builds/logs/$w.log -- bash inputs/expert_wrappers/v2/build_v2_sm80.sh $w | tail -1
  grep -a -E "^exit=|HMMA|error" $ROOT/expert_builds/logs/$w.log | head -8
done
if [ ! -f $ROOT/expert_builds/cutlass_pairing/libcutlass_fam16.so ]; then
  echo "--- fam16 (v1 wrapper of CUTLASS example 35)"
  bash tools/capped.sh 32G $ROOT/expert_builds/logs/fam16.log -- bash inputs/expert_wrappers/build_sm80.sh fam16 | tail -1
  grep -a -E "^exit=|HMMA|error" $ROOT/expert_builds/logs/fam16.log | head -8
fi
