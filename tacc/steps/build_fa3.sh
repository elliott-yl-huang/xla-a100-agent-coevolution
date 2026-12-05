# v2 node step: build FlashAttention-3's sm_80 module (inputs/expert_wrappers/build_fa3_sm80.sh) through capped.sh
export EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds TORCH_PY=$ROOT/venvs/main/bin/python JOBS=40
module load cuda/12.8 >/dev/null 2>&1
bash tools/capped.sh 200G $ROOT/expert_builds/flash_attn3_sm80.build.log -- bash inputs/expert_wrappers/build_fa3_sm80.sh
echo "rc=$?"; tail -25 $ROOT/expert_builds/flash_attn3_sm80.build.log
