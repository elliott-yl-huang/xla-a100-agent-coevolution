# v2 node step, round r04 S1b redo (written 2026-11-30), replacing tacc/steps/r04_fix_grouped.sh, whose build tools/capped.sh
# refused before it started (cap class build is 200G and needs 208 GiB available; the gpu-a100-small node had 62 GB), as it
# then refused the development-node job 3625411 (203 GB available). Nothing was built either time; the previous four
# libraries were kept in expert_builds/cutlass_v2/pre_r04_g15fix/ with their build logs.
# This step builds the four grouped libraries (the three grouped unit families and example 24, from the regenerated sources
# with the alignment fix) under cap class other (32G): the build of all 22 B4 wrappers at once peaked at 4.65 GB
# (logs/build_gemm.3624687.out), so 32G bounds four with room to spare. Fresh log names (<wrapper>_g15fix.log), so a refused
# precheck cannot be read as an old log's exit=0. It checks exit=0 for each and that every library differs from the kept
# one, then re-pairs the one training workload with an odd group count, v2e_grouped_f16/15x2048x1024x1024x0x0x0/normal,
# after moving its record and run directory aside to rounds/r04/pairing/superseded_g15fix/ (kept, never deleted).
export CUDA_VISIBLE_DEVICES=0 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds CUDA_HOME=/opt/apps/cuda/12.8
module load cuda/12.8 >/dev/null 2>&1
p=$(command -v ptxas)
[ "$p" = /opt/apps/cuda/12.8/bin/ptxas ] || { echo "ptxas on PATH is '$p', not CUDA 12.8's: refusing to compile on $(hostname)"; exit 7; }
PY=$ROOT/venvs/xla/bin/python
[ -f rounds/r04/manifest.json ] && [ -f $ROOT/snapshots/v3/lib/xla_cuda_plugin.so ] || { echo "no r04 manifest or no v3 snapshot"; exit 2; }
grep -q "p += up(bp);" inputs/expert_wrappers/v2/cutlass24_grouped.cu || { echo "the regenerated sources lack the fix"; exit 2; }
CAP=$($PY -c "import json; print(json.load(open('config/environment.json'))['memory_caps']['other'])")
L=$ROOT/expert_builds/logs; O=$ROOT/expert_builds/cutlass_v2; K=$O/pre_r04_g15fix
W="cutlass_gemm_v2e_grouped_f16 cutlass_gemm_v2e_grouped_f32 cutlass_gemm_v2e_grouped_f64 cutlass24_grouped"
for w in $W; do [ -e $K/lib$w.so ] || { echo "no kept copy of lib$w.so"; exit 2; }; rm -f $L/${w}_g15fix.log; done
export W L
echo "## build [$(date -u +%T)], cap class other = $CAP"
r=$(bash tools/capped.sh $CAP $L/g15fix_$NODE_JOB_ID.log -- bash -c \
  'for w in $W; do (bash inputs/expert_wrappers/v2/build_v2_sm80.sh $w > $L/${w}_g15fix.log 2>&1) & done; wait' | tail -1)
echo "$r"
echo "$r" | grep -q "precheck_failed" && { echo "capped precheck refused the build: nothing built, nothing moved"; exit 5; }
for w in $W; do
  e=$(grep -a -E "^exit=" $L/${w}_g15fix.log 2>/dev/null | tail -1); echo "--- $w: $e"
  echo "$e" | grep -q "^exit=0 " || { echo "$w did not build: nothing moved"; exit 5; }
  n=$(sha256sum < $O/lib$w.so | cut -c1-64); k=$(sha256sum < $K/lib$w.so | cut -c1-64)
  [ "$n" != "$k" ] || { echo "$w: the library is unchanged: nothing moved"; exit 5; }
  echo "    new $n (kept $k)"
done
w=v2e_grouped_f16/15x2048x1024x1024x0x0x0/normal; safe=v2e_grouped_f16__15x2048x1024x1024x0x0x0__normal
P=rounds/r04/pairing; Z=$P/superseded_g15fix; mkdir -p $Z/records $Z/runs
if [ -e $P/records/$safe.json ] && [ ! -e $Z/records/$safe.json ]; then
  mv $P/records/$safe.json $Z/records/; mv $P/runs/$safe $Z/runs/
  echo "moved the old record and run directory to $Z"
fi
LOG=$P/logs/$safe.log
echo "== step $STEP_NAME (node job $NODE_JOB_ID, $(hostname)): re-pair after the grouped wrapper fix" >> $LOG
t0=$(date +%s)
$PY tools/pair.py run $w --xla $ROOT/snapshots/v3 --out $P >> $LOG 2>&1 < /dev/null; echo "rc=$?" >> $LOG
grep -a -v "^rc=" $LOG | tail -1 | cut -c1-1500; echo "wall_s=$(( $(date +%s) - t0 ))"
echo "## done"
