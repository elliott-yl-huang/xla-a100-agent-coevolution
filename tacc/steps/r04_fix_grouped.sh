# v2 node step, round r04 S1b redo (written 2026-11-30): harness mistake in the grouped GEMM wrappers. v2grp_setup
# (inputs/expert_wrappers/v2/gen_gemm_wrappers.py) packed the device arrays back to back after n 12-byte GemmCoords, so the
# pointer and leading-dimension arrays sat on a 4-byte boundary when the group count n is odd, and the kernel's 8-byte loads
# of them failed: CUTLASS example 24 (unit K0465) "failed" its own 15-group training shape with a CUDA error, which the
# pairing record shows as an expert failing G2. Fix: every array on a 256-byte boundary (regenerated 2026-11-30T06:3xZ;
# every generated source changed by the same 17 lines, units index unchanged).
# This step (1) rebuilds the four libraries that instantiate the grouped entry (the three grouped unit families and
# example 24; every other wrapper's source changed only in that uninstantiated template, so its library is kept), with the
# previous four kept in expert_builds/cutlass_v2/pre_r04_g15fix/; (2) re-pairs the one training workload with an odd group
# count, v2e_grouped_f16/15x2048x1024x1024x0x0x0/normal, after moving its record and run directory aside to
# rounds/r04/pairing/superseded_g15fix/ (kept, never deleted). The other grouped training workloads have even group
# counts (8, 16), which the old layout served correctly; they are not re-paired.
export CUDA_VISIBLE_DEVICES=0 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds CUDA_HOME=/opt/apps/cuda/12.8
module load cuda/12.8 >/dev/null 2>&1
p=$(command -v ptxas)
[ "$p" = /opt/apps/cuda/12.8/bin/ptxas ] || { echo "ptxas on PATH is '$p', not CUDA 12.8's: refusing to compile on $(hostname)"; exit 7; }
PY=$ROOT/venvs/xla/bin/python
[ -f rounds/r04/manifest.json ] && [ -f $ROOT/snapshots/v3/lib/xla_cuda_plugin.so ] || { echo "no r04 manifest or no v3 snapshot"; exit 2; }
grep -q "p += up(bp);" inputs/expert_wrappers/v2/cutlass24_grouped.cu || { echo "the regenerated sources lack the fix"; exit 2; }
CAP=$($PY -c "import json; print(json.load(open('config/environment.json'))['memory_caps']['build'])")
L=$ROOT/expert_builds/logs; O=$ROOT/expert_builds/cutlass_v2; K=$O/pre_r04_g15fix; mkdir -p $K
W="cutlass_gemm_v2e_grouped_f16 cutlass_gemm_v2e_grouped_f32 cutlass_gemm_v2e_grouped_f64 cutlass24_grouped"
for w in $W; do [ -e $K/lib$w.so ] || cp -p $O/lib$w.so $K/; done
echo "## kept (previous) libraries"; (cd $K && sha256sum *.so)
export W L
echo "## build [$(date -u +%T)], cap $CAP"
bash tools/capped.sh $CAP $L/g15fix_$NODE_JOB_ID.log -- bash -c \
  'for w in $W; do (bash inputs/expert_wrappers/v2/build_v2_sm80.sh $w > $L/${w}_g15fix.log 2>&1) & done; wait' | tail -1
ok=0
for w in $W; do
  e=$(grep -a -E "^exit=" $L/${w}_g15fix.log | tail -1); echo "--- $w: $e"; [ "$e" = "exit=0" ] && ok=$((ok+1))
done
[ $ok = 4 ] || { echo "build incomplete ($ok/4): nothing moved, no pairing"; exit 5; }
echo "## new libraries [$(date -u +%T)]"; for w in $W; do sha256sum $O/lib$w.so; done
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
