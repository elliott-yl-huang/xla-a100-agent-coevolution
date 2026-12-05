# v2 node step, round r04, review of candidate c2's gate (written 2026-11-30): experiment x7, a diagnostic recompile of
# one cumulative workload. Not a gate step: tools/gate_collect.py reads candidates/c2/runs/ only, never this directory.
# Why: c2's gate counts v2d_depthwise2d_f16/44x14x14x512x3x3x1x1/normal as changed (identity: hlo::ENTRY) only because
# the v1 and v3 compile records it reuses (artifacts/compile/95fa63bd..., 9285f6a5...) timed out at 1800 s. Those
# compiles ran on 2026-11-29 on node c303-003 (step 160_r03_c1_gate_s5, job 3618424) and stalled right after the
# before_config_assignment dump (the autotuner); r03 c1's and r04 c1's candidate compiles of it stalled there the same
# way. c303-003 was found on 2026-11-30 to hang on certain GPU programs, whatever compiler built them. c2's compile ran on
# v330-010 (step 220_r04_c2_gate_s1) and took 30.3 s; its program is one cuDNN convolution call.
# x7: the workload compiled afresh on a held good node by v3 and by v1, each as the exp side. The only added option is
# xla_dump_autotune_logs_to (xla.proto field 576), which writes the autotuner's log, changes no compile decision and gives
# the compile a new key; the exp side starts from an empty autotune cache. Each program is checked against the oracle
# (tools/run_workload.py --steps check). Nothing is timed. The vr side reuses its cached record (no compile).
# Usage: bash tacc/steps/r04_c2_x7.sh
module load cuda/12.8 >/dev/null 2>&1
p=$(command -v ptxas)
[ "$p" = /opt/apps/cuda/12.8/bin/ptxas ] || { echo "guard: ptxas on PATH is '$p', not /opt/apps/cuda/12.8/bin/ptxas, on $(hostname): nothing run"; exit 7; }
echo "guard ok: $p on $(hostname) job $NODE_JOB_ID"
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds
PY=$ROOT/venvs/xla/bin/python
VR=$ROOT/snapshots/v3
for s in $ROOT/snapshots/v1 $VR; do [ -f $s/lib/xla_cuda_plugin.so ] || { echo "missing snapshot $s"; exit 2; }; done
X=rounds/r04/candidates/c2/review/x7_depthwise
mkdir -p $X/logs $X/autotune_logs
W=v2d_depthwise2d_f16/44x14x14x512x3x3x1x1/normal
echo "## x7: $W compiled afresh by v3 and v1 (exp side), checked, not timed"
for v in v3 v1; do
  ATL=$(pwd)/$X/autotune_logs/exp_$v.txt
  t0=$(date +%s)
  $PY tools/run_workload.py $W --side vr=$VR --side exp=$ROOT/snapshots/$v "--exp-flags=xla_dump_autotune_logs_to=$ATL" --steps check --out $X/$v >> $X/logs/$v.log 2>&1 < /dev/null
  rc=$?
  echo "--- exp=$v rc=$rc wall_s=$(( $(date +%s) - t0 )) $(tail -1 $X/logs/$v.log | cut -c1-300)"
done
echo "## done"
