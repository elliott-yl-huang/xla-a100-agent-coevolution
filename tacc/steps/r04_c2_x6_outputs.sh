# v2 node step, round r04, triage addendum for c2, experiment x6 (diagnostic, not gated; written 2026-11-30): re-runs the
# recorded programs of x6a, x6d and x6b once with the harness's own run command and keeps their outputs long enough to
# compare them with the reference (tacc/steps/r04_c2_x6_outputs.py). Nothing is compiled or timed.
module load cuda/12.8 >/dev/null 2>&1
p=$(command -v ptxas)
[ "$p" = /opt/apps/cuda/12.8/bin/ptxas ] || { echo "guard: ptxas on PATH is '$p', not /opt/apps/cuda/12.8/bin/ptxas, on $(hostname): nothing run"; exit 7; }
echo "guard ok: $p on $(hostname) job $NODE_JOB_ID"
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds
$ROOT/venvs/xla/bin/python -I tacc/steps/r04_c2_x6_outputs.py
echo "## done rc=$?"
