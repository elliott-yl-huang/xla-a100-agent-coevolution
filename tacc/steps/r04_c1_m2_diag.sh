# v2 node step, round r04 S7 (written 2026-11-30): diagnostic, NOT a gate step. The two candidate check runs of c1's
# gate that hit the 1800 s run limit on programs identical to v3's (node c303-003): re-run each workload's v3 check and
# candidate check on the node where this step lands (tacc/steps/r04_c1_m2_diag.py, the harness's own check function,
# run limit 600 s, new records under candidates/c1/m2_diag/), after a short GPU health read-out. Dropped once per held
# node, so that one copy runs on c303-003 and the others on other nodes. Nothing is compiled or timed.
module load cuda/12.8 >/dev/null 2>&1
p=$(command -v ptxas)
[ "$p" = /opt/apps/cuda/12.8/bin/ptxas ] || { echo "guard: ptxas on PATH is '$p', not /opt/apps/cuda/12.8/bin/ptxas, on $(hostname): nothing run"; exit 7; }
echo "guard ok: $p on $(hostname) job $NODE_JOB_ID"
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds
echo "## GPU 0 health"
nvidia-smi -i 0 --query-gpu=name,pci.bus_id,driver_version,temperature.gpu,clocks.sm,clocks_throttle_reasons.active,memory.used --format=csv
nvidia-smi -i 0 -q -d ECC,ROW_REMAPPER,PAGE_RETIREMENT 2>&1 | grep -i -E "volatile|aggregate|pending|failure|uncorr|sram|dram|remapp" | head -30
dmesg 2>&1 | grep -i -E "xid|nvrm" | tail -5
echo "## re-run (v3 check, then candidate check, per workload)"
$ROOT/venvs/xla/bin/python -I tacc/steps/r04_c1_m2_diag.py 600
echo "## done rc=$?"
