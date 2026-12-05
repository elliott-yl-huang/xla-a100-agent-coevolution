#!/bin/bash
#SBATCH -J v2_node
#SBATCH -p gpu-a100
#SBATCH -N 1
#SBATCH -n 128
#SBATCH -t 16:00:00
#SBATCH -A ASC26098
#SBATCH -o /work/11944/elliott_yl_huang/ls6/xla_a100_v2/logs/node.%j.out
# Holds one A100 node for the v2 run (the user's request of 2026-11-26) and runs the step scripts that
# the agent drops into $Q/pending/, ONE AT A TIME, in file-name order, in the foreground:
#   - a step is a bash script; it runs with the repository as working directory and STEP_NAME,
#     NODE_JOB_ID and ROOT set; heavy commands inside it go through tools/capped.sh as in any job;
#   - its output goes to $Q/logs/<step>.log, its exit code to $Q/done/<step>.rc, and the journal
#     $Q/journal gets one start and one end line per step (UTC);
#   - steps never run in parallel on one node, so a timing never overlaps a build or another timing (CLAUDE.md);
#   - several node jobs may share one $Q (added 2026-11-27, on the user's request to hold GPUs for the longest time
#     and keep iterating): each takes the next step by renaming it into $Q/running/ (atomic on $WORK, so a step runs
#     on one node only); every ratio is formed inside one ABBA run on one node (MEASUREMENT.md), so a workload's sides
#     stay together; steps that read each other's results go into ONE step script, or they could run on two nodes at once;
#   - the job ends when $Q/STOP exists (whichever job sees it first) or $Q/STOP_<its job id> exists (after the current
#     step), after IDLE_MAX seconds without a step, when HB_MAX > 0 and both the agent's heartbeat ($Q/HEARTBEAT,
#     touched by its watcher on the Mac) is older than HB_MAX seconds and no step ran for 10 minutes (the agent is
#     gone: a held node is not left idle to its limit), or at the time limit. scancel ends it at once;
#   - PRECHECK=<script> (optional, added 2026-11-28): runs once before the first step (log $Q/logs/precheck_job<id>.log);
#     if it fails, the job ends without taking a step (used for a machine type that has not run the stack yet).
# Queue gpu-a100: a full node, 3 x A100 40 GB, 128 cores, charged 3 SU per node-hour. Also submitted to gpu-a100-small
# (one A100 virtual machine, 32 cores) with -p gpu-a100-small -n 32 on the sbatch command line.
ROOT=$WORK/xla_a100_v2
Q=${Q:-$ROOT/node_queue}
IDLE_MAX=${IDLE_MAX:-10800}
HB_MAX=${HB_MAX:-0}
mkdir -p $Q/pending $Q/running $Q/done $Q/logs
unset OMP_NUM_THREADS
module load cuda/12.8 >/dev/null 2>&1
echo "node $(hostname) job $SLURM_JOB_ID start $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=index,name,compute_cap,driver_version,memory.total --format=csv,noheader
echo "cores: $(nproc --all)"; free -g | sed -n 2p
echo "$(date -u +%FT%TZ) node_up job=$SLURM_JOB_ID host=$(hostname)" >> $Q/journal
if [ -n "$PRECHECK" ]; then
  echo "$(date -u +%FT%TZ) precheck_start job=$SLURM_JOB_ID $PRECHECK" >> $Q/journal
  ( cd $ROOT/repo && STEP_NAME=precheck_job$SLURM_JOB_ID NODE_JOB_ID=$SLURM_JOB_ID ROOT=$ROOT bash $PRECHECK ) > $Q/logs/precheck_job$SLURM_JOB_ID.log 2>&1
  rc=$?
  echo "$(date -u +%FT%TZ) precheck_end job=$SLURM_JOB_ID rc=$rc" >> $Q/journal
  if [ $rc -ne 0 ]; then
    echo "precheck failed (rc $rc): this node takes no step"
    echo "$(date -u +%FT%TZ) node_down job=$SLURM_JOB_ID (precheck failed)" >> $Q/journal
    exit 3
  fi
fi
idle=0
while true; do
  if [ -f $Q/STOP ]; then echo "$(date -u +%FT%TZ) stop_file job=$SLURM_JOB_ID" >> $Q/journal; rm -f $Q/STOP; break; fi
  if [ -f $Q/STOP_$SLURM_JOB_ID ]; then echo "$(date -u +%FT%TZ) stop_file job=$SLURM_JOB_ID" >> $Q/journal; rm -f $Q/STOP_$SLURM_JOB_ID; break; fi
  next=$(ls $Q/pending/*.sh 2>/dev/null | sort | head -1)
  if [ -z "$next" ]; then
    sleep 20; idle=$((idle + 20))
    if [ $idle -ge $IDLE_MAX ]; then echo "$(date -u +%FT%TZ) idle_exit job=$SLURM_JOB_ID after ${idle}s" >> $Q/journal; break; fi
    if [ $HB_MAX -gt 0 ] && [ $idle -ge 600 ]; then
      hb=$(( $(date +%s) - $(stat -c %Y $Q/HEARTBEAT 2>/dev/null || echo 0) ))
      if [ $hb -ge $HB_MAX ]; then echo "$(date -u +%FT%TZ) heartbeat_exit job=$SLURM_JOB_ID heartbeat_age=${hb}s idle=${idle}s" >> $Q/journal; break; fi
    fi
    continue
  fi
  idle=0
  name=$(basename $next .sh)
  mv $next $Q/running/$name.sh || continue
  echo "$(date -u +%FT%TZ) start $name job=$SLURM_JOB_ID" >> $Q/journal
  t0=$(date +%s)
  ( cd $ROOT/repo && STEP_NAME=$name NODE_JOB_ID=$SLURM_JOB_ID ROOT=$ROOT bash $Q/running/$name.sh ) > $Q/logs/$name.log 2>&1
  rc=$?
  echo $rc > $Q/done/$name.rc
  mv $Q/running/$name.sh $Q/done/$name.sh
  echo "$(date -u +%FT%TZ) end $name rc=$rc wall_s=$(( $(date +%s) - t0 )) job=$SLURM_JOB_ID" >> $Q/journal
done
echo "$(date -u +%FT%TZ) node_down job=$SLURM_JOB_ID" >> $Q/journal
sacct -j $SLURM_JOB_ID --format=JobID,Elapsed,AllocTRES%40 -n | head -2
