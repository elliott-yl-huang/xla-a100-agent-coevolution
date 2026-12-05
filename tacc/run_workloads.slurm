#!/bin/bash
#SBATCH -J xla_run
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 32
#SBATCH -t 01:00:00
#SBATCH -A ASC26098
#SBATCH -o /work/11944/elliott_yl_huang/ls6/xla_a100/logs/run.%j.out
# Run tools/run_workload.py for a list of workloads in one GPU job, one workload at a time.
#   sbatch --export=ALL,WIDS="fam11/3x8x233x233x128/normal fam20/1x8x139x139x128/normal",SIDES="v1=v1-stock",STEPS=check,RUN_OUT=/abs/dir tacc/run_workloads.slurm
#   sbatch --export=ALL,WIDS_FILE=/abs/wids.txt,SIDES="vr=v1 cand=v1-stock",RUN_OUT=/abs/dir tacc/run_workloads.slurm   # source build against the stock plugin
# WIDS       workloads, separated by spaces; or WIDS_FILE with one per line
# SIDES      name=snapshot pairs (v1, vr, cand, exp); a snapshot is a name under $ROOT/snapshots or an absolute path
# STEPS      run_workload.py --steps (default check,time). sbatch --export splits at commas, so only a
#            single step can be passed this way (STEPS=check, STEPS=compile); leave it unset for the default
# EXTRA      further arguments for run_workload.py (for example --fresh-autotune, --aa, --dispatches)
# RUN_OUT    output directory (default: a validation directory outside the repository; for a round, a
#            directory under $REPO/rounds/rNN/)
# Set the time limit with sbatch -t: about 4 minutes per timed workload and side, 1 minute for a check alone.
ROOT=$WORK/xla_a100
REPO=$ROOT/repo
OUT=${RUN_OUT:-$ROOT/validation/$SLURM_JOB_ID/runs}
STEPS=${STEPS:-check,time}
unset OMP_NUM_THREADS
module load cuda/12.8 >/dev/null 2>&1
export CUDA_CACHE_PATH=/tmp/xla_cudacache_$SLURM_JOB_ID; mkdir -p $CUDA_CACHE_PATH   # node-local CUDA JIT cache (r04 harness_change: the lock of the shared ~/.nv/ComputeCache on NFS hung on c301-003)
PY=$ROOT/venvs/xla/bin/python
mkdir -p $OUT/logs && cd $REPO
[ -n "$WIDS_FILE" ] && WIDS=$(cat $WIDS_FILE)
[ -n "$WIDS" ] && [ -n "$SIDES" ] || { echo "set WIDS (or WIDS_FILE) and SIDES"; exit 2; }
ARGS=""
for s in $SIDES; do
  n=${s%%=*}; b=${s#*=}
  case $b in /*) ;; *) b=$ROOT/snapshots/$b ;; esac
  [ -f $b/lib/xla_cuda_plugin.so ] || { echo "no plugin in snapshot $b"; exit 3; }
  ARGS="$ARGS --side $n=$b"
done
sec() { echo; echo "######## $* [$(date -u +%T)]"; }
sec "node"; hostname; nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader
echo "sides:$ARGS | steps: $STEPS | extra: $EXTRA | out: $OUT"
sec "workloads"
TAG=$($PY -c "import sys; sys.path.insert(0, 'tools'); from harness import common as C; print(C.FRONTEND_TAG)")
for w in $WIDS; do
  echo "--- $w"
  case $w in model/L3_*/h*)   # a whole model is exported and given its oracle once (tools/models.py prepare)
    n=${w#model/L3_}; n=${n%%/*}; h=${w##*/h}
    [ -f artifacts/models/$TAG/L3_$n/h$h/case.json ] || JAX_PLATFORMS=cpu $PY -I tools/models.py prepare $n --halvings $h 2>&1 | grep -v "^W0\|^I0" | tail -1 | cut -c1-300 ;;
  esac
  # the tool's whole output (its stderr says when it waited for another job's cache entry) is kept; the log shows the result line
  LOG=$OUT/logs/$(echo $w | tr / _).log
  $PY tools/run_workload.py $w $ARGS --steps $STEPS $EXTRA --out $OUT >> $LOG 2>&1; echo "rc=$?" >> $LOG
  grep -a -v "^rc=" $LOG | tail -1 | cut -c1-1500; grep -a "waiting_for\|unfinished_compile_removed" $LOG | cut -c1-300
done
sec "summary"
$PY - $OUT <<'PY'
import glob, json, os, sys
for p in sorted(glob.glob(os.path.join(sys.argv[1], "*", "run.json"))):
    r = json.load(open(p))
    i = json.load(open(os.path.join(os.path.dirname(p), "identity.json")))
    row = {"wid": r["wid"]}
    for s, v in r["sides"].items():
        c = v.get("check") or {}
        d = c.get("check") or {}
        at = v.get("autotune") or {}
        row[s] = {"compiled": v["compile_rc"] == 0, "passed": c.get("passed"), "compile_s": v["compile_wall_s"],
                  "autotune": {"seeded": at.get("autotune_seeded_files"), "tuned_here": at.get("autotune_tuned_here")},
                  "detail": {k: d[k] for k in ("rel_frobenius", "max_ratio_to_bound", "error") if k in d} or [o.get("ratio") for o in d.get("per_output", [])][:4]}
    row["identity"] = {k: v for k, v in i.items() if k.startswith(("changed", "program_identical", "exp_changed", "exp_program_identical"))}
    row["timing"] = r["timing"].get("records") or r["timing"].get("skipped")
    print(json.dumps(row))
PY
sec "SU usage of this job so far"; sacct -j $SLURM_JOB_ID --format=JobID,Elapsed,AllocTRES%40 -n | head -2
sec "done"
