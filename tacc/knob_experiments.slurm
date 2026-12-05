#!/bin/bash
#SBATCH -J xla_knob
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 32
#SBATCH -t 02:00:00
#SBATCH -A ASC26098
#SBATCH -o /work/11944/elliott_yl_huang/ls6/xla_a100/logs/knob.%j.out
# Triage experiments of a round (S2 to S4, references/TOOLS.md "knob or module experiment"): several
# existing-option and edited-module experiments in one GPU job. Never a gate run.
#   sbatch --export=ALL,EXP_FILE=$PWD/rounds/r01/inspect/experiments/knobs.tsv,EXP_OUT=$PWD/rounds/r01/inspect/experiments,WIDS="fam20/2x8x571x571x128/normal fam20/4x6x2048x2048x128/normal" tacc/knob_experiments.slurm
# EXP_FILE   one experiment per line, three or four columns separated by tabs:
#              <name>  <XLA DebugOptions as NAME=VALUE separated by spaces, or ->  <edited module, or ->  [notime]
#            In the module path and in the options, {family} and {shape} stand for the workload's (fam20,
#            4x6x2048x2048x128) and {out} for <EXP_OUT>/<name> (for options that name a file to write).
#            A fourth column "notime" keeps the experiment to the compile and the oracle check.
#            Lines that start with # are comments. Verify every option name in xla/xla.proto of the pinned commit.
# EXP_OUT    output directory; each experiment writes under <EXP_OUT>/<name>/
# WIDS       workloads, separated by spaces
# ONLY       names of the experiments to run, separated by spaces (default: every line of EXP_FILE)
# XLA_SNAP   v_r's snapshot (default v1); the exp side uses the same compiler with the experiment's options
# EXP_SNAP   another snapshot for the exp side (default: XLA_SNAP), for example a candidate under development
#            timed on training workloads with and without an option. Never a gate run.
# For every experiment and workload:
#   1. the exp side is compiled and checked against the oracle (--steps check, <EXP_OUT>/<name>/check);
#   2. only when its program differs from v_r's and it passed, both are timed in the same ABBA runs
#      (<EXP_OUT>/<name>/timing). An option that changes nothing costs a compile, not a timing.
# An exp compile is never seeded with v_r's autotune cache (MEASUREMENT.md section 9), so a difference in a
# tuned GEMM kernel alone can be autotune noise: read the changed kernels in the summary before the ratio.
# Resumable: a finished (experiment, workload) is skipped. About 1.5 minutes per compile and check,
# 8 minutes per timed pair.
ROOT=$WORK/xla_a100
REPO=$ROOT/repo
SNAP=$ROOT/snapshots/${XLA_SNAP:-v1}
ESNAP=$ROOT/snapshots/${EXP_SNAP:-${XLA_SNAP:-v1}}
: "${EXP_FILE:?set EXP_FILE to the list of experiments}"
: "${EXP_OUT:?set EXP_OUT to the output directory}"
: "${WIDS:?set WIDS to the workloads}"
unset OMP_NUM_THREADS
module load cuda/12.8 >/dev/null 2>&1
export CUDA_CACHE_PATH=/tmp/xla_cudacache_$SLURM_JOB_ID; mkdir -p $CUDA_CACHE_PATH   # node-local CUDA JIT cache (r04 harness_change: the lock of the shared ~/.nv/ComputeCache on NFS hung on c301-003)
PY=$ROOT/venvs/xla/bin/python
mkdir -p $EXP_OUT && cd $REPO || exit 2
[ -f $SNAP/lib/xla_cuda_plugin.so ] || { echo "no plugin in snapshot $SNAP"; exit 3; }
[ -f $ESNAP/lib/xla_cuda_plugin.so ] || { echo "no plugin in snapshot $ESNAP"; exit 3; }
[ -f $EXP_FILE ] || { echo "no experiment list $EXP_FILE"; exit 3; }
sec() { echo; echo "######## $* [$(date -u +%T)]"; }
sec "node"; hostname; nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader
echo "snapshot: $SNAP | exp snapshot: $ESNAP | experiments: $EXP_FILE | only: ${ONLY:-all} | out: $EXP_OUT"
sec "experiments"
while IFS=$'\t' read -r name flags input opt <&3; do
  case "$name" in ""|\#*) continue ;; esac
  if [ -n "$ONLY" ]; then case " $ONLY " in *" $name "*) ;; *) continue ;; esac; fi
  echo "=== $name | flags: ${flags:--} | module: ${input:--}"
  mkdir -p $EXP_OUT/$name/logs
  for w in $WIDS; do
    fam=${w%%/*}; rest=${w#*/}; shape=${rest%%/*}; kind=${w##*/}
    safe=$(echo $w | sed 's|/|__|g')
    args=(--side v1=$SNAP --side exp=$ESNAP)
    fl=${flags//\{family\}/$fam}; fl=${fl//\{shape\}/$shape}; fl=${fl//\{out\}/$EXP_OUT/$name}
    [ -n "$fl" ] && [ "$fl" != "-" ] && args+=("--exp-flags=$fl")
    if [ -n "$input" ] && [ "$input" != "-" ]; then
      f=${input//\{family\}/$fam}; f=${f//\{shape\}/$shape}
      [ -f "$f" ] || { echo "--- $w: no input module $f"; continue; }
      args+=(--exp-input "$f")
    fi
    LOG=$EXP_OUT/$name/logs/$safe.log
    $PY tools/run_workload.py $w "${args[@]}" --steps check --out $EXP_OUT/$name/check >> $LOG 2>&1 < /dev/null; echo "rc=$? (check)" >> $LOG
    st=$($PY -c "
import json, sys
try:
    i = json.load(open(sys.argv[1] + '/identity.json')); r = json.load(open(sys.argv[1] + '/run.json'))
    print(int(bool(i.get('exp_changed_vs_v1'))), int(bool(r['sides']['exp'].get('check', {}).get('passed'))))
except Exception as e:
    print('x', 'x')
" $EXP_OUT/$name/check/$safe 2>/dev/null)
    echo "--- $w: program changed, exp passed its check: $st"
    if [ "$st" = "1 1" ] && [ "$kind" = normal ] && [ "${opt:-}" != notime ]; then
      $PY tools/run_workload.py $w "${args[@]}" --steps check,time --out $EXP_OUT/$name >> $LOG 2>&1 < /dev/null; echo "rc=$? (time)" >> $LOG
    fi
    grep -a "waiting_for\|unfinished_compile_removed\|precheck_failed" $LOG | cut -c1-300 | tail -3
  done
done 3< $EXP_FILE
sec "summary"
$PY - $EXP_OUT "$ONLY" <<'PY'
import glob, json, os, statistics, sys
out, only = sys.argv[1], sys.argv[2].split()
for d in sorted(glob.glob(os.path.join(out, "*", "check", "*", "run.json"))):
    wdir = os.path.dirname(d)
    name = wdir.split(os.sep)[-3]
    if only and name not in only:
        continue
    r = json.load(open(d))
    i = json.load(open(os.path.join(wdir, "identity.json")))
    e = r["sides"]["exp"]
    chk = e.get("check") or {}
    det = chk.get("check") or {}
    row = {"experiment": name, "wid": r["wid"], "exp_compiled": e["compile_rc"] == 0, "exp_compile_s": e["compile_wall_s"],
           "exp_passed": chk.get("passed"),
           "ratio_to_bound": [round(o.get("ratio"), 3) if isinstance(o.get("ratio"), float) else o.get("ratio") for o in det.get("per_output", [])][:4] or det.get("error"),
           "changed": i.get("exp_changed_vs_v1"),
           "changed_units": [u.replace("hlo::", "h:").replace("ptx::", "p:")[:40] for u in (i.get("exp_changed_dispatches_vs_v1") or [])][:24]}
    if e.get("compile_error"):
        row["compile_error"] = str(e["compile_error"])[:400]
    t = os.path.join(out, name, "timing", os.path.basename(wdir) + "__cold.json")
    if os.path.exists(t):
        rec = json.load(open(t))
        h = rec["halves"]
        med = {s: {x: statistics.median(h[x][s]) for x in ("a", "b") if s in h[x]} for s in ("v1", "exp")}
        if med["v1"] and med["exp"]:
            row["cold_us"] = {s: round(statistics.median(h["a"][s] + h["b"][s]), 1) for s in ("v1", "exp")}
            row["speedup_v1_over_exp"] = round(row["cold_us"]["v1"] / row["cold_us"]["exp"], 4)
            row["speedup_halves"] = [round(med["v1"][x] / med["exp"][x], 4) for x in ("a", "b")]
            row["k"] = rec.get("k")
            row["clock"] = rec.get("ncu_clock_control")
    print(json.dumps(row))
PY
sec "SU usage of this job so far"; sacct -j $SLURM_JOB_ID --format=JobID,Elapsed,AllocTRES%40 -n | head -2
sec "done"
