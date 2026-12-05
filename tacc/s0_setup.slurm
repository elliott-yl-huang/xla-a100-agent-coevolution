#!/bin/bash
#SBATCH -J v2_s0
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 32
#SBATCH -t 01:00:00
#SBATCH -A ASC26098
#SBATCH -o /work/11944/elliott_yl_huang/ls6/xla_a100_v2/logs/s0.%j.out
# The GPU steps of S0 (.claude/skills/xla-coevolution/SKILL.md), each recorded under versions/v1/.
#   sbatch -t 00:50:00 tacc/s0_setup.slurm                                            # preflight, baseline of round 1, autotune noise floor
#   sbatch -t 02:00:00 --export=ALL,S0STEPS="models" tacc/s0_setup.slurm               # model-suite selection (long; resubmit until it has finished)
#   sbatch -t 01:30:00 --export=ALL,S0STEPS="model_baseline" tacc/s0_setup.slurm       # the selected models on v1
# S0STEPS   preflight baseline autotune models model_baseline   (default: the first three)
# XLA_SNAP  the snapshot of v1 (default v1)
# Before the first job, on a login node: tools/suite.py intake r01 (the round-1 workloads are read from
# rounds/r01/manifest.json). Every step can be run again: finished records are kept, never overwritten.
# The timing noise floor is its own job (tacc/timing_noise.slurm with NOISE_OUT under versions/v1/).
ROOT=$WORK/xla_a100_v2
REPO=$ROOT/repo
SNAP=$ROOT/snapshots/${XLA_SNAP:-v1}
unset OMP_NUM_THREADS
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
cd $REPO || exit 2
[ -f $SNAP/lib/xla_cuda_plugin.so ] || { echo "no plugin in snapshot $SNAP"; exit 3; }
mkdir -p versions/v1
sec() { echo; echo "######## $* [$(date -u +%T)]"; }
want() { case " ${S0STEPS:-preflight baseline autotune} " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
sec "node"; hostname; nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader; echo "snapshot: $SNAP | steps: ${S0STEPS:-preflight baseline autotune}"

# One workload on v1: its whole output goes to <out>/logs/, the log shows the result line and any wait for a lock.
run_one() {  # wid, out dir, extra arguments
  local w=$1 out=$2; shift 2
  mkdir -p $out/logs
  local log=$out/logs/$(echo $w | tr / _).log
  $PY tools/run_workload.py $w --side v1=$SNAP --out $out "$@" >> $log 2>&1; echo "rc=$?" >> $log
  grep -a -v "^rc=" $log | tail -1 | cut -c1-1200; grep -a "waiting_for\|unfinished_compile_removed" $log | cut -c1-300
}

if want preflight; then
sec "preflight"
if [ -f versions/v1/preflight.json ]; then echo "versions/v1/preflight.json exists; records are not overwritten"
else $PY tools/preflight.py --json versions/v1/preflight.json > /dev/null; echo "rc=$?"; fi
$PY - <<'PY'
import json
d = json.load(open("versions/v1/preflight.json"))
print(json.dumps({k: d.get(k) for k in ("gpu", "gpu_compute_cap", "xla_source_commit", "xla_source_is_v1", "frontend_pins_found_vs_expected",
                                        "ncu_clock_control", "problems")}, indent=1))
PY
fi

if want baseline; then
sec "baseline: every round-1 training workload on v1 (check against the oracle; normal kinds are timed)"
[ -f rounds/r01/manifest.json ] || { echo "rounds/r01/manifest.json missing: run tools/suite.py intake r01 on a login node first"; exit 4; }
WIDS=$($PY -c "
import json, sys; sys.path.insert(0, 'tools'); import ledger
print(' '.join(ledger.workload_id(e['family'], e['shape'], e['kind']) for e in json.load(open('rounds/r01/manifest.json'))['train']))")
for w in $WIDS; do echo "--- $w"; run_one $w versions/v1/baseline; done
fi

if want autotune; then
sec "autotune noise floor: each normal round-1 training workload compiled 3 times from empty caches, and once seeded"
WIDS=$($PY -c "
import json, sys; sys.path.insert(0, 'tools'); import ledger
print(' '.join(ledger.workload_id(e['family'], e['shape'], e['kind']) for e in json.load(open('rounds/r01/manifest.json'))['train'] if e['kind'] == 'normal'))")
PYTHONUNBUFFERED=1 $PY tacc/autotune_noise.py $SNAP artifacts/s0_autotune_noise versions/v1/autotune_noise.json $WIDS 2>&1 \
  | awk '!/^[WI]0/ && !/^CAPPED/ { print substr($0, 1, 900); fflush() }'
echo "rc=${PIPESTATUS[0]}"
fi

if want models; then
sec "model suite: eligibility E1 to E5 on v1 and the selection (resumable; inputs/model_suite.json is written once, at the end)"
PYTHONUNBUFFERED=1 $PY tools/models.py select --build $SNAP 2>&1 | awk '!/^[WI]0/ { print substr($0, 1, 700); fflush() }'
echo "rc=${PIPESTATUS[0]}"
ls -la inputs/model_suite.json 2>&1 | cut -c1-200
fi

if want model_baseline; then
sec "baseline: the model suite on v1, whole forward passes, with per-kernel samples"
[ -f inputs/model_suite.json ] || { echo "inputs/model_suite.json missing: the selection has not finished"; exit 5; }
WIDS=$($PY -c "
import json
print(' '.join(m.get('wid') or m['name'] for m in json.load(open('inputs/model_suite.json'))['models']))")
for w in $WIDS; do echo "--- $w"; run_one $w versions/v1/baseline --dispatches; done
fi

sec "what is recorded"; ls versions/v1 | tr '\n' ' '; echo; ls versions/v1/baseline 2>/dev/null | grep -v "^logs$" | wc -l
sec "SU usage of this job so far"; sacct -j $SLURM_JOB_ID --format=JobID,Elapsed,AllocTRES%40 -n | head -2
sec "done"
