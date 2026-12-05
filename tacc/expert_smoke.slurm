#!/bin/bash
#SBATCH -J v2_smoke
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 32
#SBATCH -t 00:10:00
#SBATCH -A ASC26098
#SBATCH -o /work/11944/elliott_yl_huang/ls6/xla_a100_v2/logs/smoke.%j.out
# After an expert has been built or wired (gate G1), before a pairing job is spent on it: does every
# side of the family load and pass the float64 oracle on one workload? Correctness only. Nothing is
# timed, XLA is not run, and no pairing record is written, so this reads no pairing result.
#   sbatch --export=ALL,WID=fam20/1x8x139x139x128/normal tacc/expert_smoke.slurm
# The workload's case must exist already (any earlier run of the workload makes it).
ROOT=$WORK/xla_a100_v2
REPO=$ROOT/repo
: "${WID:?set WID to one training workload of the family}"
unset OMP_NUM_THREADS
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
PYM=$ROOT/venvs/main/bin/python
EB=$ROOT/expert_builds
OUT=$ROOT/validation/$SLURM_JOB_ID/expert_smoke
mkdir -p $OUT && cd $REPO || exit 2
sec() { echo; echo "######## $* [$(date -u +%T)]"; }
sec "node"; hostname; nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader
FAM=${WID%%/*}
CASE=$($PY -c "import sys; sys.path.insert(0, 'tools'); from harness import common as C; import os; print(os.path.join(C.ART, 'cases', C.safe('$WID')))")
[ -f $CASE/case.json ] || { echo "no case for $WID at $CASE: run the workload once first"; exit 3; }
sec "sides of $FAM"
$PYM -I tools/harness/ref_side.py list $FAM --expert-builds $EB | cut -c1-1500
SIDES=$($PYM -I tools/harness/ref_side.py list $FAM --expert-builds $EB | $PY -c "import json, sys; print(' '.join(json.loads(sys.stdin.read().strip().splitlines()[-1])['sides']))")
N=$($PY -c "import json; print(len(json.load(open('$CASE/case.json'))['outputs']))")
sec "each side against the oracle on $WID"
for s in $SIDES; do
  P=$OUT/${s}_out
  $PYM -I tools/harness/ref_side.py run $FAM $s $CASE $P --expert-builds $EB > $OUT/$s.run.log 2>&1; rc=$?
  if [ $rc -ne 0 ]; then echo "{\"side\": \"$s\", \"ran\": false, \"error\": \"$(grep -a -v '^$' $OUT/$s.run.log | tail -1 | tr -d '\"\\\\' | cut -c1-300)\"}"; continue; fi
  outs=""; for i in $(seq 0 $((N - 1))); do outs="$outs $P$i.bin"; done
  chk=$($PYM -I tools/harness/check.py $CASE $outs 2>&1 | grep -a "^{" | tail -1)
  echo "{\"side\": \"$s\", \"ran\": true, \"check\": ${chk:-null}}" | cut -c1-900
  rm -f $outs
done
sec "done"
