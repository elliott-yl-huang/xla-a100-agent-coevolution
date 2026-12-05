#!/bin/bash
#SBATCH -J xla_cdiag
#SBATCH -p gpu-a100-dev
#SBATCH -N 1
#SBATCH -n 32
#SBATCH -t 00:40:00
#SBATCH -A ASC26098
#SBATCH -o /work/11944/elliott_yl_huang/ls6/xla_a100/logs/cdiag.%j.out
# Diagnosis of a stalled compile after a gate run (tacc/compile_diag.py), one compile at a time on the
# node. Nothing here is a gate record.
#   sbatch --export=ALL,SIDE=/abs/snapshot,RUNS_DIR=/abs/runs,OUT=/abs/out,PLAN=/abs/plan.txt tacc/compile_diag.slurm
# Each plan line is "tag wid [K=V]": the side's compile of the workload's MLIR (from RUNS_DIR/<wid>/run.json),
# seeded with the autotune results the gate run gave the cand side, with an optional environment override.
# @NODELOCAL@ in a value becomes a fresh directory on the node's local disk, removed at the end.
# VERIFY_SIDE=1 first reads every file of SIDE and checks it against the snapshot's SHA256SUMS.
ROOT=$WORK/xla_a100
REPO=$ROOT/repo
: "${SIDE:?set SIDE}"; : "${RUNS_DIR:?set RUNS_DIR}"; : "${OUT:?set OUT}"; : "${PLAN:?set PLAN}"
unset OMP_NUM_THREADS
PY=$ROOT/venvs/xla/bin/python
LOCAL=/tmp/xla_cdiag_$SLURM_JOB_ID
mkdir -p $OUT $LOCAL && cd $REPO || exit 2
sec() { echo; echo "######## $* [$(date -u +%T)]"; }
cache() { ls -la --time-style=+%FT%T ~/.nv/ComputeCache/index; find ~/.nv/ComputeCache -type f | wc -l; }
sec "node"; hostname; nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader
sec "JIT cache before"; cache
if [ -n "${VERIFY_SIDE:-}" ]; then
  # Read every file of the side from the file system and check it against its SHA256SUMS (600 s limit).
  sec "read and verify the side's files"
  ( cd $SIDE && /usr/bin/time -f "wall_s=%e" timeout 600 sha256sum -c SHA256SUMS; echo "rc=$?" ) 2>&1
fi
while read -r tag wid kv; do
  [ -z "$tag" ] && continue
  sec "$tag $wid $kv"
  safe=$(echo $wid | sed "s:/:__:g")
  mlir=$($PY -c "import json,sys;print(json.load(open(sys.argv[1]))['mlir'])" $RUNS_DIR/$safe/run.json)
  seed=$($PY -c "import json,sys;k=json.load(open(sys.argv[1]))['sides']['cand']['autotune_seed'];print(k[:32] if k else '')" $RUNS_DIR/$safe/run.json)
  args=()
  [ -n "$seed" ] && args+=(--seed-autotune $REPO/artifacts/compile/$seed/program/autotune)
  [ -n "$kv" ] && args+=(--env "${kv//@NODELOCAL@/$LOCAL/$tag}") && mkdir -p $LOCAL/$tag
  $PY tacc/compile_diag.py $SIDE $mlir $OUT --tag $tag --timeout ${TIMEOUT:-360} "${args[@]}"; echo "rc=$?"
  [ -d $LOCAL/$tag ] && { echo "node-local dir $LOCAL/$tag:"; find $LOCAL/$tag -type f | wc -l; }
done < $PLAN
sec "JIT cache after"; cache
rm -rf $LOCAL
sec "done"
