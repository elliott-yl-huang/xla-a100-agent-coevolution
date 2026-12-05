#!/bin/bash
# Keeps the two copies of this repository in step: the one on the user's machine, where the agent
# edits code, skills and documents, and the one on Lonestar6, where the tools run and write the
# experiment's records (references/TACC.md section 7).
#
#   tacc/sync.sh push            code, config, inputs, skills, documents: here -> cluster (with --delete),
#                                never touching the record directories or the cluster's environment file
#   tacc/sync.sh pull            records: cluster -> here (STATE.json, versions/, rounds/, suite/, final/,
#                                known_regressions.json, inputs/model_suite.json, which S0 writes on the
#                                cluster); nothing is deleted, and a file that is newer here is kept.
#                                ncu's binary reports (*.ncu-rep, 0.5 to 15 MB each) stay on the cluster:
#                                the CSV pages exported from them come along and hold every metric
#   tacc/sync.sh put <path>...   single files or directories of records written here (a diagnosis, a
#                                proposal, the usage ledger): here -> cluster, nothing deleted
#
# Every call first asks the local control socket whether the shared login connection exists
# (ssh -O check contacts nobody); without it nothing is attempted (TACC.md section 6).
set -u
HOST=${XLA_SSH_HOST:-ls6}
# v2 has its own cluster tree; v1's is .../xla_a100/repo and must never be a target of this copy
REMOTE=${XLA_REMOTE_REPO:-/work/11944/elliott_yl_huang/ls6/xla_a100_v2/repo}
case "$REMOTE" in */xla_a100/repo|*/xla_a100/repo/) echo "refusing: $REMOTE is v1's tree" >&2; exit 2 ;; esac
cd "$(dirname "$0")/.." || exit 2
[ -f CLAUDE.md ] && [ -d tools ] || { echo "not the repository root: $PWD" >&2; exit 2; }
ssh -O check "$HOST" 2>/dev/null || { echo "no shared connection to $HOST: nothing synced" >&2; exit 3; }
RSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
RECORDS=(STATE.json versions rounds suite final known_regressions.json heldout)

case "${1:-}" in
  push)
    ex=(--exclude /.git --exclude artifacts --exclude config/environment.json --exclude __pycache__ --exclude .DS_Store
        --exclude third_party/kernel_refs/cutlass --exclude third_party/kernel_refs/flash-attention
        --exclude third_party/kernel_refs/KernelBench)
    for r in "${RECORDS[@]}"; do ex+=(--exclude "/$r"); done
    ex+=(--exclude /inputs/model_suite.json)
    rsync -a --delete "${ex[@]}" -e "$RSH" ./ "$HOST:$REMOTE/"
    ;;
  pull)
    inc=()
    for r in "${RECORDS[@]}"; do inc+=(--include "/$r" --include "/$r/***"); done
    inc+=(--include /inputs/ --include /inputs/model_suite.json)
    rsync -a --update --exclude __pycache__ --exclude '*.ncu-rep' "${inc[@]}" --exclude '*' -e "$RSH" "$HOST:$REMOTE/" ./
    ;;
  put)
    shift
    [ $# -ge 1 ] || { echo "put needs at least one path" >&2; exit 2; }
    for p in "$@"; do
      case "$p" in /*|*..*) echo "give paths relative to the repository root: $p" >&2; exit 2 ;; esac
      [ -e "$p" ] || { echo "no such path: $p" >&2; exit 2; }
    done
    rsync -a -R -e "$RSH" "$@" "$HOST:$REMOTE/"
    ;;
  *)
    sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
