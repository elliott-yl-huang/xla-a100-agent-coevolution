# v2 node step: keeps a node after the batch-2 smoke tests until the agent has read them and released round r02's
# pairing steps (queue names 100..899), for at most WAIT_MAX seconds (default 1800). Without it the node would take the
# next pending step at once (the informative strategy-B chain, 900, hours long) or idle out. Uses no GPU.
# Written 2026-11-27, when several node jobs began to share the step queue.
Q=$ROOT/node_queue; WAIT_MAX=${WAIT_MAX:-1800}; t=0
while [ $t -lt $WAIT_MAX ]; do
  if ls $Q/pending/[1-8][0-9][0-9]_*.sh >/dev/null 2>&1; then
    echo "released after ${t}s: $(ls $Q/pending | tr '\n' ' ')"; exit 0
  fi
  sleep 15; t=$((t + 15))
done
echo "nothing released after ${WAIT_MAX}s"
