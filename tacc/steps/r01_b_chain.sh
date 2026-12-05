# v2 node step: round r01's strategy-B experiments, steps 094b (X2c rest), 094c (X2e) and 095 (X2d), in that order on
# ONE node, because each reads the results of the one before. Informative only: the user chose strategy A alone and
# deferred B (2026-11-27). Since several node jobs share the step queue (2026-11-27), the three run inside this one
# step, queued behind round r02's pairing; each keeps its own name, log ($Q/logs), exit code ($Q/done) and journal lines.
Q=$ROOT/node_queue
for s in 094b_r01_x2c_rest 094c_r01_x2e_seeded 095_r01_x2d_c1_with_flag_identity; do
  if [ -f $Q/done/$s.rc ]; then echo "$s: done before (rc $(cat $Q/done/$s.rc))"; continue; fi
  echo "$(date -u +%FT%TZ) start $s job=$NODE_JOB_ID (inside $STEP_NAME)" >> $Q/journal
  t0=$(date +%s)
  ( STEP_NAME=$s bash $Q/chained/$s.sh ) > $Q/logs/$s.log 2>&1
  rc=$?
  echo $rc > $Q/done/$s.rc
  echo "$(date -u +%FT%TZ) end $s rc=$rc wall_s=$(( $(date +%s) - t0 )) job=$NODE_JOB_ID" >> $Q/journal
  echo "$s rc=$rc wall_s=$(( $(date +%s) - t0 ))"
  [ $rc -eq 0 ] || { echo "stopping the chain after $s"; exit $rc; }
done
