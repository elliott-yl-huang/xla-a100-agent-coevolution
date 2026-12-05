# v2 S0 on the v2 node: unit tests and the preflight of this node against the pinned v1 (records under versions/v1/, never overwritten)
PY=$ROOT/venvs/xla/bin/python
export CUDA_VISIBLE_DEVICES=0
echo "## unit tests"; $PY -m unittest discover -s tools/tests 2>&1 | tail -3
echo "## preflight"
OUT=versions/v1/preflight_v2_node_$NODE_JOB_ID.json
[ -f $OUT ] && echo "$OUT exists" || $PY tools/preflight.py --json $OUT > /dev/null; echo "rc=$?"
$PY - $OUT <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(json.dumps({k: d.get(k) for k in ("gpu", "gpu_compute_cap", "driver", "xla_source_commit", "xla_source_is_v1", "frontend_pins_found_vs_expected", "ncu_clock_control", "problems")}, indent=1))
PY
