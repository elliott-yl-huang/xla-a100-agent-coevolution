# v2 node step, round r04 S7 (written 2026-11-30): the M5 noise rule (references/MERGE_GATE.md section 3, rule 3) for
# candidate c1. The gate flagged one changed workload of the round evaluation set, v2e_gemm_s8s32/32x192x864x1x0x0/normal:
# t_cand / t_vr = 1.213 and 1.212 in the two cold ABBA halves (12.0 and 12.06 us against 14.56 and 14.62 us; the same
# against v1, whose program is v3's), warm 1.156. v3 runs one kInput multiply-reduce fusion; the candidate runs the
# folded s8 dot as a Triton GEMM fusion with split-K 2 (s32[2,192,32]) and a kLoop reduce over the split (k = 2).
# Part 1 (gated): re-measure it in a fresh ABBA run with the gate's three sides and records directory
# (tools/run_workload.py --remeasure -> candidates/c1/runs/remeasure/; tools/gate_collect.py copies it).
# Part 2 (explanation, not gated; compile only, nothing timed): what XLA's autotuner measured for the folded dot's
# candidates (Triton configurations with and without split-K, cuBLAS), from a fresh-autotune compile of the same
# workload by the candidate with XLA's autotune log (xla_dump_autotune_logs_to, xla.proto 576; text when the name ends
# in .txt) -> candidates/c1/m5_explain/.
# Part 3 (diagnostic, not gated): tacc/steps/r04_c1_m2_diag.sh's re-run of the two candidate check runs that hit the
# run limit, on this node (the same step is dropped for the other held nodes).
module load cuda/12.8 >/dev/null 2>&1
p=$(command -v ptxas)
[ "$p" = /opt/apps/cuda/12.8/bin/ptxas ] || { echo "guard: ptxas on PATH is '$p', not /opt/apps/cuda/12.8/bin/ptxas, on $(hostname): nothing run"; exit 7; }
echo "guard ok: $p on $(hostname) job $NODE_JOB_ID"
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds
PY=$ROOT/venvs/xla/bin/python
V1=$ROOT/snapshots/v1; VR=$ROOT/snapshots/v3; CS=$ROOT/snapshots/r04-c1-gate
for s in $V1 $VR $CS; do [ -f $s/lib/xla_cuda_plugin.so ] || { echo "missing snapshot $s"; exit 2; }; done
C=rounds/r04/candidates/c1
W=v2e_gemm_s8s32/32x192x864x1x0x0/normal
safe=$(echo $W | sed 's|/|__|g')
[ -f $C/runs/$safe/run.json ] || { echo "no gate record for $W"; exit 3; }
echo "## part 1: re-measure (fresh ABBA run, gate sides)"
t0=$(date +%s)
$PY tools/run_workload.py $W --side v1=$V1 --side vr=$VR --side cand=$CS --steps check,time --remeasure --out $C/runs >> $C/gate_logs/$safe.log 2>&1 < /dev/null
echo "rc=$? (remeasure)" >> $C/gate_logs/$safe.log
echo "--- remeasure $(tail -1 $C/gate_logs/$safe.log) wall_s=$(( $(date +%s) - t0 ))"
$PY -I - $C/runs/remeasure $safe <<'PYEOF'
import glob, json, os, statistics, sys
d, safe = sys.argv[1], sys.argv[2]
for p in sorted(glob.glob(os.path.join(d, safe + "__*.json"))):
    t = json.load(open(p))
    h = t["halves"]
    med = {s: [statistics.median(h[x][s]) for x in ("a", "b")] for s in h["a"]}
    print(os.path.basename(p), "cand/vr halves", [round(med["cand"][k] / med["vr"][k], 4) for k in range(2)],
          "cand/v1", [round(med["cand"][k] / med["v1"][k], 4) for k in range(2)],
          "us", {s: [round(x, 2) for x in v] for s, v in med.items()}, "k", t.get("k"), "clock", t.get("ncu_clock_control"))
PYEOF
echo "## part 2: autotune log of a fresh candidate compile (compile only)"
X=$C/m5_explain; mkdir -p $X/logs $X/autotune_logs
ATL=$(pwd)/$X/autotune_logs/cand__$safe.txt
if [ -e $ATL ]; then echo "$ATL exists; not overwritten"; else
  t0=$(date +%s)
  $PY tools/run_workload.py $W --side v1=$V1 --side exp=$CS "--exp-flags=xla_dump_autotune_logs_to=$ATL" --steps compile --out $X/cand >> $X/logs/cand__$safe.log 2>&1 < /dev/null
  echo "--- [cand] compile rc=$? wall_s=$(( $(date +%s) - t0 )) log $(ls -l $ATL 2>&1 | awk '{print $5}') bytes"
fi
echo "## part 3: diagnostic re-run of the two run-limit checks (not gated)"
bash tacc/steps/r04_c1_m2_diag.sh
echo "## done"
