# v2 node step, round r03 S7 (written 2026-11-29): the M5 noise rule (references/MERGE_GATE.md section 3, rule 3) for
# candidate c1. The gate flagged one workload of the cumulative suite, v2c_dgrad3d_f16f32/3x32x28x28x32x256x3x3x3x1x1/
# normal: t_cand / t_vr = 1.0724 and 1.0723 in the two ABBA halves (the same against v1, whose program is v3's).
# Part 1 (gated): re-measure it in a fresh ABBA run with the gate's three sides and records directory
# (tools/run_workload.py --remeasure -> candidates/c1/runs/remeasure/; tools/gate_collect.py copies it).
# Part 2 (explanation, not gated; compile only, nothing timed): which cuDNN engines XLA's autotuner tried for the
# convolution, from fresh-autotune compiles of the same workload by v3 and by the candidate with XLA's autotune log
# (xla_dump_autotune_logs_to, xla.proto 576; text when the name ends in .txt) -> candidates/c1/m5_explain/. In the gate,
# v3's program ran the dgrad in sm80_xmma_dgrad_implicit_gemm_indexed_..._tilesize256x32x32 (449.0 us, NCDHW operands,
# cuDNN's conversions around it) and the candidate's in sm80_xmma_dgrad_implicit_gemm_..._tilesize64x32x64 (657.4 us,
# NDHWC, no conversions).
module load cuda/12.8 >/dev/null 2>&1
p=$(command -v ptxas)
[ "$p" = /opt/apps/cuda/12.8/bin/ptxas ] || { echo "guard: ptxas on PATH is '$p', not /opt/apps/cuda/12.8/bin/ptxas, on $(hostname): nothing run"; exit 7; }
echo "guard ok: $p on $(hostname)"
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds
PY=$ROOT/venvs/xla/bin/python
V1=$ROOT/snapshots/v1; VR=$ROOT/snapshots/v3; CS=$ROOT/snapshots/r03-c1-gate
for s in $V1 $VR $CS; do [ -f $s/lib/xla_cuda_plugin.so ] || { echo "missing snapshot $s"; exit 2; }; done
C=rounds/r03/candidates/c1
W=v2c_dgrad3d_f16f32/3x32x28x28x32x256x3x3x3x1x1/normal
safe=$(echo $W | sed 's|/|__|g')
[ -f $C/runs/$safe/run.json ] || { echo "no gate record for $W"; exit 3; }
echo "## part 1: re-measure (fresh ABBA run, gate sides)"
t0=$(date +%s)
$PY tools/run_workload.py $W --side v1=$V1 --side vr=$VR --side cand=$CS --steps check,time --remeasure --out $C/runs >> $C/gate_logs/$safe.log 2>&1 < /dev/null
echo "rc=$? (remeasure)" >> $C/gate_logs/$safe.log
echo "--- remeasure rc=$(tail -1 $C/gate_logs/$safe.log) wall_s=$(( $(date +%s) - t0 ))"
$PY -I - $C/runs/remeasure $safe <<'PYEOF'
import glob, json, os, statistics, sys
d, safe = sys.argv[1], sys.argv[2]
for p in sorted(glob.glob(os.path.join(d, safe + "__*.json"))):
    t = json.load(open(p))
    h = t["halves"]
    med = {s: [statistics.median(h[x][s]) for x in ("a", "b")] for s in h["a"]}
    print(os.path.basename(p), "cand/vr halves", [round(med["cand"][k] / med["vr"][k], 4) for k in range(2)],
          "cand/v1", [round(med["cand"][k] / med["v1"][k], 4) for k in range(2)],
          "us", {s: [round(x, 1) for x in v] for s, v in med.items()}, "clock", t.get("ncu_clock_control"))
PYEOF
echo "## part 2: autotune logs of fresh compiles (compile only)"
X=$C/m5_explain; mkdir -p $X/logs $X/autotune_logs
for s in v3 cand; do
  snap=$VR; [ $s = cand ] && snap=$CS
  ATL=$(pwd)/$X/autotune_logs/${s}__$safe.txt
  [ -e $ATL ] && { echo "$ATL exists; not overwritten"; exit 4; }
  t0=$(date +%s)
  $PY tools/run_workload.py $W --side v1=$V1 --side exp=$snap "--exp-flags=xla_dump_autotune_logs_to=$ATL" --steps compile --out $X/$s >> $X/logs/${s}__$safe.log 2>&1 < /dev/null
  echo "--- [$s] compile rc=$? wall_s=$(( $(date +%s) - t0 )) log $(ls -l $ATL 2>&1 | awk '{print $5}') bytes"
done
echo "## done"
