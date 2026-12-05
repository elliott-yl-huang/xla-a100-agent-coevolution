# v2 node step, round r05 S2-S4 (written 2026-12-02; training workloads of rounds/r05/manifest.json only, no evaluation data).
# First triage item: XLA v4 fails the oracle (G4) on v2f_b2b_grouped_f16/15x2048x1024x64x128/scaled (max abs err 0.468, bound
# 0.409 = 2x torch's error, 1.145x; the normal kind passes at 0.73x with the same program, torch at 0.50x). The frontend's HLO
# rounds each layer twice (dot -> f16, then the bias add in f16: dump/*.before_optimizations.txt, %dot.30 / %add.30), where
# torch's fp16 F.linear adds the bias in cuBLASLt's epilogue before one rounding; v4 runs each problem's two GEMMs as Triton
# fusions (split-K with f32 partials for the first GEMM), the bias add after the f16 convert, as the HLO says.
#   I1 (inspect): v1 and v4 on the grouped workload (both kinds) and on the plain pair's scaled kind (v2f_b2b_gemm_f16, which v4
#      passes): does v1 fail too (a pre-existing failure, or one of v2-v4's changes)? --steps check (rounds/r05/inspect/runs)
#   X1 (existing knob): v4 with xla_gpu_enable_triton_gemm=false (xla.proto field 188 at e605e44): the dots go to cuBLAS(Lt),
#      whose bias epilogue fusion adds the bias before the rounding; does the grouped workload then pass? (--steps check,
#      rounds/r05/inspect/experiments/x1)
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds
module load cuda/12.8 >/dev/null 2>&1
p=$(command -v ptxas)
[ "$p" = /opt/apps/cuda/12.8/bin/ptxas ] || { echo "ptxas on PATH is '$p', not CUDA 12.8's: refusing to compile on $(hostname)"; exit 7; }
PY=$ROOT/venvs/xla/bin/python
V1=$ROOT/snapshots/v1; V4=$ROOT/snapshots/v4
[ -f $V1/lib/xla_cuda_plugin.so ] && [ -f $V4/lib/xla_cuda_plugin.so ] || { echo "a snapshot is missing"; exit 2; }
[ -f rounds/r05/manifest.json ] || { echo "no r05 manifest"; exit 2; }
G=(v2f_b2b_grouped_f16/15x2048x1024x64x128/scaled v2f_b2b_grouped_f16/15x2048x1024x64x128/normal)
P=(v2f_b2b_gemm_f16/81920x576x64x128/scaled)
$PY -I - "${G[@]}" "${P[@]}" <<'PYEOF' || exit 2
import json, sys
sys.path.insert(0, "tools")
import ledger
m = json.load(open("rounds/r05/manifest.json"))
train = {ledger.workload_id(e["family"], e["shape"], e["kind"]) for e in m["train"]}
bad = [w for w in sys.argv[1:] if w not in train]
if bad:
    raise SystemExit("not r05 training workloads: %s" % bad)
PYEOF
I=rounds/r05/inspect/runs; X=rounds/r05/inspect/experiments
one() {  # OUT SIDE2 FLAGS WID
  local out=$1 side2=$2 flags=$3 w=$4; mkdir -p $out/logs
  local safe=$(echo $w | sed 's|/|__|g') t0=$(date +%s); local LOG=$out/logs/$safe.log
  if [ -n "$flags" ]; then
    $PY tools/run_workload.py $w --side v1=$V1 --side $side2=$V4 "--exp-flags=$flags" --steps check --out $out >> $LOG 2>&1 < /dev/null
  else
    $PY tools/run_workload.py $w --side v1=$V1 --side $side2=$V4 --steps check --out $out >> $LOG 2>&1 < /dev/null
  fi
  echo "rc=$? (check)" >> $LOG
  echo "--- [$(basename $out)] $w (wall_s=$(( $(date +%s) - t0 ))): $(grep -a -v '^rc=' $LOG | tail -1 | cut -c1-600)"
}
echo "## I1: v1 and v4, check"
for w in "${G[@]}" "${P[@]}"; do one $I vr "" $w; done
echo "## X1: v4 with xla_gpu_enable_triton_gemm=false, check"
for w in "${G[@]}"; do one $X/x1 exp xla_gpu_enable_triton_gemm=false $w; done
echo "## done"
