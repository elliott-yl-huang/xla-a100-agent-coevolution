# v2 node pre-check (tacc/v2_node.slurm, PRECHECK=tacc/steps/node_check.sh): before a node takes any step from the shared
# queue, check that run v2's stack works on its machine type. Written 2026-11-28 for the first gpu-a100-small node: those
# virtual machines have an older CPU instruction set, and round 2's FlashAttention-3 module and CUTLASS conv libraries had
# only run on gpu-a100 nodes. Two of the batch-2 smoke workloads go through tools/pair.py (XLA v2 compile and oracle, every
# expert and vendor side, ABBA timing with ncu) into validation/v2_node_check/job<id>/ (not round data). The check fails
# when XLA fails G3 or G4, or when a side that passed in the gpu-a100 node's smoke test (validation/v2_smoke_*) does not
# pass here; the runner then ends the job before it takes a step.
# Added 2026-11-29: the check also fails when `module load cuda/12.8` leaves no /opt/apps/cuda/12.8 ptxas on PATH. On node
# c302-004 Lmod is broken, the load failed silently, and XLA compiled with the venv's ptxas 12.9 (PTX .version 8.8 instead
# of 8.7), which the gate's identity check reads as a changed program (round r03 ledger, harness_mistake 20:06Z).
export CUDA_VISIBLE_DEVICES=0 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds CUDA_HOME=/opt/apps/cuda/12.8
module load cuda/12.8 >/dev/null 2>&1
p=$(command -v ptxas)
[ "$p" = /opt/apps/cuda/12.8/bin/ptxas ] || { echo "CHECK FAILED: ptxas on PATH after module load cuda/12.8 is '$p', not /opt/apps/cuda/12.8/bin/ptxas, on $(hostname)"; exit 1; }
echo "ptxas: $p ($(ptxas --version | tail -1))"
PY=$ROOT/venvs/xla/bin/python
OUT=$ROOT/validation/v2_node_check/job$NODE_JOB_ID/pairing; mkdir -p $OUT/logs
echo "host $(hostname), $(nproc --all) cores, $(free -g | awk '/Mem:/{print $2}') GB, cpu flags: $(grep -o -w -E 'avx2|sse4_2|popcnt' /proc/cpuinfo | sort -u | tr '\n' ' ')"
for w in v2b_bwd_bf16/1x8x8x256x128x0x0/normal v2c_dgrad2d_f16f32/4x14x14x64x64x3x3x1x1/normal; do
  echo "--- $w"; LOG=$OUT/logs/$(echo $w | tr / _).log
  t0=$(date +%s)
  $PY tools/pair.py run $w --xla $ROOT/snapshots/v2 --out $OUT >> $LOG 2>&1 < /dev/null; echo "rc=$?" >> $LOG
  grep -a -v "^rc=" $LOG | tail -1 | cut -c1-600; echo "wall_s=$(( $(date +%s) - t0 ))"
done
$ROOT/venvs/main/bin/python -I - "$OUT" "$ROOT" <<'PY'
import glob, json, os, sys
out, root = sys.argv[1], sys.argv[2]
recs = sorted(glob.glob(os.path.join(out, "records", "*.json")))
bad = [] if len(recs) == 2 else [f"{len(recs)} records instead of 2"]
for p in recs:
    r = json.load(open(p))
    if not (r.get("xla", {}).get("G3_compile") and r.get("xla", {}).get("G4_oracle")):
        bad.append(f"{r['wid']}: XLA G3/G4 failed")
    ref = None
    for d in ("v2_smoke_bwd", "v2_smoke_conv"):
        q = os.path.join(root, "validation", d, "pairing", "records", os.path.basename(p))
        if os.path.exists(q):
            ref = json.load(open(q))
    if ref is None:
        bad.append(f"{r['wid']}: no gpu-a100 smoke record to compare with")
        continue
    want = {k for k, v in ref["sides"].items() if v.get("oracle_passed")}
    got = {k for k, v in r["sides"].items() if v.get("oracle_passed")}
    print(r["wid"], "passed here:", sorted(got), "| passed on the gpu-a100 node:", sorted(want))
    if want - got:
        bad.append(f"{r['wid']}: sides that passed on the gpu-a100 node fail here: {sorted(want - got)}")
if bad:
    print("CHECK FAILED:", "; ".join(bad))
    sys.exit(1)
print("CHECK PASSED")
PY
