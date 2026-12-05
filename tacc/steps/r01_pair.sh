# v2 node step: round r01, S1 intake (once) and S1b pairing (tools/pair.py run) of the training workloads of the
# families in FAMS (default: all of the round, attention first), then the round's pairing table (tools/pair.py table).
# A workload that already has a pairing record is skipped by pair.py's own cache; records are never overwritten.
export CUDA_VISIBLE_DEVICES=0 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds CUDA_HOME=/opt/apps/cuda/12.8
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
R=r01
if [ ! -f rounds/$R/manifest.json ]; then
  $PY tools/suite.py intake $R && echo "intake $R done"
fi
OUT=rounds/$R/pairing; mkdir -p $OUT/logs
FAMS=${FAMS:-v2a_prefill_f16 v2a_prefill_bf16 v2a_paged_f16 v2a_paged_bf16 v2a_dec_f16 v2a_dec_bf16 v2_swiglu_bf16 v2_bmm_merge_f16 v2_gather_gemm_f16 fam16 v2a_varlen_f16 v2_ln_gemm_f16}
$PY - "$FAMS" > $OUT/wids_$STEP_NAME.txt <<'PY'
import json, sys
sys.path.insert(0, "tools")
import ledger
m = json.load(open("rounds/r01/manifest.json"))
for fam in sys.argv[1].split():
    for e in m["train"]:
        if e["family"] == fam:
            print(ledger.workload_id(e["family"], e["shape"], e["kind"]))
PY
echo "workloads: $(wc -l < $OUT/wids_$STEP_NAME.txt)"
while read w; do
  rec=$OUT/records/$(echo $w | tr / _).json
  echo "--- $w"; LOG=$OUT/logs/$(echo $w | tr / _).log
  t0=$(date +%s)
  $PY tools/pair.py run $w --xla $ROOT/snapshots/v1 --out $OUT >> $LOG 2>&1 < /dev/null; echo "rc=$?" >> $LOG
  grep -a -v "^rc=" $LOG | tail -1 | cut -c1-1500; echo "wall_s=$(( $(date +%s) - t0 ))"
done < $OUT/wids_$STEP_NAME.txt
echo "## table"
$PY tools/pair.py table $R | cut -c1-2000
