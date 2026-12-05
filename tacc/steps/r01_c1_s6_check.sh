# v2 node step, round r01 S6 of candidate c1 (before the freeze; training workloads only, evaluation set sealed):
# 1. development check: every prefill training workload (normal and scaled) on v1 and the candidate, oracle check;
# 2. identity: every other training workload compiled by both; a workload whose program changes is checked too;
# 3. G6 hardware safety: the candidate's compiled program run under compute-sanitizer racecheck and memcheck
#    (fused-attention kernels only) on 3 shapes: bf16 head size 128 causal GQA, f16 head size 64 causal GQA, and a
#    development-only shape with q_len 1000 (not a multiple of the 128-row query tile; used for this check only).
# SNAP  the candidate's snapshot (default r01-c1); SUF  suffix of the record directories (check$SUF, identity$SUF,
#       logs$SUF), for the check of a build-fix attempt, so that an earlier attempt's records stay where they are.
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
SNAP=${SNAP:-r01-c1}; SUF=${SUF:-}
V1=$ROOT/snapshots/v1; C1=$ROOT/snapshots/$SNAP
[ -f $C1/lib/xla_cuda_plugin.so ] || { echo "no snapshot $C1"; exit 2; }
OUT=rounds/r01/candidates/c1/s6_dev; LOGS=$OUT/logs$SUF; CHK=$OUT/check$SUF; IDN=$OUT/identity$SUF
mkdir -p $LOGS
echo "candidate snapshot $SNAP ($(grep xla_source_commit $C1/snapshot.json | tr -d ' ,'))"
$PY - > $OUT/wids_train$SUF.txt <<'PYX'
import json, sys
sys.path.insert(0, "tools")
import ledger
m = json.load(open("rounds/r01/manifest.json"))
for e in m["train"]:
    print(ledger.workload_id(e["family"], e["shape"], e["kind"]))
PYX
echo "training workloads: $(wc -l < $OUT/wids_train$SUF.txt)"
summ() {  # wid dir
  $PY -c "
import json, sys
d = sys.argv[1]
try:
    i = json.load(open(d + '/identity.json')); r = json.load(open(d + '/run.json'))
    c = r['sides'].get('cand', {}); v = r['sides'].get('v1', {})
    fa = sum(1 for k in i['sides']['cand'].get('executables', {}) if k.startswith('ptx::fused_attention'))
    print('changed_vs_v1=%s fused_attention_kernels=%d v1_check=%s cand_check=%s cand_ratio=%s cand_compile_rc=%s' % (
          i.get('changed_vs_v1'), fa, v.get('check', {}).get('passed'), c.get('check', {}).get('passed'),
          (c.get('check', {}).get('check') or {}).get('max_ratio_to_bound'), c.get('compile_rc')))
except Exception as ex:
    print('no record:', repr(ex)[:150])
" $1
}
while read w; do
  safe=$(echo $w | sed 's|/|__|g'); fam=${w%%/*}; LOG=$LOGS/$safe.log
  case $fam in
    v2a_prefill_*) steps=check; dir=$CHK ;;
    *) steps=compile; dir=$IDN ;;
  esac
  $PY tools/run_workload.py $w --side v1=$V1 --side cand=$C1 --steps $steps --out $dir >> $LOG 2>&1 < /dev/null; echo "rc=$? ($steps)" >> $LOG
  s=$(summ $dir/$safe); echo "--- $w [$steps] $s"
  if [ "$steps" = compile ]; then case "$s" in *changed_vs_v1=True*)
    $PY tools/run_workload.py $w --side v1=$V1 --side cand=$C1 --steps check --out $CHK >> $LOG 2>&1 < /dev/null; echo "rc=$? (check)" >> $LOG
    echo "    changed outside the prefill families -> checked: $(summ $CHK/$safe)" ;; esac; fi
done < $OUT/wids_train$SUF.txt
echo "## G6: compute-sanitizer on the candidate's fused-attention kernels"
SAN=$CUDA_HOME/bin/compute-sanitizer
mkdir -p /tmp/$USER   # xla_side.py run writes its outputs there (OUT_PREFIX); the directory may not exist on the node
for w in v2a_prefill_bf16/2x32x8x2048x128x1x0/normal v2a_prefill_f16/4x32x8x2048x64x1x0/normal v2a_prefill_f16/1x32x8x1000x64x1x0/normal; do
  safe=$(echo $w | sed 's|/|__|g'); d=$CHK/$safe
  [ -f $d/run.json ] || $PY tools/run_workload.py $w --side v1=$V1 --side cand=$C1 --steps check --out $CHK >> $LOGS/$safe.log 2>&1 < /dev/null
  s=$(summ $d); echo "--- $w: $s"
  # the kernel filter matches nothing in a program without the kernel, and then reports 0 errors: refuse that
  case "$s" in *fused_attention_kernels=0*|no\ record*) echo "    no fused-attention kernel in the candidate's program: G6 not run"; continue ;; esac
  # xla_side.py run takes the program DIRECTORY (it opens <dir>/m.xla)
  read prog case_dir <<< $($PY -c "
import json, sys
r = json.load(open(sys.argv[1] + '/run.json'))
print('artifacts/compile/' + r['sides']['cand']['compile_key'][:32] + '/program', r['case_dir'])
" $d)
  [ -f $prog/m.xla ] || { echo "    no $prog/m.xla: G6 not run"; continue; }
  for tool in racecheck memcheck; do
    slog=$LOGS/$safe.sanitizer_$tool.log
    XLA_SIDE_PLUGIN=$C1/lib/xla_cuda_plugin.so JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
      timeout 3000 $SAN --tool $tool --kernel-name kns=fused_attention --print-limit 50 \
      $PY -I tools/harness/xla_side.py run $prog $case_dir /tmp/$USER/san_${tool}_out > $slog 2>&1 < /dev/null
    echo "    $tool rc=$? | $(grep -a "ERROR SUMMARY\|RACECHECK SUMMARY\|Hazard\|Invalid\|rror" $slog | head -3 | tr '\n' ' ' | cut -c1-300)"
  done
done
rm -f /tmp/$USER/san_*_out*
