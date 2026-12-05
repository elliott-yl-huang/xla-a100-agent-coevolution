# v2 node step, round r02 S6 of candidate c2 (fused attention backward; written 2026-11-28; training workloads only,
# the evaluation sets stay closed to this candidate):
# 1. development check (references/TOOLS.md): tools/run_workload.py --side vr=<v2> --side cand=<r02-c2> --steps check on
#    every training workload of the gap's families (v2b_bwd_f16, v2b_bwd_bf16), normal and scaled: the rule's class must
#    change and pass the oracle; the excluded ones (padded head size 128 without a mask, head size 192/256) must keep
#    v2's program (identity.json changed_vs_vr false);
# 2. counterexample identity: r01's prefill training workloads (c1's forward pattern) compiled by both sides, programs
#    identical to v2's;
# 3. G6 hardware safety (proposal c2.json G6 plan): PTX facts of the three backward kernels and compute-sanitizer
#    racecheck and memcheck (backward kernels only) on the candidate's program, for the 3 training workloads of the plan
#    and a development-only shape whose lengths are not multiples of the tiles (f16 2x8x2x1000x64 causal; used here only).
# SNAP  the candidate's snapshot (default r02-c2); SUF  suffix of the record directories for a build-fix attempt.
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
SNAP=${SNAP:-r02-c2}; SUF=${SUF:-}
VR=$ROOT/snapshots/v2; CAND=$ROOT/snapshots/$SNAP
# BUILD_JOB: the S6 build job that writes the snapshot. Wait for the snapshot for at most 3 h, but stop at once (after
# 2 minutes for the file system) if that job has ended without one, so that a failed build does not hold the node.
have_snap() { [ -f $CAND/lib/xla_cuda_plugin.so ] && [ -f $CAND/SHA256SUMS ]; }
for n in $(seq 360); do
  have_snap && break
  if [ -n "${BUILD_JOB:-}" ]; then
    st=$(squeue -h -j $BUILD_JOB -o %T 2>/dev/null)
    case "$st" in PENDING|CONFIGURING|RUNNING|COMPLETING) ;; *) sleep 120; have_snap && break
      echo "build job $BUILD_JOB ended (state '${st:-gone}') without snapshot $CAND"; exit 5 ;; esac
  fi
  sleep 30
done
have_snap || { echo "no snapshot $CAND after 3 h"; exit 2; }
OUT=rounds/r02/candidates/c2/s6_dev; RUNS=$OUT/runs$SUF; IDN=$OUT/identity$SUF; LOGS=$OUT/logs$SUF
mkdir -p $LOGS /tmp/$USER
echo "candidate snapshot $SNAP ($(grep xla_source_commit $CAND/snapshot.json | tr -d ' ,'))"
summ() {  # run dir of one workload: each side's check, the candidate's backward kernels, and identity with v2
  $PY -I -c "
import json, sys
d = sys.argv[1]
try:
    r = json.load(open(d + '/run.json')); i = json.load(open(d + '/identity.json'))
    bwd = sum(1 for k in i['sides']['cand'].get('executables', {}) if k.startswith('ptx::fused_attention_bwd'))
    out = ['%s: rc=%s passed=%s max_ratio=%s' % (s, c.get('compile_rc'), (c.get('check') or {}).get('passed'),
           ((c.get('check') or {}).get('check') or {}).get('max_ratio_to_bound')) for s, c in r['sides'].items()]
    print(' | '.join(out) + ' | bwd_kernels=%d changed_vs_vr=%s' % (bwd, i.get('changed_vs_vr')))
except Exception as ex:
    print('no record: ' + repr(ex)[:150])
" $1
}
$PY -I - > $OUT/wids_train$SUF.txt <<'PYX'
import json, sys
sys.path.insert(0, "tools")
import ledger
for e in json.load(open("rounds/r02/manifest.json"))["train"]:
    if e["family"] in ("v2b_bwd_f16", "v2b_bwd_bf16"):
        print(ledger.workload_id(e["family"], e["shape"], e["kind"]))
for e in json.load(open("rounds/r01/manifest.json"))["train"]:
    if e["family"].startswith("v2a_prefill_"):
        print("identity " + ledger.workload_id(e["family"], e["shape"], e["kind"]))
PYX
echo "## 1. development check: $(grep -vc '^identity' $OUT/wids_train$SUF.txt) attention-backward training workloads"
grep -v '^identity' $OUT/wids_train$SUF.txt | while read w; do
  safe=$(echo $w | sed 's|/|__|g'); t0=$(date +%s)
  $PY tools/run_workload.py $w --side vr=$VR --side cand=$CAND --steps check --out $RUNS >> $LOGS/$safe.log 2>&1 < /dev/null
  echo "rc=$?" >> $LOGS/$safe.log
  echo "--- $w (wall_s=$(( $(date +%s) - t0 ))): $(summ $RUNS/$safe)"
done
echo "## 2. identity: r01's prefill training workloads"
grep '^identity' $OUT/wids_train$SUF.txt | cut -d' ' -f2 | while read w; do
  safe=$(echo $w | sed 's|/|__|g')
  $PY tools/run_workload.py $w --side vr=$VR --side cand=$CAND --steps compile --out $IDN >> $LOGS/$safe.log 2>&1 < /dev/null
  echo "rc=$? (compile)" >> $LOGS/$safe.log
  echo "--- $w: $($PY -I -c "
import json, sys
try:
    print('changed_vs_vr=%s' % json.load(open(sys.argv[1] + '/identity.json')).get('changed_vs_vr'))
except Exception as ex:
    print('no record: ' + repr(ex)[:150])
" $IDN/$safe)"
done
echo "## 3. G6: PTX facts and compute-sanitizer on the candidate's backward kernels"
SAN=$CUDA_HOME/bin/compute-sanitizer
DEV=v2b_bwd_f16/2x8x2x1000x64x1x0/normal
[ -f $RUNS/$(echo $DEV | sed 's|/|__|g')/run.json ] || \
  $PY tools/run_workload.py $DEV --side vr=$VR --side cand=$CAND --steps check --out $RUNS >> $LOGS/$(echo $DEV | sed 's|/|__|g').log 2>&1 < /dev/null
echo "--- development-only $DEV: $(summ $RUNS/$(echo $DEV | sed 's|/|__|g'))"
for w in v2b_bwd_f16/2x32x32x2048x96x1x0/normal v2b_bwd_f16/2x32x8x2048x64x1x0/normal \
         v2b_bwd_bf16/2x32x8x2048x64x0x50/normal v2b_bwd_bf16/2x32x32x2048x64x0x0/normal $DEV; do
  safe=$(echo $w | sed 's|/|__|g'); d=$RUNS/$safe
  [ -f $d/run.json ] || { echo "--- $w: no check record"; continue; }
  read key case_dir <<< $($PY -I -c "
import json, sys
r = json.load(open(sys.argv[1] + '/run.json'))
print(r['sides']['cand']['compile_key'][:32], r['case_dir'])
" $d)
  prog=artifacts/compile/$key/program
  echo "--- $w: candidate program $prog"
  $PY -I - $prog/dump <<'PYX'
import glob, re, sys
hits = []
for f in sorted(glob.glob(sys.argv[1] + "/*.ptx")):
    t = open(f, errors="replace").read()
    for m in re.finditer(r"\.entry\s+(fused_attention_bwd\w*)", t):
        hits.append((f, m.group(1), t))
if not hits:
    print("    no fused-attention backward kernel in the PTX dump")
    sys.exit(3)
for f, name, t in hits:
    c = lambda p: len(re.findall(p, t))
    reqntid = re.search(r"\.reqntid\s+([\d, ]+)", t)
    print("    %s (%s): reqntid %s, mma.sync %d, ldmatrix %d, cp.async %d, cp.async commit/wait %d, bar.sync %d, "
          "atom %d, red %d, st.global %d, ex2.approx %d, lg2.approx %d, tanh.approx %d"
          % (name, f.split("/")[-1], reqntid.group(1).strip() if reqntid else "?", c(r"\bmma\.sync"), c(r"\bldmatrix"),
             c(r"\bcp\.async\.(?:ca|cg)"), c(r"\bcp\.async\.(?:commit|wait)_group"), c(r"\bbar\.sync"), c(r"\batom\."),
             c(r"\bred\."), c(r"\bst\.global"), c(r"\bex2\.approx"), c(r"\blg2\.approx"), c(r"\btanh\.approx")))
PYX
  # the kernel filter matches nothing in a program without the kernels, and then reports 0 errors: refuse that
  [ $? -eq 0 ] || { echo "    sanitizer not run"; continue; }
  case $w in v2b_bwd_f16/2x32x8x2048x64x1x0/normal|v2b_bwd_bf16/2x32x32x2048x64x0x0/normal|$DEV) ;; *) continue ;; esac
  for tool in racecheck memcheck; do
    slog=$LOGS/$safe.sanitizer_$tool.log
    XLA_SIDE_PLUGIN=$CAND/lib/xla_cuda_plugin.so JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
      timeout 3000 $SAN --tool $tool --kernel-name kns=fused_attention_bwd --print-limit 50 \
      $PY -I tools/harness/xla_side.py run $prog $case_dir /tmp/$USER/c2san_${tool}_out > $slog 2>&1 < /dev/null
    echo "    $tool rc=$? | $(grep -a "ERROR SUMMARY\|RACECHECK SUMMARY\|Hazard\|Invalid\|rror" $slog | head -3 | tr '\n' ' ' | cut -c1-300)"
  done
done
rm -f /tmp/$USER/c2san_*_out*
echo "## done"
