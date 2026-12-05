# v2 node step, round r01 S7 of c1, hard gate G6 at the gate (proposal c1_rev1.json G6: "q_len not a multiple of the
# query tile from the evaluation draw at the gate"): for two fused evaluation workloads with q_len not a multiple of the
# 128-row query tile (f16 7x8x4x950x128 causal softcap, group 2; bf16 4x8x1x507x128 causal, group 8), the PTX facts
# of the candidate's fused-attention kernel (from the gate compile's dump) and compute-sanitizer racecheck and memcheck
# on the candidate's program (fused-attention kernels only). Runs after the gate step, which compiled and checked them.
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
CAND=$ROOT/snapshots/r01-c1-gate
CDIR=rounds/r01/candidates/c1; RUNS=$CDIR/runs; OUT=$CDIR/g6_gate; mkdir -p $OUT /tmp/$USER
SAN=$CUDA_HOME/bin/compute-sanitizer
for w in v2a_prefill_f16/7x8x4x950x128x1x50/normal v2a_prefill_bf16/4x8x1x507x128x1x0/normal; do
  safe=$(echo $w | sed 's|/|__|g'); d=$RUNS/$safe
  [ -f $d/run.json ] || { echo "--- $w: no gate record in $RUNS"; continue; }
  read key case_dir <<< $($PY -c "
import json, sys
r = json.load(open(sys.argv[1] + '/run.json'))
print(r['sides']['cand']['compile_key'][:32], r['case_dir'])
" $d)
  prog=artifacts/compile/$key/program
  echo "--- $w: candidate program $prog"
  $PY - $prog/dump <<'PYX'
import glob, re, sys
hits = []
for f in sorted(glob.glob(sys.argv[1] + "/*.ptx")):
    t = open(f, errors="replace").read()
    for m in re.finditer(r"\.entry\s+(fused_attention\w*)", t):
        hits.append((f, m.group(1), t))
if not hits:
    print("    no fused-attention kernel in the PTX dump: G6 not established for this workload")
    sys.exit(3)
for f, name, t in hits:
    c = lambda p: len(re.findall(p, t))
    reqntid = re.search(r"\.reqntid\s+([\d, ]+)", t)
    print("    %s (%s): reqntid %s, mma.sync %d, ldmatrix %d, cp.async %d, cp.async commit/wait %d, bar.sync %d, ex2.approx %d, tanh.approx %d"
          % (name, f.split("/")[-1], reqntid.group(1).strip() if reqntid else "?", c(r"\bmma\.sync"), c(r"\bldmatrix"),
             c(r"\bcp\.async\.(?:ca|cg)"), c(r"\bcp\.async\.(?:commit|wait)_group"), c(r"\bbar\.sync"), c(r"\bex2\.approx"),
             c(r"\btanh\.approx")))
PYX
  # the kernel filter matches nothing in a program without the kernel, and then reports 0 errors: refuse that
  [ $? -eq 0 ] || { echo "    sanitizer not run"; continue; }
  for tool in racecheck memcheck; do
    slog=$OUT/$safe.sanitizer_$tool.log
    XLA_SIDE_PLUGIN=$CAND/lib/xla_cuda_plugin.so JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
      timeout 3000 $SAN --tool $tool --kernel-name kns=fused_attention --print-limit 50 \
      $PY -I tools/harness/xla_side.py run $prog $case_dir /tmp/$USER/g6_${tool}_out > $slog 2>&1 < /dev/null
    echo "    $tool rc=$? | $(grep -a "ERROR SUMMARY\|RACECHECK SUMMARY\|Hazard\|Invalid\|rror" $slog | head -3 | tr '\n' ' ' | cut -c1-300)"
  done
done
rm -f /tmp/$USER/g6_*_out*
