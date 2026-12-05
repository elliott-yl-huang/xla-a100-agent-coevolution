# v2 node step, round r02 S7 review of candidate c2 (written 2026-11-29): why c2 leaves batch-size-1 programs unchanged.
# In c2's gate, the three attention-backward workloads with batch size 1 that c2's rule admits (padded head size <= 64,
# or 128 causal with at most 2/3 of the score tiles) kept v2's program, while every workload with batch >= 2 follows the
# rule. Probe on development-only shapes (no gate workload; c2 is frozen, nothing here feeds back): check with v2 and the
# candidate, with the rewriter's rejection reasons logged (TF_CPP_VMODULE=fused_attention_rewriter=5):
#   v2b_bwd_bf16/1x32x32x2048x64x0x0/normal  batch 1 (the training workload 2x32x32x2048x64x0x0 with batch 1)
#   v2b_bwd_bf16/2x16x16x2048x64x0x0/normal  batch 2 with the same 32 batch-heads (control)
#   v2b_bwd_f16/1x32x32x2048x64x1x0/normal   batch 1, causal (the training workload 2x32x32x2048x64x1x0 with batch 1)
export CUDA_VISIBLE_DEVICES=0
PY=$ROOT/venvs/xla/bin/python
VR=$ROOT/snapshots/v2; CAND=$ROOT/snapshots/r02-c2
OUT=rounds/r02/candidates/c2/review/b1_probe; RUNS=$OUT/runs; LOGS=$OUT/logs
mkdir -p $LOGS
export TF_CPP_MIN_LOG_LEVEL=0 TF_CPP_VMODULE=fused_attention_rewriter=5
for w in v2b_bwd_bf16/1x32x32x2048x64x0x0/normal v2b_bwd_bf16/2x16x16x2048x64x0x0/normal \
         v2b_bwd_f16/1x32x32x2048x64x1x0/normal; do
  s=$(echo $w | sed 's|/|__|g')
  $PY tools/run_workload.py $w --side vr=$VR --side cand=$CAND --steps check --out $RUNS > $LOGS/$s.log 2>&1 < /dev/null
  echo "## $w rc=$?"
  $PY -I - $RUNS/$s <<'PYX'
import json, sys
d = sys.argv[1]
try:
    r = json.load(open(d + "/run.json"))
    i = json.load(open(d + "/identity.json"))
except Exception as ex:
    print("   no record: " + repr(ex)[:150])
    raise SystemExit
for s, c in r["sides"].items():
    ch = c.get("check") or {}
    print("   %s: compile_rc=%s passed=%s max_ratio=%s" % (
        s, c.get("compile_rc"), ch.get("passed"), (ch.get("check") or {}).get("max_ratio_to_bound")))
print("   changed_vs_vr=%s" % i.get("changed_vs_vr"))
for s in ("vr", "cand"):
    log = "artifacts/compile/%s/compile.log" % r["sides"][s]["compile_key"][:32]
    try:
        lines = [l.rstrip() for l in open(log, errors="replace") if "fused_attention_rewriter" in l]
    except OSError as ex:
        print("   %s: no compile log (%s)" % (s, ex))
        continue
    print("   %s: %d rewriter lines in %s" % (s, len(lines), log))
    for l in lines[:12]:
        print("      " + l[-240:])
PYX
done
echo "## done"
