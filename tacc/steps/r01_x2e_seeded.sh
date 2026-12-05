# experiment X2e (gap r01-g2; MEASUREMENT.md section 9): X2, X2b and X2c compiled the exp side (v1 with the option
# xla_disable_hlo_passes=dot-strength-reduction) from an empty autotune cache: tools/run_workload.py never seeded the
# exp side, although TOOLS.md said every later side starts from the cache of the side before it. So a v1/exp
# difference there can be the autotuner's choice alone. Their optimized HLO (tacc/hlo_diff_class.py) shows that 28 of
# the 48 programs found changed by 094 keep v1's GEMM structure and differ only in autotuned choices (every slowdown
# is among them), while 20 (single-query decode and paged) compute their two contractions as GEMMs instead of
# multiply + reduce. This step compiles v1 with the option again for every workload whose X2/X2b/X2c program
# differed from v1's, now with --exp-seed (decision reuse from v1's cache, as the gate does for a candidate):
#   - identical to v1: the X2 difference was the autotuner's; nothing more is run;
#   - gemm_count with an X2 timing: the option's own change, already timed in X2 (one sample of the new GEMMs'
#     tuning); nothing more is run;
#   - anything else still different: checked against the float64 oracle (scaled kind) or checked and timed, ABBA
#     (normal kind and models), all seeded, in $OUT/checked and $OUT/timed.
# Training tier and models only; no evaluation workload. Runs after step 094b; nothing else on the node.
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
SNAP=$ROOT/snapshots/v1
X2=rounds/r01/inspect/experiments/x2_no_dot_strength_reduction
OUT=rounds/r01/inspect/experiments/x2e_seeded; mkdir -p $OUT/logs
FL="--exp-flags=xla_disable_hlo_passes=dot-strength-reduction"
$PY - $X2 > $OUT/wids.txt <<'PYX'
import json, os, sys
x2 = sys.argv[1]
for c in sorted(os.listdir(os.path.join(x2, "check"))):
    p = os.path.join(x2, "check", c)
    try:
        i = json.load(open(os.path.join(p, "identity.json")))
        r = json.load(open(os.path.join(p, "run.json")))
    except (OSError, ValueError):
        continue
    if i.get("exp_changed_vs_v1"):
        print(r["wid"])
PYX
echo "X2e: $(wc -l < $OUT/wids.txt) workloads whose v1+option program differed from v1's in X2/X2b/X2c"
while read w; do
  safe=$(echo $w | sed 's|/|__|g'); LOG=$OUT/logs/$safe.log
  extra=(); case $w in model/*) extra=(--dispatches) ;; esac
  args=(--side v1=$SNAP --side exp=$SNAP "$FL" --exp-seed)
  $PY tools/run_workload.py $w "${args[@]}" --steps compile --out $OUT >> $LOG 2>&1 < /dev/null
  echo "rc=$? (compile, seeded)" >> $LOG
  c=$($PY tacc/hlo_diff_class.py $OUT/$safe/run.json v1 exp 2>>$LOG | $PY -c "import json, sys; print(json.load(sys.stdin)['class'])" 2>/dev/null)
  x2t=no; [ -f $X2/timing/${safe}__cold.json ] && x2t=yes
  echo "--- $w: seeded v1+option vs v1: ${c:-no record}; X2 timing: $x2t"
  case "$c" in
    identical|"") continue ;;
  esac
  case "$w:$c:$x2t" in
    *:gemm_count:yes) ;;
    */scaled:*) $PY tools/run_workload.py $w "${args[@]}" --steps check --out $OUT/checked >> $LOG 2>&1 < /dev/null
                echo "rc=$? (check, seeded)" >> $LOG ;;
    *) $PY tools/run_workload.py $w "${args[@]}" "${extra[@]}" --steps check,time --out $OUT/timed >> $LOG 2>&1 < /dev/null
       echo "rc=$? (check and time, seeded)" >> $LOG ;;
  esac
done < $OUT/wids.txt
$PY - $OUT $X2 <<'PYX'
import json, os, statistics, sys
sys.path.insert(0, "tacc")
import hlo_diff_class as H
out, x2 = sys.argv[1:3]


def load(p):
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def ratio(rec):
    h = rec["halves"]
    med = {s: statistics.median(h["a"][s] + h["b"][s]) for s in ("v1", "exp")}
    return med["v1"] / med["exp"], [statistics.median(h[x]["v1"]) / statistics.median(h[x]["exp"]) for x in ("a", "b")]


rows, count = [], {}
for wid in open(os.path.join(out, "wids.txt")).read().split():
    sf = wid.replace("/", "__")
    row = {"wid": wid}
    r, rx = load(f"{out}/{sf}/run.json"), load(f"{x2}/check/{sf}/run.json")
    if r is None or rx is None:
        row["class_seeded"] = "no record"
    else:
        for k, p in (("class_seeded", f"{out}/{sf}/run.json"), ("class_unseeded_x2", f"{x2}/check/{sf}/run.json")):
            try:
                row[k] = H.classify_run(p, "v1", "exp")["class"]
            except Exception as ex:  # a failed compile has no program
                row[k] = "error: %r" % (ex,)
        e = r["sides"]["exp"]
        row.update({"compile_rc_exp": e.get("compile_rc"), "autotune_seed": e.get("autotune_seed"),
                    "exp_autotune": e.get("autotune"),
                    "seeded_eq_unseeded_exp": e.get("program_sha256") == rx["sides"]["exp"].get("program_sha256"),
                    "v1_same_program_as_x2": r["sides"]["v1"].get("program_sha256") == rx["sides"]["v1"].get("program_sha256")})
    for sub in ("timed", "checked"):
        rr = load(f"{out}/{sub}/{sf}/run.json")
        if rr:
            row["check_seeded"] = {s: (rr["sides"][s].get("check") or {}).get("passed") for s in ("v1", "exp")}
    t, tx = load(f"{out}/timed/timing/{sf}__cold.json"), load(f"{x2}/timing/{sf}__cold.json")
    if t:
        row["S_seeded"], row["S_seeded_halves"] = ratio(t)
    if tx:
        row["S_unseeded_x2"], row["S_unseeded_x2_halves"] = ratio(tx)
    key = "%s -> %s" % (row.get("class_unseeded_x2"), row.get("class_seeded"))
    count[key] = count.get(key, 0) + 1
    rows.append(row)
    print("--- %s: %s%s" % (wid, key, "" if "S_seeded" not in row else "; S seeded %.3f" % row["S_seeded"]))
doc = {"written_by": "step 094c (tacc/steps/r01_x2e_seeded.sh)", "transitions_unseeded_to_seeded": count, "workloads": rows}
p = os.path.join(out, "x2e_summary.json")
if os.path.exists(p):
    raise SystemExit(f"{p} exists; not overwritten")
with open(p, "w") as f:
    json.dump(doc, f, indent=1)
print(json.dumps(count, indent=1))
PYX
echo "## done"
