# experiment X2d (strategies A + B of r01, informative, after c1's freeze): does the frozen candidate c1 with X2's
# option xla_disable_hlo_passes=dot-strength-reduction compile to the programs of its parts? Compile only, no check,
# no timing: for every r01 training workload (normal and scaled) and the 12 models, the sides v1 and exp (the gate
# snapshot r01-c1-gate with the option), the exp side seeded with v1's autotune cache (--exp-seed, as the gate seeds
# a candidate). Corrected twice before it ran (ledger): the first version also had --side cand, which
# tools/run_workload.py refuses next to --side exp; the second compiled exp from an empty cache, which makes an
# identity test meaningless (MEASUREMENT.md section 9). The combination is compared with c1's own program in the gate
# (candidates/c1/runs/<wid>/run.json, side cand) and with v1 + option seeded (x2e_seeded/<wid>/run.json, side exp;
# where X2 found v1 + option identical to v1, v1's program), by program hash and by tacc/hlo_diff_class.py: a new GEMM
# is tuned afresh in every compile, so "config_only" against a part means the part's structure with its own tile
# configurations. Training tier and models only; no evaluation workload. c1 itself does not change. Runs after step
# 094c; nothing else on the node.
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
V1=$ROOT/snapshots/v1; CAND=$ROOT/snapshots/r01-c1-gate
OUT=rounds/r01/inspect/experiments/x2d_c1_with_flag; mkdir -p $OUT/logs
X2=rounds/r01/inspect/experiments/x2_no_dot_strength_reduction
X2E=rounds/r01/inspect/experiments/x2e_seeded
GATE=rounds/r01/candidates/c1/runs
FL="--exp-flags=xla_disable_hlo_passes=dot-strength-reduction"
$PY - > $OUT/wids.txt <<'PYX'
import json
w = json.load(open("rounds/r01/candidates/c1/workloads.json"))
for k, v in sorted(w.items()):
    if v["tier"] in ("train", "model"):
        print(k)
PYX
echo "X2d: $(wc -l < $OUT/wids.txt) workloads"
while read w; do
  safe=$(echo $w | sed 's|/|__|g'); LOG=$OUT/logs/$safe.log
  $PY tools/run_workload.py $w --side v1=$V1 --side exp=$CAND "$FL" --exp-seed --steps compile --out $OUT >> $LOG 2>&1 < /dev/null
  echo "rc=$? (compile)" >> $LOG
done < $OUT/wids.txt
$PY - $OUT $X2 $X2E $GATE <<'PYX'
import json, os, sys
sys.path.insert(0, "tacc")
import hlo_diff_class as H
out, x2, x2e, gate = sys.argv[1:5]


def load(p):
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def side(r, s):
    return ((r or {}).get("sides") or {}).get(s) or {}


def cls(ka, kb):
    try:
        return H.classify_keys(ka, kb)["class"] if ka and kb else None
    except OSError:
        return None


rows, count = [], {}
for wid in open(os.path.join(out, "wids.txt")).read().split():
    sf = wid.replace("/", "__")
    d, g = load(f"{out}/{sf}/run.json"), load(f"{gate}/{sf}/run.json")
    xe, xc, xi = load(f"{x2e}/{sf}/run.json"), load(f"{x2}/check/{sf}/run.json"), load(f"{x2}/check/{sf}/identity.json")
    comb, v1 = side(d, "exp"), side(d, "v1")
    c1, v1g = side(g, "cand"), side(g, "v1")
    if xe:
        fl, fl_src = side(xe, "exp"), "x2e seeded"
    elif xi is not None and not xi.get("exp_changed_vs_v1"):
        fl, fl_src = side(xc, "v1"), "v1 (X2: v1 + option identical to v1)"
    else:
        fl, fl_src = {}, None
    r = {"wid": wid, "compile_rc": {"v1": v1.get("compile_rc"), "comb": comb.get("compile_rc")},
         "comb_autotune": comb.get("autotune"), "v1_flag_source": fl_src,
         "c1_changes": (c1.get("program_sha256") != v1g.get("program_sha256")) if c1 and v1g else None,
         "flag_changes": (fl.get("program_sha256") != v1.get("program_sha256")) if fl and v1 else None,
         "comb_vs_c1": "identical" if comb.get("program_sha256") and comb.get("program_sha256") == c1.get("program_sha256")
                       else cls(comb.get("compile_key"), c1.get("compile_key")),
         "comb_vs_v1_flag": "identical" if comb.get("program_sha256") and comb.get("program_sha256") == fl.get("program_sha256")
                            else cls(comb.get("compile_key"), fl.get("compile_key")),
         "comb_vs_v1": "identical" if comb.get("program_sha256") and comb.get("program_sha256") == v1.get("program_sha256")
                       else cls(comb.get("compile_key"), v1.get("compile_key"))}
    key = "c1 %s, option %s: comb vs c1 %s, vs v1+option %s" % (
        {True: "changes", False: "unchanged", None: "?"}[r["c1_changes"]], {True: "changes", False: "unchanged", None: "?"}[r["flag_changes"]],
        r["comb_vs_c1"], r["comb_vs_v1_flag"])
    count[key] = count.get(key, 0) + 1
    rows.append(r)
    print("--- %s: %s" % (wid, key))
doc = {"written_by": "step 095 (tacc/steps/r01_x2d_c1_with_flag_identity.sh)", "classes": count, "workloads": rows}
p = os.path.join(out, "x2d_compare.json")
if os.path.exists(p):
    raise SystemExit(f"{p} exists; not overwritten")
with open(p, "w") as f:
    json.dump(doc, f, indent=1)
print(json.dumps(count, indent=1))
PYX
echo "## done"
