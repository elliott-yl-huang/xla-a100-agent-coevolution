#!/bin/bash
#SBATCH -J xla_pair
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 32
#SBATCH -t 01:30:00
#SBATCH -A ASC26098
#SBATCH -o /work/11944/elliott_yl_huang/ls6/xla_a100/logs/pair.%j.out
# Pair families on the A100: build each family's expert wrapper for sm_80 (G1), then check and time
# XLA, the expert and the vendor references on every training shape (G2-G5), and write the table.
#   sbatch --export=ALL,FAMILIES="fam01 fam17",XLA_SNAP=v1-stock,PAIR_OUT=/abs/dir tacc/pair_families.slurm
# PAIR_OUT defaults to a validation directory outside the repository. For a round, pass
# PAIR_OUT=$REPO/rounds/rNN/pairing (the table then lands in rounds/rNN/pairing/pairing_table.json).
ROOT=$WORK/xla_a100
REPO=$ROOT/repo
FAMILIES=${FAMILIES:-fam01 fam17}
SNAP=$ROOT/snapshots/${XLA_SNAP:-v1-stock}
OUT=${PAIR_OUT:-$ROOT/validation/$SLURM_JOB_ID/rounds/demo/pairing}
unset OMP_NUM_THREADS
module load cuda/12.8 >/dev/null 2>&1
export CUDA_CACHE_PATH=/tmp/xla_cudacache_$SLURM_JOB_ID; mkdir -p $CUDA_CACHE_PATH   # node-local CUDA JIT cache (r04 harness_change: the lock of the shared ~/.nv/ComputeCache on NFS hung on c301-003)
PY=$ROOT/venvs/xla/bin/python
export EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds CUDA_HOME=/opt/apps/cuda/12.8
mkdir -p $OUT/logs && cd $REPO
sec() { echo; echo "######## $* [$(date -u +%T)]"; }
sec "node"; hostname; nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader; ls $SNAP/lib

sec "G1: expert wrappers for sm_80"
for f in $FAMILIES; do
  if [ -f inputs/expert_wrappers/$f/cutlass_$f.cu ] && [ ! -f $EXPERT_BUILDS/cutlass_pairing/libcutlass_$f.so ]; then
    bash tools/capped.sh 32G $OUT/build_$f.log -- bash inputs/expert_wrappers/build_sm80.sh $f | tail -1
    grep -a -E "^exit=|HMMA|error" $OUT/build_$f.log | head -6
  fi
  case $f in
    fam20|fam11|fam09)   # the attention families' expert is FlashAttention's own module, built by tacc/build_expert_fa2.slurm
      ls -la $EXPERT_BUILDS/flash_attn_sm80/flash_attn_2_cuda.so 2>&1 | cut -c1-200
      grep -a "sha256\|flash_attention_commit\|code_targets" $EXPERT_BUILDS/flash_attn_sm80/build.json 2>/dev/null | tr -d '\n' | cut -c1-300; echo ;;
    *) ls -la $EXPERT_BUILDS/cutlass_pairing/libcutlass_$f.so 2>&1 | cut -c1-200 ;;
  esac
done

sec "G2-G5: every training shape of the families"
WIDS=$OUT/wids.$SLURM_JOB_ID.txt   # one list per job: two pairing jobs may share OUT
$PY - "$FAMILIES" > $WIDS <<'PY'
import json, sys
t = {f["family"]: f for f in json.load(open("inputs/pairing_table.json"))["families"]}
for fam in sys.argv[1].split():
    for s in t[fam]["shapes"]:
        for k in s.get("kinds") or ["normal"]:
            print(f"{fam}/{'x'.join(map(str, s['shape']))}/{k}")
PY
while read w; do
  echo "--- $w"; LOG=$OUT/logs/$(echo $w | tr / _).log
  $PY tools/pair.py run $w --xla $SNAP --out $OUT >> $LOG 2>&1 < /dev/null; echo "rc=$?" >> $LOG   # the loop reads the list on stdin
  grep -a -v "^rc=" $LOG | tail -1 | cut -c1-1500; grep -a "waiting_for\|unfinished_compile_removed" $LOG | cut -c1-300
done < $WIDS

[ -n "${NO_TABLE:-}" ] && { sec "table skipped (NO_TABLE): run tools/pair.py table once after every pairing job of the round"; exit 0; }

sec "table"
R=$(basename $(dirname $OUT)); cd $(dirname $(dirname $(dirname $OUT))) && $PY $REPO/tools/pair.py table $R | cut -c1-600
$PY - $OUT/pairing_table.json <<'PY'
import json, sys
t = json.load(open(sys.argv[1]))
for f in t["families"]:
    print(f"\n== {f['family']}: {f['status']}, outcome {f['outcome']}, geomean r_fast {f['geomean_r_fast_cold']}, r_expert {f['geomean_r_expert_cold']}, experts passing G2: {f['experts_G2_shapes']}")
    for s in f["shapes"]:
        r = s.get("ratios_cold") or {}
        if s["kind"] != "normal": continue
        print("  ", s["shape"], "| us:", {k: round(v, 1) for k, v in (r.get("t_us") or {}).items()}, "| fastest:", r.get("t_fast_ref"),
              "| r_fast %.2f" % r["r_fast_cold"] if r.get("r_fast_cold") else "", "| r_expert %.2f" % r["r_expert_cold"] if r.get("r_expert_cold") else "",
              "|", r.get("label"), "| XLA chose:", s["xla_chose"].get("library_calls"), s["xla_chose"].get("fusion_kinds"), "| k:", s.get("kernels_per_call"))
PY
sec "done"
