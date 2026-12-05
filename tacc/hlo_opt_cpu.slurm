#!/bin/bash
#SBATCH -J v2_hloopt
#SBATCH -p development
#SBATCH -N 1
#SBATCH -n 128
#SBATCH -t 00:20:00
#SBATCH -A ASC26098
#SBATCH -o /work/11944/elliott_yl_huang/ls6/xla_a100_v2/logs/hloopt.%j.out
# Deviceless inspection (references/XLA_INTEGRATION.md section 5): what a snapshot's compiler makes of an
# HLO module for the A100, on a CPU node, with the device description XLA recorded on an A100 node.
# For triage and for a first look at a candidate build: which fusions exist, their kinds and tile
# configurations, and whether the generated kernels compile. Nothing is run or timed, and compile-time
# autotuning cannot run without the device (xla_gpu_autotune_level=0: tuned instructions get their first
# valid configuration), so GEMM backends and tiles here are NOT what the A100 compile chooses.
# Every measured program comes from the live device (tools/run_workload.py).
#   sbatch --export=ALL,RUNS_FILE=/abs/runs.tsv,OPT_OUT=/abs/out tacc/hlo_opt_cpu.slurm
# RUNS_FILE   one run per line, five columns separated by tabs:
#               <name>  <snapshot name or path>  <input: HLO text, e.g. a compile dump's *.before_optimizations.txt>
#               <stage: hlo | ptx | hlo-backend | ...>  <extra hlo-opt flags, or ->
#             Lines that start with # are comments. Check flags with <snapshot>/bin/hlo-opt --help.
# OPT_OUT     output directory: <name>.<stage>.txt, <name>.log
# TARGET_CONFIG  the device description (default: rounds/r01/inspect/a100_gpu_target_config.pbtxt, the
#             gpu_target_config.pbtxt of a v1 compile dump on an A100 node)
# VMODULE     optional: per-file VLOG levels of the compiler in TF_CPP_VMODULE syntax, for example
#             multi_output_fusion=3. The lines go to <name>.log; those that match VLOG_GREP (default
#             "siblings") are printed.
ROOT=$WORK/xla_a100_v2
REPO=$ROOT/repo
: "${RUNS_FILE:?set RUNS_FILE}"
: "${OPT_OUT:?set OPT_OUT}"
TC=${TARGET_CONFIG:-$REPO/rounds/r01/inspect/a100_gpu_target_config.pbtxt}
unset OMP_NUM_THREADS
[ -n "${VMODULE:-}" ] && export TF_CPP_VMODULE="$VMODULE"
PY=$ROOT/venvs/xla/bin/python
mkdir -p $OPT_OUT && cd $REPO || exit 2
[ -f $TC ] || { echo "no target config $TC"; exit 3; }
CAP=$($PY -c "import json; print(json.load(open('config/environment.json'))['memory_caps']['other'])")
CUDA_DATA=$($PY -c "import importlib.util as u; s = u.find_spec('nvidia.cuda_nvcc'); print(list(s.submodule_search_locations)[0])" 2>/dev/null)
sec() { echo; echo "######## $* [$(date -u +%T)]"; }
sec "node"; hostname; echo "target config: $TC | cap: $CAP | cuda data dir: $CUDA_DATA"
sec "runs"
while IFS=$'\t' read -r name snap input stage flags <&3; do
  case "$name" in ""|\#*) continue ;; esac
  case $snap in /*) ;; *) snap=$ROOT/snapshots/$snap ;; esac
  [ -x $snap/bin/hlo-opt ] || { echo "--- $name: no hlo-opt in $snap"; continue; }
  [ -f "$input" ] || { echo "--- $name: no input $input"; continue; }
  [ "$flags" = "-" ] && flags=""
  out=$OPT_OUT/$name.$stage.txt
  rm -f $out $OPT_OUT/$name.log
  bash tools/capped.sh $CAP $OPT_OUT/$name.log -- $snap/bin/hlo-opt --platform=gpu --stage=$stage \
      --xla_gpu_target_config_filename=$TC --xla_gpu_autotune_level=0 --xla_gpu_cuda_data_dir=$CUDA_DATA $flags --o=$out "$input" > /dev/null < /dev/null
  rc=$?
  echo "--- $name | $(basename $snap) | stage $stage | flags: ${flags:--} | rc=$rc | $( [ -f $out ] && wc -c < $out || echo 0) bytes"
  [ $rc -ne 0 ] && grep -a -v "^CAPPED\|^$" $OPT_OUT/$name.log | tail -4 | cut -c1-600
  [ -n "${VMODULE:-}" ] && grep -a "${VLOG_GREP:-siblings}" $OPT_OUT/$name.log | sed 's/^[^]]*\] //' | cut -c1-400 | head -12
done 3< $RUNS_FILE
sec "summary of the optimized modules (stage hlo)"
$PY - $OPT_OUT <<'PY'
import glob, json, os, re, sys
for p in sorted(glob.glob(os.path.join(sys.argv[1], "*.hlo.txt"))):
    text = open(p).read()
    entry = text[text.rfind("ENTRY"):]
    rows = []
    for line in entry.splitlines():
        m = re.match(r"\s*(?:ROOT )?%(\S+) = (\S+) (fusion|custom-call)\(([^)]*)\)", line)
        if not m:
            continue
        name, shape, op, args = m.groups()
        kind = (re.search(r'"kind":"([^"]+)"', line) or re.search(r'custom_call_target="([^"]+)"', line) or [None, re.search(r"kind=(\w+)", line).group(1) if "kind=" in line else "?"])[1]
        tiles = re.findall(r'"sizes":\[([^\]]*)\]', line)
        warps = re.search(r'"num_warps":"?(\d+)', line)
        rows.append({"name": name, "out": shape[:60], "kind": kind, "operands": len([a for a in args.split(",") if a.strip()]),
                     "tiles": [t.replace('"', "") for t in tiles], "warps": warps.group(1) if warps else None})
    print(json.dumps({"run": os.path.basename(p)[:-len(".hlo.txt")], "kernels": len(rows)}))
    for r in rows:
        print("   ", json.dumps(r))
PY
sec "done"
