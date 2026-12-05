#!/bin/bash
#SBATCH -J v2_validate
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 32
#SBATCH -t 02:00:00
#SBATCH -A ASC26098
#SBATCH -o /work/11944/elliott_yl_huang/ls6/xla_a100_v2/logs/validate.%j.out
# End-to-end validation of the XLA/A100 harness on one A100, with the stock jax plugin as the side
# (XLA_SNAP names another snapshot, for example the source build: XLA_SNAP=v1).
# Every step is independent and logged; a failing step does not stop the others. Nothing is written
# into the repository's rounds/ or versions/: results go to $ROOT/validation/<jobid>.
ROOT=$WORK/xla_a100_v2
REPO=$ROOT/repo
OUT=$ROOT/validation/$SLURM_JOB_ID
mkdir -p $OUT && cd $REPO
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
SNAP=$ROOT/snapshots/${XLA_SNAP:-v1-stock}
sec() { echo; echo "######## $* [$(date -u +%T)]"; }
last() { tail -1 | cut -c1-${1:-900}; }
# VSTEPS selects steps, for a cheap rerun of a part:  sbatch --export=ALL,VSTEPS="9" tacc/validate_a100.slurm
# Steps 5, 7, 8 and 10 need the artifacts of step 4.
want() { case " ${VSTEPS:-1 2 3 4 5 7 8 9 10 12} " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }

# Lonestar6 exports OMP_NUM_THREADS=1, and GNU nproc obeys that variable: plain `nproc` says 1 on a
# 128-core node. Unset it (torch, numpy and nvcc would otherwise run single-threaded) and count cores
# with `nproc --all`.
unset OMP_NUM_THREADS; NC=$(nproc --all); echo "cores: $NC (nproc now says $(nproc))"
sec "node and GPU"; hostname; nproc; free -g | sed -n 2p; nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader

if want 1; then
sec "1 unit tests"; $PY -m unittest discover -s tools/tests 2>&1 | grep -E "^Ran |^OK|^FAILED|^ERROR"
fi

if want 2; then
sec "2 snapshot $(basename $SNAP) (the stock plugin is snapshotted when missing)"; [ -d $SNAP ] || $PY tools/snapshot_build.py wheel $SNAP; cat $SNAP/SHA256SUMS
fi

if want 3; then
sec "3 preflight (exit 1 is expected while xla_source or its commit is missing)"; $PY tools/preflight.py --json $OUT/preflight.json > /dev/null; echo "rc=$?"
$PY - <<PY
import json; d = json.load(open("$OUT/preflight.json"))
print(json.dumps({k: d[k] for k in ("gpu", "gpu_compute_cap", "xla_source_commit", "xla_source_is_v1", "frontend_pins_found_vs_expected", "problems")}, indent=1))
print("xla venv:", (d["xla_venv"].get("stdout") or d["xla_venv"].get("stderr", ""))[-600:].strip())
print("main venv:", (d["main_venv"].get("stdout") or "")[-300:].strip())
for c in d["checks"]: print(c["command"][0].split("/")[-1], c["status"], (c.get("stdout") or "").strip().splitlines()[:1])
PY
fi

if want 4; then
sec "4 kernel workloads on side $(basename $SNAP): export, compile, oracle check, kernel count, ABBA timing"
for w in fam04/949x25x227/normal fam04/1775x4322x952/normal fam01/2048x2048x2048/normal fam01/2048x2048x2048/scaled \
         fam07/5x3072/normal fam11/3x8x233x233x128/normal fam17/1x32x32x32x32x3/normal fam21/113x8835x1/normal; do
  echo "--- $w"; $PY tools/run_workload.py $w --side v1=$SNAP --out $OUT/runs 2>&1 | last 1200
done
fi

if want 5; then
sec "5 what XLA generated (kernels per program, library calls, autotune cache)"
$PY - <<PY
import json, glob, os, re
for p in sorted(glob.glob("$OUT/runs/*/run.json")):
    r = json.load(open(p)); s = r["sides"]["v1"]
    meta = json.load(open(os.path.join("artifacts/compile", s["compile_key"][:32], "meta.json")))
    ex = meta["executables"]; prog = meta["program"]
    hlo = open(os.path.join(prog, "optimized_hlo.txt")).read() if prog else ""
    t = {}
    for mode in ("cold", "warm"):
        f = "$OUT/runs/timing/%s__%s.json" % (r["wid"].replace("/", "__"), mode)
        if os.path.exists(f):
            d = json.load(open(f)); a = d["halves"]["a"]["v1"]; b = d["halves"]["b"]["v1"]
            t[mode] = {"median_us": round(sorted(a + b)[len(a + b) // 2], 2), "half_medians_us": [round(sorted(a)[len(a)//2], 2), round(sorted(b)[len(b)//2], 2)], "k": d["k"]["v1"]}
    print(json.dumps({"wid": r["wid"], "check": s.get("check", {}).get("passed"), "compile_s": s["compile_wall_s"], "compile_error": (s.get("compile_error") or "")[:300],
                      "ptx_kernels": sum(k.startswith("ptx::") for k in ex), "hlo_units": sum(k.startswith("hlo::") for k in ex),
                      "custom_calls": sorted(set(re.findall(r'custom_call_target="([^"]+)"', hlo))), "fusion_kinds": sorted(set(re.findall(r"kind=(k\w+)", hlo))),
                      "backend_kinds": sorted(set(re.findall(r'"kind":"([^"]+)"', hlo)))[:6],
                      "autotune_files": len(os.listdir(os.path.join(prog, "autotune"))) if prog else None,
                      "dump_suffixes": sorted({f.split(".")[-1] for f in os.listdir(os.path.join(prog, "dump"))})[:12] if prog else None,
                      "check_detail": {k: v for k, v in (s.get("check", {}).get("check") or {}).items() if k in ("rel_frobenius", "max_ratio_to_bound", "max_abs_err", "error")},
                      "timing": t, "timing_skipped": r["timing"].get("skipped"), "timing_records": r["timing"].get("records")}))
PY
fi

if want 7; then
sec "7 three copies of one compiler as v1, vr, cand: identity must say unchanged, programs timed once"
for n in A B C; do [ -d $OUT/side$n ] || { mkdir -p $OUT/side$n/lib && cp $SNAP/lib/xla_cuda_plugin.so $OUT/side$n/lib/ && cp $SNAP/snapshot.json $OUT/side$n/; }; done
$PY tools/run_workload.py fam04/43x2549x28/normal --side v1=$OUT/sideA --side vr=$OUT/sideB --side cand=$OUT/sideC --out $OUT/runs3 2>&1 | last 900
$PY -c "
import json; i = json.load(open('$OUT/runs3/fam04__43x2549x28__normal/identity.json'))
print({k: i[k] for k in ('changed_vs_vr', 'changed_vs_v1', 'program_identical_vs_vr', 'changed_dispatches_vs_vr')})
r = json.load(open('$OUT/runs3/fam04__43x2549x28__normal/run.json')); print('aliases', r['timing'].get('aliases'))
at = {s: v.get('autotune') or {} for s, v in r['sides'].items()}
print('autotune', at)
# the first side fills its cache; the later sides must receive those entries and tune nothing themselves
n = at['v1'].get('autotune_cache_files')
print('seeding_ok', bool(n) and all(at[s].get('autotune_seeded_files') == n and at[s].get('autotune_tuned_here') == 0 for s in ('vr', 'cand')))"
fi

if want 8; then
sec "8 autotune noise: the same module compiled 3 times from empty caches (same compiler)"
W=fam01/2048x2048x2048/normal
TAG=$($PY -c "import sys; sys.path.insert(0, 'tools'); from harness import common as C; print(C.FRONTEND_TAG)")
MLIR=artifacts/mlir/$TAG/fam01/2048x2048x2048/w.mlir   # exported by step 4 under the current frontend definition
for i in 1 2 3; do
  env -u XLA_FLAGS JAX_PLATFORMS=cuda XLA_SIDE_PLUGIN=$SNAP/lib/xla_cuda_plugin.so $PY -I tools/harness/xla_side.py compile $MLIR $OUT/noise/c$i 2>&1 | grep -v "^W0\|^I0" | last 200
done
$PY - <<PY
import sys, json; sys.path.insert(0, "tools")
import run_workload as RW
hs = [RW.executables("$OUT/noise/c%d" % i) for i in (1, 2, 3)]
print("program hashes:", [RW.program_hash(h)[:12] for h in hs], "| identical:", len({RW.program_hash(h) for h in hs}) == 1)
for i in (2, 3):
    print("units differing between compile 1 and compile %d:" % i, sorted(k for k in set(hs[0]) | set(hs[i - 1]) if hs[0].get(k) != hs[i - 1].get(k))[:8])
import re
for i in (1, 2, 3):
    hlo = open("$OUT/noise/c%d/optimized_hlo.txt" % i).read()
    print(i, sorted(set(re.findall(r'custom_call_target="([^"]+)"', hlo))), re.findall(r'"triton_gemm_config":\{[^}]*\}|block_level_fusion_config[^}]*\}', hlo)[:2])
PY
echo "--- and each compiled once more, seeded with its own autotune cache: the seed must decide the program"
for i in 1 2 3; do
  env -u XLA_FLAGS JAX_PLATFORMS=cuda XLA_SIDE_PLUGIN=$SNAP/lib/xla_cuda_plugin.so $PY -I tools/harness/xla_side.py compile $MLIR $OUT/noise/s$i --seed-autotune $OUT/noise/c$i/autotune 2>&1 | grep -v "^W0\|^I0" | last 200
done
$PY - <<PY
import sys, json; sys.path.insert(0, "tools")
import run_workload as RW
ok = True
for i in (1, 2, 3):
    c, s = (RW.program_hash(RW.executables("$OUT/noise/%s%d" % (k, i))) for k in "cs")
    cj = json.load(open("$OUT/noise/s%d/compile.json" % i))
    same = c == s and cj.get("autotune_tuned_here") == 0 and cj.get("autotune_seeded_files", 0) > 0
    ok = ok and same
    print(i, "fresh", c[:12], "seeded", s[:12], {k: cj.get(k) for k in ("autotune_seeded_files", "autotune_tuned_here", "autotune_cache_files")}, "reproduced" if same else "NOT REPRODUCED")
print("seeded compiles reproduce their seeds:", ok)
PY
fi

if want 9; then
sec "9 expert runnability sampling: Ampere CUTLASS example programs, built for sm_80, no source change"
CL=$ROOT/src/cutlass; EB=$OUT/expert_examples; mkdir -p $EB
# The flags are the ones CUTLASS's own CMake build gives nvcc (CMakeLists.txt: --expt-relaxed-constexpr,
# CUTLASS_ENABLE_TENSOR_CORE_MMA), plus the target. Neither a build nor an exit code is a verdict: with
# these flags both controls build for sm_80 and exit 0; example 58 prints "Failed" and example 48 prints
# "This example requires a GPU of NVIDIA's Hopper Architecture". So the unit's own output is read too.
# (For a paired expert the verdict is the float64 oracle; this step only samples what builds and runs.)
build_run() {  # name, source file, expected: pass|fail
  t0=$(date +%s)
  nvcc -std=c++17 -O3 -DNDEBUG -arch=sm_80 --expt-relaxed-constexpr -DCUTLASS_ENABLE_TENSOR_CORE_MMA=1 -I$CL/include -I$CL/tools/util/include -I$CL/examples/common -I$(dirname $CL/$2) $CL/$2 -o $EB/$1 > $EB/$1.build.log 2>&1; brc=$?
  rrc=NA; [ $brc -eq 0 ] && { timeout 600 $EB/$1 > $EB/$1.run.log 2>&1; rrc=$?; }
  verdict=fail
  [ $brc -eq 0 ] && [ "$rrc" = 0 ] && ! grep -q -i "^failed\|insufficient resources\|requires a device\|requires a GPU\|not supported" $EB/$1.run.log && verdict=pass
  echo "{\"unit\": \"$2\", \"expected\": \"$3\", \"verdict\": \"$verdict\", \"as_expected\": $([ $verdict = $3 ] && echo true || echo false), \"build_rc\": $brc, \"run_rc\": \"$rrc\", \"build_s\": $(( $(date +%s) - t0 )), \"last\": \"$(tail -1 $EB/$1.run.log 2>/dev/null | tr -d '\"\\\\' | cut -c1-120)\"}"
}
build_run ex14 examples/14_ampere_tf32_tensorop_gemm/ampere_tf32_tensorop_gemm.cu pass
build_run ex16 examples/16_ampere_tensorop_conv2dfprop/ampere_tensorop_conv2dfprop.cu pass
build_run ex18 examples/18_ampere_fp64_tensorop_affine2_gemm/ampere_fp64_tensorop_affine2_gemm.cu pass
build_run ex23 examples/23_ampere_gemm_operand_reduction_fusion/ampere_gemm_operand_reduction_fusion.cu pass
build_run ex27 examples/27_ampere_3xtf32_fast_accurate_tensorop_gemm/27_ampere_3xtf32_fast_accurate_tensorop_gemm.cu pass
build_run ex35 examples/35_gemm_softmax/gemm_softmax.cu pass
build_run ex47 examples/47_ampere_gemm_universal_streamk/ampere_gemm_universal_streamk.cu pass
build_run ex42 examples/42_ampere_tensorop_group_conv/ampere_tensorop_group_conv.cu pass
echo "negative controls (kernels for later GPUs: must not build, or must not pass, on sm_80):"
build_run neg48 examples/48_hopper_warp_specialized_gemm/48_hopper_warp_specialized_gemm.cu fail
build_run neg58 examples/58_ada_fp8_gemm/ada_fp8_gemm.cu fail
fi

if want 10; then
sec "10 whole model: KernelBench level 3 ResNet18 (problem 9)"
JAX_PLATFORMS=cpu $PY -I tools/models.py prepare 9 2>&1 | grep -v "^W0\|^I0" | last 400
timeout 2700 $PY tools/run_workload.py model/L3_9/h0 --side v1=$SNAP --out $OUT/runs --dispatches 2>&1 | last 1500
fi

if want 12; then
sec "12 cache lock across nodes: an ended job's lock is taken over, a running job's lock is left alone"
# The holder of a lock on another node is judged through squeue (tools/harness/common.py holder_alive),
# so this step also shows that the Slurm client answers on this node. OLD_JOB is any job that has ended.
# The two "waiting_for" lines are the caller's notice about each planted lock; the last line is the result.
$PY tacc/lock_check.py $OUT/lockcheck --old-job ${OLD_JOB:-3612928} 2>&1 | cut -c1-900; echo "rc=${PIPESTATUS[0]}"
fi

sec "11 SU usage of this job so far"; sacct -j $SLURM_JOB_ID --format=JobID,Elapsed,AllocTRES%40 -n | head -2
sec "done"
