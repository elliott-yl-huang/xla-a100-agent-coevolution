# v2 node step, round r04 S2-S4 (written 2026-11-30; training workloads only, no evaluation data). Experiment X2B for gap
# r04-g2, the three-compile check of references/MEASUREMENT.md section 9 extended: the f32 (precision HIGHEST)
# 2048x2048x2048 GEMMs compiled to different backends in different compiles of the same module (v1's compile, the
# pairing's v3 compile and X2A's logged v3 compile: Triton, Triton, cuBLAS for layout (1,0,1); cuBLAS, Triton, cuBLAS for
# (0,0,1)), while the autotuner's logs of X2A measured cuBLAS 1.45-1.51x faster than its best Triton config. Compiles
# only (nothing run or timed), exp side = v3 from an empty autotune cache, each in its own output directory (a run
# directory holds one compile per workload):
#   L1-L5: xla_dump_autotune_logs_to (field 576), the autotuner's measured times of every candidate;
#   N1-N3: no log, one default-valued option each (xla_gpu_cublas_fallback=true, xla_gpu_exhaustive_tiling_search=false,
#          xla_gpu_autotune_level=4: fields 247, 219, 123, defaults in debug_options_flags.cc) so that the compile key and
#          the compile are new while the options are not: does logging itself change the choice?
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME=/opt/apps/cuda/12.8 EXPERT_SOURCES=$ROOT/src EXPERT_BUILDS=$ROOT/expert_builds
module load cuda/12.8 >/dev/null 2>&1
p=$(command -v ptxas)
[ "$p" = /opt/apps/cuda/12.8/bin/ptxas ] || { echo "ptxas on PATH is '$p', not CUDA 12.8's: refusing to compile on $(hostname)"; exit 7; }
PY=$ROOT/venvs/xla/bin/python
V1=$ROOT/snapshots/v1; V3=$ROOT/snapshots/v3
[ -f $V1/lib/xla_cuda_plugin.so ] && [ -f $V3/lib/xla_cuda_plugin.so ] || { echo "a snapshot is missing"; exit 2; }
X=rounds/r04/inspect/experiments
W=(v2e_gemm_f32/2048x2048x2048x1x0x1/normal v2e_gemm_f32/2048x2048x2048x0x0x1/normal)
mkdir -p $X/x2b_logs
for w in "${W[@]}"; do
  safe=$(echo $w | sed 's|/|__|g')
  for i in 1 2 3 4 5; do
    out=$X/x2b_L$i; mkdir -p $out/logs
    $PY tools/run_workload.py $w --side v1=$V1 --side exp=$V3 "--exp-flags=xla_dump_autotune_logs_to=$PWD/$X/x2b_logs/$safe.L$i.textproto" \
      --steps compile --out $out >> $out/logs/$safe.log 2>&1 < /dev/null; echo "--- $w L$i rc=$?"
  done
  i=0
  for f in xla_gpu_cublas_fallback=true xla_gpu_exhaustive_tiling_search=false xla_gpu_autotune_level=4; do
    i=$((i + 1)); out=$X/x2b_N$i; mkdir -p $out/logs
    $PY tools/run_workload.py $w --side v1=$V1 --side exp=$V3 "--exp-flags=$f" --steps compile --out $out >> $out/logs/$safe.log 2>&1 < /dev/null
    echo "--- $w N$i ($f) rc=$?"
  done
done
echo "## done"
