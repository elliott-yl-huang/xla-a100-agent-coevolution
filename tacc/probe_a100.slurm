#!/bin/bash
#SBATCH -J v2_probe
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:40:00
#SBATCH -A ASC26098
#SBATCH -o /work/11944/elliott_yl_huang/ls6/xla_a100_v2/logs/probe.%j.out
# Environment probe for the XLA/A100 port. Read-only except for files under $ROOT/probe/<jobid>.
ROOT=$WORK/xla_a100_v2
OUT=$ROOT/probe/$SLURM_JOB_ID
mkdir -p $OUT && cd $OUT
sec() { echo; echo "######## $*"; }
module load cuda/12.8 >/dev/null 2>&1
X=$ROOT/venvs/xla/bin/python; M=$ROOT/venvs/main/bin/python

sec "node"; hostname; date -u +%FT%TZ; nproc; free -g | head -2; df -h /tmp | tail -1; ulimit -v; cat /etc/os-release | head -2
sec "gpu"; nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version,utilization.gpu --format=csv; nvidia-smi | head -20
sec "toolkit"; which nvcc ncu; nvcc --version | tail -1; ncu --version 2>&1 | head -3
sec "internet from compute node"; for u in https://pypi.org/simple/jax/ https://github.com/openxla/xla https://storage.googleapis.com; do curl -s -o /dev/null -w "$u %{http_code}\n" --max-time 15 $u; done
sec "memory capping support"; systemd-run --user --scope -q -p MemoryMax=1G true 2>&1 | head -2; echo "systemd-run rc=$?"; cat /proc/self/cgroup | head -3

sec "torch (main venv)"; $M - <<'PY'
import torch, json
print(json.dumps({"torch": torch.__version__, "cuda": torch.cuda.is_available(), "cuda_runtime": torch.version.cuda,
                  "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                  "cudnn": torch.backends.cudnn.version()}))
if torch.cuda.is_available():
    a = torch.randn(1024, 1024, device="cuda", dtype=torch.float16); b = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
    c = a @ b; torch.cuda.synchronize(); print("torch fp16 gemm ok", tuple(c.shape))
PY

sec "jax (xla venv), plain run"; $X $ROOT/repo/tacc/probe_jax.py $OUT/jax_plain 2>&1 | grep -v "^W0000\|^I0000" | cut -c1-2500

sec "ncu on the jax process, cold, NVTX range"; 
ncu --cache-control all --clock-control none --metrics gpu__time_duration.sum --csv --log-file $OUT/ncu_cold.csv \
    --nvtx --nvtx-include "timed/" $X $ROOT/repo/tacc/probe_jax.py $OUT/jax_ncu > $OUT/ncu_cold.stdout 2>&1
echo "ncu rc=$?"; tail -5 $OUT/ncu_cold.stdout | cut -c1-600; echo "csv lines: $(wc -l < $OUT/ncu_cold.csv 2>/dev/null)"; head -6 $OUT/ncu_cold.csv 2>/dev/null | cut -c1-400

sec "ncu without NVTX filter (launch counting)"; 
ncu --cache-control all --clock-control none --metrics gpu__time_duration.sum --csv --log-file $OUT/ncu_all.csv \
    $X $ROOT/repo/tacc/probe_jax.py $OUT/jax_ncu_all --iters 5 > $OUT/ncu_all.stdout 2>&1
echo "ncu rc=$?"; echo "csv lines: $(wc -l < $OUT/ncu_all.csv 2>/dev/null)"; cut -d, -f5 $OUT/ncu_all.csv 2>/dev/null | sort | uniq -c | sort -rn | head -12

sec "expert runnability: CUTLASS Ampere example 14 (tf32 tensor-op GEMM), nvcc -arch=sm_80"
CL=$ROOT/src/cutlass
t0=$(date +%s)
nvcc -std=c++17 -O3 -arch=sm_80 -I$CL/include -I$CL/tools/util/include -I$CL/examples/common \
     $CL/examples/14_ampere_tf32_tensorop_gemm/ampere_tf32_tensorop_gemm.cu -o $OUT/ex14 > $OUT/ex14.build.log 2>&1
echo "build rc=$? wall=$(( $(date +%s) - t0 ))s"; tail -3 $OUT/ex14.build.log
$OUT/ex14 > $OUT/ex14.run.log 2>&1; echo "run rc=$?"; tail -4 $OUT/ex14.run.log

sec "negative control: CUTLASS Hopper example 48 (WGMMA) must not build for sm_80"
nvcc -std=c++17 -O3 -arch=sm_80 -I$CL/include -I$CL/tools/util/include -I$CL/examples/common \
     $CL/examples/48_hopper_warp_specialized_gemm/48_hopper_warp_specialized_gemm.cu -o $OUT/ex48 > $OUT/ex48.build.log 2>&1
echo "build rc=$? (expected non-zero, or a binary that refuses to run)"; grep -m3 -i "error\|sm90\|requires" $OUT/ex48.build.log | cut -c1-300
[ -x $OUT/ex48 ] && { $OUT/ex48 > $OUT/ex48.run.log 2>&1; echo "run rc=$?"; tail -3 $OUT/ex48.run.log | cut -c1-300; }

sec "bazelisk"; $ROOT/bin/bazelisk --version 2>&1 | tail -1
sec "done"; date -u +%FT%TZ
