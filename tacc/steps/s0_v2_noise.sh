# v2 S0 step 6 on the v2 node (a full gpu-a100 node, not v1's gpu-a100-small VMs): timing noise (MEASUREMENT.md section 11)
# and autotune noise (section 9 rule 6) with XLA v1 on round-1 workloads of v2. Records under versions/v1/, never overwritten.
export CUDA_VISIBLE_DEVICES=0
module load cuda/12.8 >/dev/null 2>&1
PY=$ROOT/venvs/xla/bin/python
SNAP=$ROOT/snapshots/v1
# small (one decode step), medium (prefill, several kernels per call), large GEMM-bound (SwiGLU)
WIDS="v2a_dec_f16/1x16x16x1x16384x128x0x0x2/normal v2a_prefill_f16/4x32x8x2048x64x1x0/normal v2_swiglu_bf16/2048x11008x4096/normal"
OUT=versions/v1/timing_noise_v2node
if [ -f $OUT/timing_noise.json ]; then echo "$OUT exists"; else
  echo "## timing noise: $WIDS"
  PYTHONUNBUFFERED=1 $PY tacc/timing_noise.py $SNAP $OUT $WIDS --reps 4 2>&1 | awk '!/^[WI]0/ { print substr($0, 1, 1800); fflush() }'
fi
AT=versions/v1/autotune_noise_v2.json
if [ -f $AT ]; then echo "$AT exists"; else
  echo "## autotune noise: 3 compiles from empty caches + 1 seeded, per workload"
  PYTHONUNBUFFERED=1 $PY tacc/autotune_noise.py $SNAP artifacts/s0_autotune_noise_v2 $AT $WIDS 2>&1 | awk '!/^[WI]0/ && !/^CAPPED/ { print substr($0, 1, 900); fflush() }'
fi
