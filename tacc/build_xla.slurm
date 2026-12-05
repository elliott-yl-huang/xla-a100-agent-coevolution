#!/bin/bash
#SBATCH -J v2_build
#SBATCH -p development
#SBATCH -N 1
#SBATCH -n 128
#SBATCH -t 02:00:00
#SBATCH -A ASC26098
#SBATCH -o /work/11944/elliott_yl_huang/ls6/xla_a100_v2/logs/build.%j.out
# Build the PJRT GPU plugin (and the inspection tools) of the XLA ref checked out in $ROOT/src/xla,
# with the flags of config/experiment.json -> xla_v1.bazel_flags, then snapshot it.
# The flags follow the jax release build of the cuda12 plugin: clang compiles the CUDA sources,
# because nvcc 12.9 cannot parse the toolchain's libc++ 22 headers (job 3613009 failed on that with
# XLA's own --config=pjrt_x86_cuda12_release).
#   sbatch tacc/build_xla.slurm                 # v1 (the tag v1), snapshot name "v1"
#   sbatch --export=ALL,XLA_REF=r01/c1-foo,SNAP_NAME=r01-c1 tacc/build_xla.slurm
#
# Why a container: XLA's hermetic toolchain ships clang 22, which needs glibc >= 2.34 to RUN.
# Lonestar6 is Rocky 8 (glibc 2.28), so the build runs inside XLA's official build image
# (docs/build_from_source.md) under Apptainer. The toolchain still links against its own old-glibc
# sysroot, so the plugin it produces loads on the host, like the jax wheels do.
# A CPU node is enough: CUDA comes from Bazel's hermetic toolchain, no GPU is used to build.
# Bazel's output tree is on the node-local /tmp (fast, lost with the job); the disk and repository
# caches on $SCRATCH make the next build incremental. Lustre refuses some of the disk cache's renames
# ("Device or resource busy" warnings in the log); those entries are simply not cached.
ROOT=$WORK/xla_a100_v2
REPO=$ROOT/repo
SRC=$ROOT/src/xla
REF=${XLA_REF:-v1}
NAME=${SNAP_NAME:-v1}
PY=$ROOT/venvs/xla/bin/python
FLAGS=${BAZEL_FLAGS:-$($PY -c "import json; print(' '.join(json.load(open('$REPO/config/experiment.json'))['xla_v1']['bazel_flags']))")}
[ -n "$FLAGS" ] || { echo "no bazel flags (config/experiment.json xla_v1.bazel_flags)"; exit 7; }
echo "bazel flags: $FLAGS"
TARGETS=${BAZEL_TARGETS:-//xla/pjrt/c:pjrt_c_api_gpu_plugin.so //xla/tools:hlo-opt //xla/tools/multihost_hlo_runner:hlo_runner_main //xla/tools:run_hlo_module}
IMAGE=${BUILD_IMAGE:-docker://us-docker.pkg.dev/ml-oss-artifacts-published/ml-public-container/ml-build:latest}
SIF=$ROOT/containers/ml-build.sif
CACHE=$SCRATCH/xla_a100
mkdir -p $CACHE/bazel_disk_cache $CACHE/bazel_repo_cache /tmp/$USER/bazel $ROOT/snapshots $ROOT/containers $ROOT/cache/bazelisk $ROOT/cache/apptainer
# Lonestar6 exports OMP_NUM_THREADS=1, and GNU nproc obeys that variable: plain `nproc` says 1 on a
# 128-core node. Unset it and count cores with `nproc --all`.
unset OMP_NUM_THREADS; NC=$(nproc --all); echo "cores: $NC"
if [ "$NC" -lt 16 ]; then echo "only $NC cores: refusing to build"; exit 4; fi
hostname; free -g | sed -n 2p; df -h /tmp | tail -1
module load tacc-apptainer >/dev/null 2>&1; which apptainer || { echo "no apptainer on this node"; exit 5; }
export APPTAINER_CACHEDIR=$ROOT/cache/apptainer APPTAINER_TMPDIR=/tmp/$USER
if [ ! -f $SIF ]; then
  t0=$(date +%s); apptainer pull $SIF $IMAGE 2>&1 | tail -5; echo "IMAGE_PULL rc=$? wall_s=$(( $(date +%s) - t0 ))"
fi
ls -la $SIF || exit 6
cd $SRC || exit 2
git status --porcelain --untracked-files=no | head -5
git checkout -q $REF || exit 3
git log -1 --format='%H %s'
JOBS=$(( NC * 3 / 4 ))
cat > /tmp/$USER/build_inside.sh <<INNER
set -x
cat /etc/os-release | head -2; ldd --version | head -1
cd $SRC
export USE_BAZEL_VERSION=\$(cat .bazelversion) BAZELISK_HOME=$ROOT/cache/bazelisk
BZ="$ROOT/bin/bazelisk --output_user_root=/tmp/$USER/bazel"
\$BZ build $FLAGS --disk_cache=$CACHE/bazel_disk_cache --repository_cache=$CACHE/bazel_repo_cache \\
    --jobs=$JOBS --local_ram_resources=HOST_RAM*.75 --verbose_failures --keep_going \\
    $TARGETS > /tmp/$USER/bazel_build.log 2>&1
rc=\$?
grep -a "^ERROR: " /tmp/$USER/bazel_build.log | sed 's/Compiling [^ ]* failed/Compiling X failed/' | cut -c1-300 | sort | uniq -c | sort -rn | head -12
grep -a -v "^\[\|^WARNING: Remote Cache\|^java\.\|^[[:space:]]*at \|^com\.google\|Suppressed:\|\.\.\. [0-9]* more" /tmp/$USER/bazel_build.log | tail -25 | cut -c1-600
echo "BAZEL_BUILD rc=\$rc"
\$BZ info $FLAGS bazel-bin 2>/dev/null > /tmp/$USER/bazel_bin_path
\$BZ shutdown >/dev/null 2>&1
exit \$rc
INNER
t0=$(date +%s)
apptainer exec --bind /work --bind /scratch --bind /tmp $SIF bash /tmp/$USER/build_inside.sh
rc=$?
echo "BUILD rc=$rc wall_s=$(( $(date +%s) - t0 ))"
cp /tmp/$USER/bazel_build.log $ROOT/logs/bazel_build.$SLURM_JOB_ID.log 2>/dev/null
BIN=$(cat /tmp/$USER/bazel_bin_path 2>/dev/null)
ls -la $BIN/xla/pjrt/c/pjrt_c_api_gpu_plugin.so $BIN/xla/tools/hlo-opt $BIN/xla/tools/multihost_hlo_runner/hlo_runner_main $BIN/xla/tools/run_hlo_module 2>&1
if [ -f "$BIN/xla/pjrt/c/pjrt_c_api_gpu_plugin.so" ]; then
  echo "--- does the plugin load on the host (glibc $(ldd --version | head -1 | awk '{print $NF}'))?"
  ldd $BIN/xla/pjrt/c/pjrt_c_api_gpu_plugin.so 2>&1 | grep -i "not found" | head -5; echo "ldd not-found lines: $(ldd $BIN/xla/pjrt/c/pjrt_c_api_gpu_plugin.so 2>&1 | grep -c -i 'not found')"
  cd $REPO && $PY tools/snapshot_build.py bazel $BIN $ROOT/snapshots/$NAME --source $SRC --flags="$FLAGS"
  cat $ROOT/snapshots/$NAME/SHA256SUMS
fi
echo "BUILD_JOB_DONE rc=$rc"
