# v2 node step, round r05 S6 (written 2026-12-02): the GPU-only Bazel test target of candidate c1 on the held A100 node,
# //xla/backends/gpu/transforms:cudnn_fused_conv_rewriter_test_a100 (an xla_test with backends a100 / nvgpu_any: its tests
# need a GPU, so tacc/candidate_s6.slurm can build but not run them on its CPU node). No earlier round ran a GPU-tagged Bazel
# test; this is the first such step.
#   1. In the build container (with --nv), with the run's Bazel flags and the shared disk cache that the CPU build job filled
#      (job 3632494 built this target): bazel run --script_path writes the test's launcher without running it (so that the
#      run-time environment below cannot touch the build's cache keys). The target is sharded, and `bazel run` refuses a
#      sharded test unless --test_sharding_strategy=disabled (added 2026-12-03 after step 264b, whose build itself completed:
#      13835 disk cache hits, 11 local actions; a test option, expected to leave the build actions' cache keys unchanged).
#   2. The launcher runs every test of the binary (gtest, one process; GTEST_FILTER to narrow it) with the libraries the
#      snapshots load at run time: the binary is linked against CUDA stubs (--config=cuda_libraries_from_stubs), so the xla
#      venv's NVIDIA wheels (cuDNN 9.28.1, cuBLAS, ...) go first on LD_LIBRARY_PATH, and CUDA 12.8's ptxas first on PATH.
#      Bazel's launcher (`exec env ... test-setup.sh`) sets the test's LD_LIBRARY_PATH and PATH to the values of the bazel run
#      invocation, overriding the caller's (step 264c: LD_LIBRARY_PATH=/.singularity.d/libs only, so the fixture could not
#      load the CUDA libraries), so both are given to bazel run as --test_env values (added 2026-12-03); the exports in the
#      run script below no longer reach the test.
# Both are recorded with tools/build_and_test.py --phase dev under rounds/r05/candidates/c1/s6_dev/build_and_tests/.
# Env: XLA_REF (default r05/c1-int8-requant-epilogue), NAME (step name suffix, e.g. _v4 for a baseline run on v4),
# GTEST_FILTER (default *), PHASE (dev, default: S6, records under candidates/c1/s6_dev/; gate: merge-gate M1 after
# freeze.json, records under candidates/c1/build_and_tests/, XLA_REF then the frozen commit).
set -u
echo "## r05_c1_gpu_tests on $(hostname) at $(date -u +%FT%TZ): PHASE=${PHASE:-dev} XLA_REF=${XLA_REF:-r05/c1-int8-requant-epilogue} NAME=${NAME:-}"
# Lmod's module loads run with set +u (fixed 2026-12-03): `module load tacc-apptainer` sources Apptainer 1.1.8's bash
# completion, which reads the unset BASH_COMPLETION_DEBUG; under set -u that ended this script silently (its message went
# to /dev/null) with rc 1 in steps 263c and 264a, before its first line of output.
export CUDA_VISIBLE_DEVICES=0
set +u; module load cuda/12.8 >/dev/null 2>&1; set -u
p=$(command -v ptxas)
[ "$p" = /opt/apps/cuda/12.8/bin/ptxas ] || { echo "ptxas on PATH is '$p', not CUDA 12.8's: refusing to compile on $(hostname)"; exit 7; }
ROOT=$WORK/xla_a100_v2; REPO=$ROOT/repo; SRC=$ROOT/src/xla
XLA_REF=${XLA_REF:-r05/c1-int8-requant-epilogue}
NAME=${NAME:-}
CDIR=$REPO/rounds/r05/candidates/c1
PHASE=${PHASE:-dev}
case $PHASE in dev) SDIR=s6_dev ;; gate) SDIR=. ;; *) echo "PHASE must be dev or gate"; exit 9 ;; esac
PY=$ROOT/venvs/xla/bin/python
FLAGS=$($PY -c "import json; print(' '.join(json.load(open('$REPO/config/experiment.json'))['xla_v1']['bazel_flags']))")
[ -n "$FLAGS" ] || { echo "no bazel flags"; exit 7; }
SIF=$ROOT/containers/ml-build.sif
CACHE=$SCRATCH/xla_a100
T=//xla/backends/gpu/transforms:cudnn_fused_conv_rewriter_test_a100
set +u; module load tacc-apptainer >/dev/null 2>&1; set -u
which apptainer > /dev/null || { echo "no apptainer on this node"; exit 5; }
export APPTAINER_CACHEDIR=$ROOT/cache/apptainer APPTAINER_TMPDIR=/tmp/$USER
mkdir -p /tmp/$USER/bazel $CACHE/bazel_disk_cache $CACHE/bazel_repo_cache
cd $SRC || exit 2
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "the XLA clone has uncommitted changes"; exit 3; }
git checkout -q $XLA_REF || exit 3
echo "candidate: $(git log -1 --format='%H %s')"
NC=$(nproc --all); JOBS=$(( NC * 3 / 4 ))
BZ="$ROOT/bin/bazelisk --output_user_root=/tmp/$USER/bazel"
COMMON="$FLAGS --disk_cache=$CACHE/bazel_disk_cache --repository_cache=$CACHE/bazel_repo_cache --jobs=$JOBS --local_ram_resources=HOST_RAM*.6"
NVLIB=$(ls -d $ROOT/venvs/xla/lib/python3*/site-packages/nvidia/*/lib | tr '\n' ':')
L=/tmp/$USER/run_conv_test$NAME.sh
cat > /tmp/$USER/gpu_test_build.sh <<INNER
cd $SRC
export USE_BAZEL_VERSION=\$(cat .bazelversion) BAZELISK_HOME=$ROOT/cache/bazelisk
$BZ run $COMMON --verbose_failures --test_sharding_strategy=disabled --test_env=LD_LIBRARY_PATH=${NVLIB}/.singularity.d/libs --test_env=PATH=/opt/apps/cuda/12.8/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin --script_path=$L $T > /tmp/$USER/bazel_gpu_build.log 2>&1
rc=\$?
grep -a "^ERROR: \|error: \|^FAILED:" /tmp/$USER/bazel_gpu_build.log | cut -c1-400 | head -30
grep -a "processes:\|INFO: Build completed\|cache hit\|disk cache hit" /tmp/$USER/bazel_gpu_build.log | tail -4 | cut -c1-300
echo "BAZEL_RUN_SCRIPT rc=\$rc launcher=$L"
$BZ shutdown >/dev/null 2>&1
exit \$rc
INNER
cat > /tmp/$USER/gpu_test_run.sh <<INNER
export LD_LIBRARY_PATH=${NVLIB}\${LD_LIBRARY_PATH:-} PATH=/opt/apps/cuda/12.8/bin:\$PATH
echo "ptxas: \$(command -v ptxas)"; nvidia-smi -L
bash $L --gtest_filter="${GTEST_FILTER:-*}" > /tmp/$USER/gpu_test_run$NAME.log 2>&1
rc=\$?
grep -a -E "^\[ *(RUN|OK|FAILED|PASSED|SKIPPED|==========) |FAILED TEST|tests? ran" /tmp/$USER/gpu_test_run$NAME.log | tail -300
echo "GPU_TEST rc=\$rc"
exit \$rc
INNER
RUN="apptainer exec --nv --bind /work --bind /scratch --bind /tmp --bind /opt/apps $SIF bash"
cd $REPO
echo "## build (bazel run --script_path)"
# Cap class other (32G), not build (200G): the held gpu-a100-small nodes have about 63 GB available, below the build
# cap, so capped.sh would refuse it (rounds/r05 ledger, harness_mistake of 2026-12-02 on step 263a). The binary comes from the
# disk cache that the CPU build filled (EXTRA_TARGETS), so this step fetches and writes a launcher; it compiles nothing.
rm -f "$L"   # never run a launcher left by an earlier run
$PY tools/build_and_test.py $CDIR gpu_build_cudnn_fused_conv_rewriter_test$NAME --phase $PHASE --cap other -- $RUN /tmp/$USER/gpu_test_build.sh 2>&1 | tail -2 | cut -c1-500; brc=${PIPESTATUS[0]}
grep -a "BAZEL_RUN_SCRIPT\|^ERROR" $CDIR/$SDIR/build_and_tests/gpu_build_cudnn_fused_conv_rewriter_test$NAME.log | head -10 | cut -c1-400
cp /tmp/$USER/bazel_gpu_build.log $ROOT/logs/bazel_gpu_build.$NODE_JOB_ID$NAME.log 2>/dev/null
if [ $brc -ne 0 ] || [ ! -f "$L" ]; then echo "the build step failed (build_and_test.py rc $brc) or wrote no launcher"; git -C $SRC checkout -q v1; exit 1; fi
echo "## run (all tests of the binary; filter ${GTEST_FILTER:-*})"
$PY tools/build_and_test.py $CDIR gpu_test_cudnn_fused_conv_rewriter_test$NAME --phase $PHASE --cap other -- $RUN /tmp/$USER/gpu_test_run.sh 2>&1 | tail -2 | cut -c1-500; trc=${PIPESTATUS[0]}
grep -a -E "FAILED|PASSED|SKIPPED\] [0-9]|GPU_TEST" $CDIR/$SDIR/build_and_tests/gpu_test_cudnn_fused_conv_rewriter_test$NAME.log | tail -40 | cut -c1-300
cp /tmp/$USER/gpu_test_run$NAME.log $ROOT/logs/gpu_test_run.$NODE_JOB_ID$NAME.log 2>/dev/null
git -C $SRC checkout -q v1
# the step's exit code is the test step's (build_and_test.py: 0 when the test command exited 0, else 1); before
# 2026-12-03 it was always 0 here (step 264c reported rc 0 for a test that aborted with 134)
echo "## done (test step: build_and_test.py rc $trc)"
exit $trc
