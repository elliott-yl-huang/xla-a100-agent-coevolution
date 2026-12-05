#!/bin/bash
#SBATCH -J xla_cand
#SBATCH -p development
#SBATCH -N 1
#SBATCH -n 128
#SBATCH -t 01:45:00
#SBATCH -A ASC26098
#SBATCH -o /work/11944/elliott_yl_huang/ls6/xla_a100/logs/cand.%j.out
# S6 of one candidate, on a CPU node (references/TOOLS.md "S6 build and tests"): build the candidate
# branch with the flags every version is built with, snapshot it, run its Bazel tests, then look at
# what it does to the round's modules without a device. Every build and test is a recorded dev step
# (tools/build_and_test.py --phase dev, under rounds/<round>/candidates/<cand>/s6_dev/).
#   sbatch --export=ALL,ROUND=r01,CAND=c1,XLA_REF=r01/c1-triton-sibling-mof,SNAP_NAME=r01-c1,\
#          TESTS="//xla/backends/gpu/transforms:multi_output_fusion_test",RUNS_FILE=/abs/deviceless.tsv,\
#          VMODULE=multi_output_fusion=3 tacc/candidate_s6.slurm
# ROUND, CAND   the candidate (rounds/<ROUND>/candidates/<CAND>)
# XLA_REF       the candidate branch of the XLA clone; the job checks it out, so no other job may use the
#               clone meanwhile (one active patch at a time)
# SNAP_NAME     name of the snapshot to make; a snapshot is made once, so a rebuild needs a new name
# STEP          suffix of the step names, for a build-fix attempt (for example _attempt2); default none
# PHASE         dev (default: S6, before the freeze) or gate (S7, merge-gate M1: after freeze.json exists).
#               In the gate phase the steps go to candidates/<cand>/build_and_tests/, and the snapshot made
#               from this build (a new SNAP_NAME, for example r01-c1-gate) is the one the gate measures; its
#               plugin hash is compared with COMPARE_SNAP's (the development snapshot) when that is given.
# TESTS         Bazel test targets, separated by spaces (hardware-independent tests, unless GPU_TESTS=1)
# GPU_TESTS     1: tests that need the A100 (an xla_test target <name>_a100); submit with -p gpu-a100-dev.
#               The container gets --nv; the test action runs outside Bazel's sandbox (it must open
#               /dev/nvidia*) and loads the driver libraries apptainer binds plus the CUDA and cuDNN
#               libraries of the xla venv, the ones every side runs with (the build uses CUDA stubs)
# TEST_FLAGS    further flags for bazel test. --nocache_test_results makes Bazel execute every test again;
#               without it a test whose binary and inputs are unchanged since an earlier job is reported
#               "(cached) PASSED" from the disk cache and is not run
# TESTS_ONLY    1: no build step and no snapshot, only the test steps (with STEP as the suffix of their
#               names), for example to execute the gate's tests again with TEST_FLAGS; SNAP_NAME is not used
# RUNS_FILE     optional list for tacc/hlo_opt_cpu.slurm (deviceless look at the round's modules);
#               VMODULE and VLOG_GREP are passed on to it
# The build tree is on the node's /tmp (lost with the job), so the tests run in the same job.
ROOT=$WORK/xla_a100
REPO=$ROOT/repo
SRC=$ROOT/src/xla
: "${ROUND:?set ROUND}"; : "${CAND:?set CAND}"; : "${XLA_REF:?set XLA_REF}"
TESTS_ONLY=${TESTS_ONLY:-0}
[ "$TESTS_ONLY" = 1 ] || : "${SNAP_NAME:?set SNAP_NAME}"
STEP=${STEP:-}
PHASE=${PHASE:-dev}
case $PHASE in dev) SDIR=s6_dev ;; gate) SDIR=. ;; *) echo "PHASE must be dev or gate"; exit 9 ;; esac
CDIR=$REPO/rounds/$ROUND/candidates/$CAND
PY=$ROOT/venvs/xla/bin/python
FLAGS=$($PY -c "import json; print(' '.join(json.load(open('$REPO/config/experiment.json'))['xla_v1']['bazel_flags']))")
[ -n "$FLAGS" ] || { echo "no bazel flags (config/experiment.json xla_v1.bazel_flags)"; exit 7; }
TARGETS="//xla/pjrt/c:pjrt_c_api_gpu_plugin.so //xla/tools:hlo-opt //xla/tools/multihost_hlo_runner:hlo_runner_main //xla/tools:run_hlo_module"
SIF=$ROOT/containers/ml-build.sif
CACHE=$SCRATCH/xla_a100
[ "$TESTS_ONLY" != 1 ] && [ -e $ROOT/snapshots/$SNAP_NAME ] && { echo "snapshot $SNAP_NAME exists: a rebuild needs a new SNAP_NAME"; exit 8; }
mkdir -p $CACHE/bazel_disk_cache $CACHE/bazel_repo_cache /tmp/$USER/bazel $CDIR
unset OMP_NUM_THREADS; NC=$(nproc --all)
sec() { echo; echo "######## $* [$(date -u +%T)]"; }
sec "node"; hostname; echo "cores $NC"; free -g | sed -n 2p; df -h /tmp | tail -1
[ "$NC" -ge 16 ] || { echo "only $NC cores: refusing to build"; exit 4; }
module load tacc-apptainer >/dev/null 2>&1; which apptainer > /dev/null || { echo "no apptainer on this node"; exit 5; }
export APPTAINER_CACHEDIR=$ROOT/cache/apptainer APPTAINER_TMPDIR=/tmp/$USER
[ -f $SIF ] || { echo "no build image $SIF (tacc/build_xla.slurm pulls it)"; exit 6; }
cd $SRC || exit 2
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "the XLA clone has uncommitted changes:"; git status --porcelain --untracked-files=no | head -5; exit 3; }
git checkout -q $XLA_REF || exit 3
sec "candidate"; git log -1 --format='%H %s'; echo "changed against v1:"; git diff --stat v1 HEAD | tail -12
NV=""; TEST_ENV=""
if [ "${GPU_TESTS:-0}" = 1 ]; then
  nvidia-smi -L || { echo "GPU_TESTS=1 needs a GPU node"; exit 10; }
  NVLIB=$(ls -d $ROOT/venvs/xla/lib/python3*/site-packages/nvidia/*/lib | tr '\n' ':')
  NV=--nv
  TEST_ENV="--strategy=TestRunner=local --test_env=LD_LIBRARY_PATH=/.singularity.d/libs:${NVLIB%:} --test_env=CUDA_VISIBLE_DEVICES=0"
  echo "GPU tests: $TEST_ENV"
fi
JOBS=$(( NC * 3 / 4 ))
BZ="$ROOT/bin/bazelisk --output_user_root=/tmp/$USER/bazel"
COMMON="$FLAGS --disk_cache=$CACHE/bazel_disk_cache --repository_cache=$CACHE/bazel_repo_cache --jobs=$JOBS --local_ram_resources=HOST_RAM*.75"
cat > /tmp/$USER/cand_build.sh <<INNER
cd $SRC
export USE_BAZEL_VERSION=\$(cat .bazelversion) BAZELISK_HOME=$ROOT/cache/bazelisk
$BZ build $COMMON --verbose_failures --keep_going $TARGETS > /tmp/$USER/bazel_build.log 2>&1
rc=\$?
grep -a "^ERROR: \|error: \|^FAILED:" /tmp/$USER/bazel_build.log | cut -c1-400 | head -40
grep -a -v "^\[\|^WARNING: Remote Cache\|^java\.\|^[[:space:]]*at \|^com\.google\|Suppressed:\|\.\.\. [0-9]* more" /tmp/$USER/bazel_build.log | tail -12 | cut -c1-400
echo "BAZEL_BUILD rc=\$rc"
$BZ info $FLAGS bazel-bin 2>/dev/null > /tmp/$USER/bazel_bin_path
$BZ shutdown >/dev/null 2>&1
exit \$rc
INNER
cat > /tmp/$USER/cand_test.sh <<INNER
cd $SRC
export USE_BAZEL_VERSION=\$(cat .bazelversion) BAZELISK_HOME=$ROOT/cache/bazelisk
$BZ test $COMMON --verbose_failures --test_output=errors --test_summary=detailed ${TEST_FLAGS:-} $TEST_ENV "\$@" > /tmp/$USER/bazel_test.log 2>&1
rc=\$?
grep -a "^ERROR: \|error: \|^FAILED:\|\[  FAILED  \]\|\[  PASSED  \]\|tests ran\|PASSED in\|FAILED in\|NO STATUS\|Executed [0-9]* out of" /tmp/$USER/bazel_test.log | cut -c1-400 | head -60
echo "BAZEL_TEST rc=\$rc"
$BZ shutdown >/dev/null 2>&1
exit \$rc
INNER
RUN="apptainer exec $NV --bind /work --bind /scratch --bind /tmp $SIF bash"
# The files a build writes stay in the node's page cache and lower MemAvailable, which the memory
# precheck of the next capped step reads (the model-suite stall of 2026-11-25, versions/ledger.jsonl
# harness_fix). Give those pages back before each later step; the files stay on the node's disk.
# No age filter: a test step reads disk-cache entries written by earlier jobs, and their pages count
# too (r02 c1 S6, 2026-11-28: three test steps refused at 206.5 GiB available against 208 GiB).
drop_build_cache() {
  echo "MemAvailable before: $(awk '/^MemAvailable:/ {printf "%.1f GiB", $2 / 1048576}' /proc/meminfo)"
  find /tmp/$USER/bazel $CACHE/bazel_disk_cache -type f -size +1M 2>/dev/null > /tmp/$USER/drop_list.txt
  $PY -c "
import sys
sys.path.insert(0, 'tools')
from harness import common as C
paths = [l.rstrip('\n') for l in open(sys.argv[1])]
print('file cache dropped for', C.drop_file_cache(paths), 'of', len(paths), 'files')
" /tmp/$USER/drop_list.txt
  echo "MemAvailable after:  $(awk '/^MemAvailable:/ {printf "%.1f GiB", $2 / 1048576}' /proc/meminfo)"
}
step_rc() { echo "$1" | $PY -c "
import json, sys
try:
    print(json.loads(sys.stdin.read().strip().splitlines()[-1])['exit_code'])
except Exception:
    print('none')
"; }

cd $REPO
if [ "$TESTS_ONLY" = 1 ]; then
  sec "tests only: no build step, no snapshot (test flags: ${TEST_FLAGS:-none})"; brc=0
else
sec "build ($PHASE step build$STEP)"
out=$($PY tools/build_and_test.py $CDIR build$STEP --phase $PHASE --cap build -- $RUN /tmp/$USER/cand_build.sh 2>&1); echo "$out" | tail -2 | cut -c1-600
brc=$(step_rc "$out")
grep -a "^ERROR: \|error: \|BAZEL_BUILD" $CDIR/$SDIR/build_and_tests/build$STEP.log | cut -c1-500 | head -40
cp /tmp/$USER/bazel_build.log $ROOT/logs/bazel_build.$SLURM_JOB_ID.log 2>/dev/null
BIN=$(cat /tmp/$USER/bazel_bin_path 2>/dev/null)
if [ "$brc" != "0" ] || [ ! -f "$BIN/xla/pjrt/c/pjrt_c_api_gpu_plugin.so" ]; then
  echo "the build failed or was not started (exit code $brc): no snapshot, no tests"
  git -C $SRC checkout -q v1
  echo "CAND_S6_DONE build_rc=${brc:-unknown}"; exit 1
fi

sec "snapshot $SNAP_NAME"
echo "ldd not-found lines: $(ldd $BIN/xla/pjrt/c/pjrt_c_api_gpu_plugin.so 2>&1 | grep -c -i 'not found')"
$PY tools/snapshot_build.py bazel $BIN $ROOT/snapshots/$SNAP_NAME --source $SRC --flags="$FLAGS" | tail -3 | cut -c1-400
cat $ROOT/snapshots/$SNAP_NAME/SHA256SUMS
if [ -n "${COMPARE_SNAP:-}" ]; then
  a=$(grep "lib/xla_cuda_plugin.so" $ROOT/snapshots/$SNAP_NAME/SHA256SUMS | cut -d" " -f1); b=$(grep "lib/xla_cuda_plugin.so" $ROOT/snapshots/$COMPARE_SNAP/SHA256SUMS | cut -d" " -f1)
  [ "$a" = "$b" ] && echo "plugin identical to snapshot $COMPARE_SNAP ($a)" || echo "plugin DIFFERS from snapshot $COMPARE_SNAP: $a against $b"
fi
fi   # TESTS_ONLY

sec "tests"
n=0
for t in $TESTS; do
  n=$((n + 1)); name=test_$(echo ${t##*:} | tr -c 'A-Za-z0-9_\n' '_')$STEP
  echo "--- $t ($PHASE step $name)"
  drop_build_cache
  out=$($PY tools/build_and_test.py $CDIR $name --phase $PHASE --cap build -- $RUN /tmp/$USER/cand_test.sh $t 2>&1); echo "$out" | tail -2 | cut -c1-400
  echo "exit code: $(step_rc "$out")"
  grep -a "\[  FAILED  \]\|\[  PASSED  \]\|tests ran\|PASSED in\|FAILED in\|BAZEL_TEST\|^ERROR: \|error: \|    PASSED  \|    FAILED  " $CDIR/$SDIR/build_and_tests/$name.log | cut -c1-400 | head -80
  cp /tmp/$USER/bazel_test.log $ROOT/logs/bazel_test.$SLURM_JOB_ID.$n.log 2>/dev/null
done
git -C $SRC checkout -q v1

if [ -n "${RUNS_FILE:-}" ]; then
  sec "deviceless look at the round's modules"
  drop_build_cache
  DOUT=${OPT_OUT:-$CDIR/$SDIR/deviceless$STEP}
  OPT_OUT=$DOUT RUNS_FILE=$RUNS_FILE bash tacc/hlo_opt_cpu.slurm 2>&1 | grep -v "^$" | cut -c1-420
  # a run named v1_<x> is the reference for every other run named <something>_<x> (same module, same stage)
  for f in $DOUT/v1_*.hlo.txt; do
    [ -f "$f" ] || continue
    x=$(basename $f); x=${x#v1_}
    for g in $DOUT/*_$x; do
      [ "$g" = "$f" ] && continue
      cmp -s $f $g && echo "identical to v1: $(basename $g)" || echo "DIFFERS from v1: $(basename $g)"
    done
  done
fi
sec "steps recorded"
$PY -c "
import json
for s in json.load(open('$CDIR/$SDIR/build_and_tests/summary.json'))['steps']:
    print({k: s[k] for k in ('name', 'exit_code', 'wall_s', 'mem_peak_bytes')})
"
sec "SU usage of this job so far"; sacct -j $SLURM_JOB_ID --format=JobID,Elapsed,AllocTRES%40 -n | head -2
echo "CAND_S6_DONE build_rc=$brc"
