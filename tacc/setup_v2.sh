#!/bin/bash
# Creates the cluster tree of the v2 run, next to v1's and separate from it (run once on a login node):
#   $WORK/xla_a100_v2/repo         this repository (tacc/sync.sh push fills it)
#   $WORK/xla_a100_v2/src/xla      v2's own XLA clone: its own evolve/main, tags and candidate branches,
#                                  so nothing v2 does can move a ref or a checkout of v1's clone
#   logs, validation, jobs, node_queue, expert_builds, snapshots, usage_archive: v2's own
# Read-only things that are identical for both runs are symbolic links into v1's tree and are never
# written by v2: the Python environments, bazelisk, the build container, the pinned expert sources,
# the v1 and v1-stock snapshots (the same XLA v1 build), and v1's FlashAttention-2 sm_80 build.
# Light work only (mkdir, ln, a local git clone, one JSON file): allowed on a login node.
set -eu
V1=$WORK/xla_a100
V2=$WORK/xla_a100_v2
[ -d $V1/src/xla ] || { echo "no v1 tree at $V1"; exit 2; }
mkdir -p $V2/{repo,logs,validation,jobs,node_queue/{pending,running,done,logs},expert_builds,snapshots,src,cache,usage_archive}
for d in bin containers python venvs wheels; do [ -e $V2/$d ] || ln -s $V1/$d $V2/$d; done
for d in apptainer bazelisk pip uv; do [ -e $V2/cache/$d ] || ln -s $V1/cache/$d $V2/cache/$d; done
mkdir -p $V2/cache/tmp
for d in cutlass cutlass-fa2 flash-attention KernelBench; do [ -e $V2/src/$d ] || ln -s $V1/src/$d $V2/src/$d; done
for d in v1 v1-stock; do [ -e $V2/snapshots/$d ] || ln -s $V1/snapshots/$d $V2/snapshots/$d; done
[ -e $V2/expert_builds/flash_attn_sm80 ] || ln -s $V1/expert_builds/flash_attn_sm80 $V2/expert_builds/flash_attn_sm80
if [ ! -d $V2/src/xla/.git ]; then
  # A copy of v1's .git (v1's clone is shallow, and `git clone` of it died on the login node's thread
  # limit on 2026-11-26), then fresh refs: every branch dropped (v1's candidate branches are not
  # carried over), evolve/main at the v1 commit, the tag v1 kept, no remote. v1's clone is only read.
  mkdir -p $V2/src/xla
  cp -a $V1/src/xla/.git $V2/src/xla/.git
  cd $V2/src/xla
  V1SHA=$(git rev-parse "v1^{commit}")
  git checkout -q -f --detach $V1SHA
  for b in $(git for-each-ref --format='%(refname:short)' refs/heads); do git branch -D -q "$b"; done
  git branch evolve/main $V1SHA
  git remote remove origin 2>/dev/null || true
  git for-each-ref --format='%(refname) %(objectname:short)' refs/heads refs/tags
fi
mkdir -p $V2/repo/config
cat > $V2/repo/config/environment.json.new <<EOF
{
  "_comment": "Lonestar6, the v2 run (tacc/setup_v2.sh). Its own tree is $V2; the read-only parts link into $V1. The agent may read only this repository and the paths listed here.",
  "xla_source": "$V2/src/xla",
  "bazel": "$V2/bin/bazelisk",
  "bazel_output_user_root": "/tmp/$USER/bazel_v2",
  "bazel_disk_cache": "$SCRATCH/xla_a100/bazel_disk_cache",
  "bazel_repository_cache": "$SCRATCH/xla_a100/bazel_repo_cache",
  "snapshots_dir": "$V2/snapshots",
  "cuda_home": "/opt/apps/cuda/12.8",
  "ncu": "/opt/apps/cuda/12.8/bin/ncu",
  "timing_backend": "ncu",
  "python_envs": {"main": "$V2/venvs/main/bin/python", "xla": "$V2/venvs/xla/bin/python"},
  "expert_sources_readonly": "$V2/src",
  "kernelbench_level3": "$V2/src/KernelBench/KernelBench/level3",
  "expert_builds": "$V2/expert_builds",
  "memory_caps": {"build": "200G", "other": "32G"},
  "transcripts_dirs": [],
  "transcripts_archive": "$V2/usage_archive"
}
EOF
[ -f $V2/repo/config/environment.json ] || mv $V2/repo/config/environment.json.new $V2/repo/config/environment.json
rm -f $V2/repo/config/environment.json.new
ls -la $V2 $V2/src $V2/snapshots $V2/expert_builds
