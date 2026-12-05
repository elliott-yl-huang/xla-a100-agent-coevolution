#!/bin/bash
# One-time setup of the XLA/A100 environment on Lonestar6. Run on a LOGIN node from the repository
# root: bash tacc/setup_env.sh. Light work only (downloads, pip installs, git clones); nothing is
# built here. Safe to re-run: finished steps are skipped.
#
# Lonestar6 facts this script depends on (found 2026-11-24):
#   - login nodes limit virtual memory to 8 GB, which kills uv's installer; plain pip works;
#   - CUDA 12.8 with nvcc, ncu (Nsight Compute 2025.1.0) and CUPTI is the module cuda/12.8;
#   - $HOME is 10 GB, so everything lives under $WORK (1 TB); Bazel caches go to $SCRATCH.
set -euo pipefail
ROOT=${XLA_A100_ROOT:-$WORK/xla_a100}
REPO=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$ROOT"/{bin,venvs,src,cache/pip,cache/tmp,logs,python,wheels,snapshots,expert_builds}
export PIP_CACHE_DIR=$ROOT/cache/pip PIP_DISABLE_PIP_VERSION_CHECK=1 TMPDIR=$ROOT/cache/tmp
export UV_CACHE_DIR=$ROOT/cache/uv UV_PYTHON_INSTALL_DIR=$ROOT/python UV_LINK_MODE=copy UV_PYTHON_BIN_DIR=$ROOT/bin

# 1. A standalone Python 3.12 (jax 0.12 needs >= 3.12). uv is used only to fetch the interpreter.
if ! ls "$ROOT"/python/cpython-3.12*/bin/python3.12 >/dev/null 2>&1; then
  [ -x "$ROOT/bin/uv" ] || (curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$ROOT/bin" sh >/dev/null)
  "$ROOT/bin/uv" python install 3.12 --no-bin >/dev/null 2>&1 || "$ROOT/bin/uv" python install 3.12
fi
PY=$(ls -d "$ROOT"/python/cpython-3.12.*/bin/python3.12 | sort | tail -1)

# 2. Two environments (config/experiment.json "frontend" pins the versions).
#    xla : jax[cuda12] + torchax + CPU torch. Exports workloads and runs every XLA side.
#    main: torch with CUDA 12.6. Cases, oracle checks, torch and vendor references.
if [ ! -x "$ROOT/venvs/xla/bin/python" ]; then
  "$PY" -m venv "$ROOT/venvs/xla"
  X=$ROOT/venvs/xla/bin/python
  "$X" -m pip install -q "jax[cuda12]==0.12.1" numpy nvtx protobuf ml_dtypes
  "$X" -m pip install -q torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
  "$X" -m pip download -q --no-deps --pre "torchax==0.0.14.dev20261124" -d "$ROOT/wheels" || true
  "$X" -m pip install -q --pre "torchax==0.0.14.dev20261124" --find-links "$ROOT/wheels"
fi
if [ ! -x "$ROOT/venvs/main/bin/python" ]; then
  "$PY" -m venv "$ROOT/venvs/main"
  M=$ROOT/venvs/main/bin/python
  "$M" -m pip install -q torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
  "$M" -m pip install -q numpy nvtx
fi

# 3. Pinned sources, shallow, by commit (third_party/SOURCES.lock.json). Read-only by convention.
fetch() { d=$ROOT/src/$1; if [ ! -d "$d/.git" ]; then mkdir -p "$d"; (cd "$d" && git init -q && git remote add origin "$2" && git fetch -q --depth 1 origin "$3" && git checkout -q FETCH_HEAD); fi; echo "$1 $(git -C "$d" rev-parse --short=12 HEAD)"; }
fetch xla             https://github.com/openxla/xla.git                     97b8433b3ed82b78b742f751d2c7f510e5d78d25
fetch cutlass         https://github.com/NVIDIA/cutlass.git                  e13f5cd4142c43efc37c2f6339923eb4a57afb99
fetch flash-attention https://github.com/Dao-AILab/flash-attention.git       cc7b69d4b67145f3822bd75344e3877eccd3c34e
# CUTLASS at the commit FlashAttention pins as its submodule csrc/cutlass: headers for building FlashAttention-2
# out of tree (inputs/expert_wrappers/build_fa2_sm80.sh). The submodule itself is left unpopulated.
fetch cutlass-fa2     https://github.com/NVIDIA/cutlass.git                  7127592069c2fe01b041e174ba4345ef9b279671
fetch KernelBench     https://github.com/ScalingIntelligence/KernelBench.git 423217d9fda91e0c2d67e4a43bf62f96f6d104f1
# local refs that the round tools expect in the XLA clone (never pushed)
git -C "$ROOT/src/xla" rev-parse -q --verify refs/tags/v1 >/dev/null || git -C "$ROOT/src/xla" tag v1 97b8433b3ed82b78b742f751d2c7f510e5d78d25
git -C "$ROOT/src/xla" rev-parse -q --verify refs/heads/evolve/main >/dev/null || git -C "$ROOT/src/xla" branch evolve/main 97b8433b3ed82b78b742f751d2c7f510e5d78d25

# 4. Bazelisk (downloads the Bazel version named in xla/.bazelversion on first use, inside a job).
[ -x "$ROOT/bin/bazelisk" ] || { curl -sL -o "$ROOT/bin/bazelisk" https://github.com/bazelbuild/bazelisk/releases/latest/download/bazelisk-linux-amd64; chmod +x "$ROOT/bin/bazelisk"; }

# 5. config/environment.json for this machine (git ignores it).
if [ ! -f "$REPO/config/environment.json" ]; then
  cat > "$REPO/config/environment.json" <<JSON
{
  "_comment": "Lonestar6, written by tacc/setup_env.sh. The agent may read only this repository and the paths listed here.",
  "xla_source": "$ROOT/src/xla",
  "bazel": "$ROOT/bin/bazelisk",
  "bazel_output_user_root": "/tmp/$USER/bazel",
  "bazel_disk_cache": "$SCRATCH/xla_a100/bazel_disk_cache",
  "bazel_repository_cache": "$SCRATCH/xla_a100/bazel_repo_cache",
  "snapshots_dir": "$ROOT/snapshots",
  "cuda_home": "/opt/apps/cuda/12.8",
  "ncu": "/opt/apps/cuda/12.8/bin/ncu",
  "timing_backend": "ncu",
  "python_envs": {"main": "$ROOT/venvs/main/bin/python", "xla": "$ROOT/venvs/xla/bin/python"},
  "expert_sources_readonly": "$ROOT/src",
  "kernelbench_level3": "$ROOT/src/KernelBench/KernelBench/level3",
  "expert_builds": "$ROOT/expert_builds",
  "memory_caps": {"build": "200G", "other": "32G"},
  "transcripts_dirs": [],
  "transcripts_archive": "$ROOT/usage_archive"
}
JSON
  echo "wrote config/environment.json"
fi
echo "setup done: ROOT=$ROOT"
