#!/bin/bash
# Run one command as a recorded, memory-bounded step (references/PROTOCOL.md section 5).
#
# Usage: capped.sh <cap, e.g. 16G or 200G> <log file> -- <command> [args...]
#
# The cap is enforced with a systemd user scope where the machine can do that (cgroup v2 with the
# memory controller delegated to the user). Where it cannot (Lonestar6 nodes run cgroup v1; macOS),
# the command runs directly, its peak resident memory is measured
# with /usr/bin/time, and the log line says enforced=no. A run whose measured peak exceeds the cap
# is then reported with exit code 98, so an over-cap step never counts as a pass.
#
# Pre-checks on Linux, any failure exits 97 without running the command:
#   - MemAvailable >= cap + 8 GiB
#   - swap used < 2 GiB
#   - no compile step of another build is running (cicc, ptxas, nvcc, clang, ld.lld).
#     Matched on the exact process name (pgrep -x), so this script's own command line does not
#     match itself. The Bazel server (a java process) may stay up between builds.
# The command's stdout and stderr are appended to the log. The last lines of the log are
#   CAPPED cap=... enforced=... exit_code=... mem_peak_bytes=... wall_s=...
# and the same line is printed to stdout. The exit code is the command's exit code.
set -u
if [ $# -lt 4 ] || [ "$3" != "--" ]; then
  echo "usage: capped.sh <cap>G <log> -- <command...>" >&2; exit 2
fi
cap="$1"; log="$2"; shift 3
case "$cap" in [1-9]G|[1-9][0-9]G|[1-9][0-9][0-9]G) ;; *) echo "cap must look like 16G (PROTOCOL section 5)" >&2; exit 2 ;; esac
cap_gib=${cap%G}
cap_bytes=$(( cap_gib * 1024 * 1024 * 1024 ))
mkdir -p "$(dirname "$log")"
os=$(uname -s)

if [ "$os" = "Linux" ]; then
  avail_kib=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
  swap_used_kib=$(awk '/^SwapTotal:/{t=$2} /^SwapFree:/{f=$2} END{print t-f}' /proc/meminfo)
  need_kib=$(( (cap_gib + 8) * 1024 * 1024 ))
  busy=$(pgrep -x 'cicc|ptxas|nvcc|clang|clang\+\+|ld\.lld' | tr '\n' ' ')
  if [ "${CAPPED_ALLOW_BUSY:-0}" = "1" ]; then busy=""; fi
  if [ "$avail_kib" -lt "$need_kib" ] || [ "$swap_used_kib" -ge $((2 * 1024 * 1024)) ] || [ -n "$busy" ]; then
    # where the memory is, for the diagnosis: page cache (cached, inactive_file), tmpfs (shmem), free
    where=$(awk '/^(MemFree|Cached|Shmem|Inactive\(file\)|Unevictable):/ {gsub(/[():]/, "", $1); printf "%s_kib=%s ", tolower($1), $2}' /proc/meminfo)
    msg="CAPPED precheck_failed cap=$cap mem_available_kib=$avail_kib need_kib=$need_kib swap_used_kib=$swap_used_kib busy_pids=[$busy] $where"
    echo "$msg" >> "$log"; echo "$msg"; exit 97
  fi
fi

echo "CAPPED start utc=$(date -u +%Y-%m-%dT%H:%M:%SZ) cap=$cap cmd=$*" >> "$log"
t0=$(python3 -c 'import time; print(time.time())' 2>/dev/null || date +%s)
enforced=no
# A systemd user scope can cap memory only on the unified cgroup hierarchy (v2) with the memory
# controller delegated to the user. On cgroup v1 (Rocky 8: Lonestar6) systemd-run accepts
# MemoryMax and silently ignores it, so that case is treated as not enforceable.
if [ "$os" = "Linux" ] && [ -f /sys/fs/cgroup/cgroup.controllers ] \
   && grep -qw memory "/sys/fs/cgroup/user.slice/user-$(id -u).slice/user@$(id -u).service/cgroup.controllers" 2>/dev/null \
   && systemd-run --user --scope -q -p MemoryMax=1G true >/dev/null 2>&1; then
  enforced=yes
  systemd-run --user --scope -q -p MemoryMax="$cap" -p MemorySwapMax=2G -- \
    bash -c '"$@" ; rc=$?; peak=$(cat /sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)/memory.peak 2>/dev/null); echo "CAPPED_INNER exit_code=$rc mem_peak_bytes=$peak"; exit $rc' _ "$@" >> "$log" 2>&1
  rc=$?
  peak=$(grep -a '^CAPPED_INNER' "$log" | tail -1 | sed -n 's/.*mem_peak_bytes=\([0-9]*\).*/\1/p')
else
  tf=$(mktemp "${TMPDIR:-/tmp}/capped.XXXXXX")
  if [ "$os" = "Darwin" ]; then
    /usr/bin/time -l -o "$tf" "$@" >> "$log" 2>&1; rc=$?
    peak=$(awk '/maximum resident set size/{print $1}' "$tf")
  elif [ -x /usr/bin/time ]; then
    /usr/bin/time -v -o "$tf" "$@" >> "$log" 2>&1; rc=$?
    peak=$(awk -F': ' '/Maximum resident set size/{print $2 * 1024}' "$tf")
  else
    "$@" >> "$log" 2>&1; rc=$?; peak=""
  fi
  rm -f "$tf"
  if [ -n "${peak:-}" ] && [ "$peak" -gt "$cap_bytes" ] && [ "$rc" -eq 0 ]; then
    echo "CAPPED over_cap peak_bytes=$peak cap_bytes=$cap_bytes (not enforced on this machine; reported as exit code 98)" >> "$log"
    rc=98
  fi
fi
wall=$(python3 -c "import time; print('%.1f' % (time.time() - $t0))" 2>/dev/null || echo "$(( $(date +%s) - ${t0%.*} )).0")
line="CAPPED cap=$cap enforced=$enforced exit_code=$rc mem_peak_bytes=${peak:-unknown} wall_s=$wall"
echo "$line" >> "$log"; echo "$line"
exit $rc
