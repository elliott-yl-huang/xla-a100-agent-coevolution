#!/bin/bash
#SBATCH -J v2_mem
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 32
#SBATCH -t 00:08:00
#SBATCH -A ASC26098
#SBATCH -o /work/11944/elliott_yl_huang/ls6/xla_a100_v2/logs/mem.%j.out
# Why does a node's MemAvailable fall after a step has written large files to $WORK, so that the
# memory precheck of tools/capped.sh (MemAvailable >= cap + 8 GiB) refuses the next step? Seen on
# 2026-11-25: the model-suite selection stopped after four prepares of one model had written 10 GB.
# This probe writes a file of SIZE_GIB to $WORK and reads /proc/meminfo before and after, then tries
# what could give the memory back. It measures nothing of the experiment and removes its file.
ROOT=$WORK/xla_a100_v2
OUT=$ROOT/validation/$SLURM_JOB_ID
SIZE_GIB=${SIZE_GIB:-6}
mkdir -p $OUT && cd $OUT || exit 2
sec() { echo; echo "######## $* [$(date -u +%T)]"; }
mem() { echo "$1: $(awk '/^(MemTotal|MemFree|MemAvailable|Cached|Dirty|Writeback|Active\(file\)|Inactive\(file\)|Unevictable|Shmem|SReclaimable|SUnreclaim|NFS_Unstable):/ {printf "%s %.2f GiB  ", $1, $2 / 1048576}' /proc/meminfo)"; }
sec "node"; hostname; uname -r
sec "file systems"; df -h /tmp /dev/shm $WORK 2>/dev/null | cut -c1-110; findmnt -n -o FSTYPE,OPTIONS -T /tmp 2>/dev/null | cut -c1-160; findmnt -n -o FSTYPE,OPTIONS -T $WORK 2>/dev/null | cut -c1-200
sec "Lustre client cache limits (when readable)"
for p in llite.*.max_cached_mb osc.*.max_dirty_mb llite.*.max_read_ahead_mb; do lctl get_param -n $p 2>/dev/null | head -4 | tr '\n' ' '; echo " <- $p"; done
sec "memory"
mem "start"
dd if=/dev/zero of=$OUT/blob.bin bs=1M count=$((SIZE_GIB * 1024)) status=none; echo "wrote $SIZE_GIB GiB to \$WORK"
mem "after the write"
sync; mem "after sync"
sleep 30; mem "30 s later"
sleep 30; mem "60 s later"
python3 - $OUT/blob.bin <<'PY'
import os, sys
fd = os.open(sys.argv[1], os.O_RDONLY)
os.fsync(fd)
os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
os.close(fd)
print("posix_fadvise(DONTNEED) called on the file")
PY
mem "after fadvise DONTNEED"
cat $OUT/blob.bin > /dev/null; mem "after reading the file back"
python3 - $OUT/blob.bin <<'PY'
import os, sys
fd = os.open(sys.argv[1], os.O_RDONLY)
os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
os.close(fd)
PY
mem "after fadvise DONTNEED again"
rm -f $OUT/blob.bin; mem "after removing the file"
sleep 20; mem "20 s later"
sec "the same with /tmp ($SIZE_GIB GiB)"
dd if=/dev/zero of=/tmp/xla_mem_probe.$SLURM_JOB_ID bs=1M count=$((SIZE_GIB * 1024)) status=none; mem "after writing to /tmp"
rm -f /tmp/xla_mem_probe.$SLURM_JOB_ID; mem "after removing it"
sec "done"
