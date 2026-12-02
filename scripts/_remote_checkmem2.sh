#!/bin/bash
echo "== cgroup v1 =="
for f in /sys/fs/cgroup/memory/memory.limit_in_bytes /sys/fs/cgroup/memory/memory.max_usage_in_bytes /sys/fs/cgroup/memory/memory.usage_in_bytes /sys/fs/cgroup/memory/memory.failcnt; do
  printf "%-52s " "$f"; cat "$f" 2>/dev/null || echo NA
done
echo "== cgroup files =="
ls /sys/fs/cgroup | head -20
echo "== ulimit =="
ulimit -a | head -20
echo "== oom =="
dmesg 2>/dev/null | tail -20 || echo "dmesg unavailable"
echo "== log =="
tail -6 /root/dsr/work_p2b.log
