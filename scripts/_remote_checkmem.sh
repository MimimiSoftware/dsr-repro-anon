#!/bin/bash
cd /root/dsr || exit 1
echo "== cgroup =="
for f in memory.max memory.peak memory.current memory.events; do
  printf "%-16s " "$f"
  cat "/sys/fs/cgroup/$f" 2>/dev/null || echo NA
done
echo "== mem =="
free -g
echo "== log =="
tail -12 /root/dsr/work_p2b.log
echo "== ps =="
pgrep -af timing_breakdown | head -3
nvidia-smi --query-gpu=memory.used --format=csv,noheader
