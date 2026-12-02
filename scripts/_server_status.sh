#!/usr/bin/env bash
cd /root/dsr || exit 1
echo "=== tmux ==="
tmux ls 2>&1
echo "=== our GDELT_PUB (p05our) ==="
grep -c epoch work/p05our.log 2>/dev/null | sed 's/^/epochs=/'
tail -2 work/p05our.log 2>/dev/null
echo "=== our ICEWS14 s0 (p1icews) ==="
grep -c epoch work/p1_icews14_s0.log 2>/dev/null | sed 's/^/epochs=/'
tail -3 work/p1_icews14_s0.log 2>/dev/null
echo "=== official learner (p05off) ==="
tail -14 work/p05off.log 2>/dev/null
echo "=== results ==="
ls -la results/local/paper_hp/ 2>/dev/null
find work/tce_official -name result.txt -exec tail -4 {} \; 2>/dev/null
echo "=== gpu / disk ==="
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
df -h / | tail -1
