#!/bin/bash
set -uo pipefail
cd /root/dsr || exit 1
echo "=== tail s0"; tail -3 work/pub_tce_s0.log
echo "=== tail s12"; tail -3 work/pub_tce_s12.log
echo "=== s0 best"; python3 -c "import json;d=json.load(open('runs/tcompounde_GDELT_public_seed0/best.json'));print(d['epoch'],round(d['metrics']['mrr'],6))" 2>/dev/null
echo "=== done?"; ls runs/tcompounde_GDELT_public_seed0/ 2>/dev/null | tr '\n' ' '; echo
echo "=== epochs"; echo "s0: $(wc -l < runs/tcompounde_GDELT_public_seed0/curve.jsonl 2>/dev/null || echo 0)  s1: $(wc -l < runs/tcompounde_GDELT_public_seed1/curve.jsonl 2>/dev/null || echo 0)"
echo "=== out"; ls -l results/local/pub_tce 2>/dev/null
echo "=== tmux"; tmux ls 2>&1
echo "=== gpu"; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
df -h / | tail -1