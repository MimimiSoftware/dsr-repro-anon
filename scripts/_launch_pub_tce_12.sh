#!/bin/bash
set -uo pipefail
cd /root/dsr || exit 1
tmux kill-session -t pubtce12 2>/dev/null
tmux new-session -d -s pubtce12 'cd /root/dsr && SEEDS="1 2" bash scripts/_pub_tce.sh > work/pub_tce_s12.log 2>&1'
sleep 30
echo "--- tmux"; tmux ls
echo "--- s0 log"; tail -2 work/pub_tce_s0.log
echo "--- s12 log"; tail -6 work/pub_tce_s12.log
echo "--- gpu"; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
df -h / | tail -1