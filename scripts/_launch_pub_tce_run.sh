#!/bin/bash
set -uo pipefail
cd /root/dsr || exit 1
tmux kill-session -t pubtce 2>/dev/null
tmux new-session -d -s pubtce 'cd /root/dsr && SEEDS="0" bash scripts/_pub_tce.sh > work/pub_tce_s0.log 2>&1'
sleep 45
echo "--- tmux"; tmux ls
echo "--- log"; tail -12 work/pub_tce_s0.log
echo "--- gpu"; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader