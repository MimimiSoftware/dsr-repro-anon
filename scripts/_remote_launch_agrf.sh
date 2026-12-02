#!/bin/bash
set -u
cd /root/dsr || exit 1
mkdir -p results/local/agreement_full work
tmux kill-session -t agrf 2>/dev/null
tmux new-session -d -s agrf 'bash /root/dsr/_agr_full.sh > /root/dsr/work/agr_full.log 2>&1'
sleep 15
echo "--- tmux ---"; tmux ls
echo "--- log ---"; tail -n 6 work/agr_full.log
echo "--- gpu ---"; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
