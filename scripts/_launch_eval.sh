#!/bin/bash
set -uo pipefail
cd /root/dsr || exit 1
for S in 0 1; do
  if tmux has-session -t ev$S 2>/dev/null; then
    echo "ev$S already running"
  else
    tmux new-session -d -s ev$S "cd /root/dsr && SEEDS=$S bash scripts/_pub_tce.sh > work/pub_tce_s${S}_eval2.log 2>&1"
    echo "ev$S started"
  fi
done
sleep 20
tmux ls 2>&1
echo "=== s0 eval2 head"
head -6 work/pub_tce_s0_eval2.log 2>/dev/null
echo "=== s1 eval2 head"
head -6 work/pub_tce_s1_eval2.log 2>/dev/null
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader