#!/usr/bin/env bash
# Companion to P0.5: our train_clean.py on the public GDELT split with the same
# hyperparameters as the official learner.py, seed 0, so the two can be compared.
cd /root/dsr || exit 1
for i in $(seq 1 240); do
  if python3 -c 'import torch' 2>/dev/null; then break; fi
  sleep 10
done
python3 -c 'import torch' || { echo "P05OUR_NO_TORCH"; exit 3; }
tmux kill-session -t p05our 2>/dev/null
tmux new-session -d -s p05our 'cd /root/dsr && LIST=GDELT_PUB SEEDS="0" bash scripts/_tce_paper_hp2.sh > work/p05our.log 2>&1'
sleep 5
tmux ls
echo P05OUR_STARTED
