#!/bin/bash
set -uo pipefail
cd /root/dsr || exit 1
echo "--- log"; tail -4 work/pub_tce_s0.log
echo "--- curve"; tail -3 runs/tcompounde_GDELT_public_seed0/curve.jsonl 2>/dev/null
echo "--- gpu"; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
echo "--- cpu"; ps -o etime=,pcpu= -p $(pgrep -f "train_clean.py" | head -1) 2>/dev/null