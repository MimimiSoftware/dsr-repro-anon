#!/bin/bash
cd /root/dsr || exit 1
echo "=== tmux"
tmux ls 2>&1
echo "=== s0 tail"
tail -6 work/pub_tce_s0.log 2>/dev/null
echo "=== s12 tail"
tail -6 work/pub_tce_s12.log 2>/dev/null
echo "=== epochs"
for S in 0 1 2; do
  if [ -f runs/tcompounde_GDELT_public_seed$S/curve.jsonl ]; then
    echo "seed$S epochs=$(wc -l < runs/tcompounde_GDELT_public_seed$S/curve.jsonl)"
    cat runs/tcompounde_GDELT_public_seed$S/training_done.json 2>/dev/null
    echo
  fi
done
echo "=== best"
for S in 0 1 2; do
  if [ -f runs/tcompounde_GDELT_public_seed$S/best.json ]; then
    python3 -c "import json,sys;d=json.load(open('runs/tcompounde_GDELT_public_seed$S/best.json'));print('seed$S epoch',d['epoch'],'mrr',round(d['metrics']['mrr'],6))"
  fi
done
echo "=== out"
ls -l results/local/pub_tce 2>/dev/null
echo "=== work"
ls -lt work/ 2>/dev/null | head -8
echo "=== gpu"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
df -h / | tail -1