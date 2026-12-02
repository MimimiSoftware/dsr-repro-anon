#!/bin/bash
cd /root/dsr || exit 1
echo "=== checkpoints on disk"
ls -l runs/tcompounde_GDELT_public_seed0/best.pt runs/tcompounde_GDELT_public_seed1/best.pt 2>/dev/null
echo "=== best"
for S in 0 1; do python3 -c "import json;d=json.load(open('runs/tcompounde_GDELT_public_seed$S/best.json'));print('seed$S epoch',d['epoch'],'VALID mrr',round(d['metrics']['mrr'],6),'h1',round(d['metrics']['h1'],5))"; done
echo "=== selection progress"
tail -2 work/pub_tce_s0_eval2.log; tail -2 work/pub_tce_s1_eval2.log