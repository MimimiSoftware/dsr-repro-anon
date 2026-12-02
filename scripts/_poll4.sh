#!/bin/bash
cd /root/dsr || exit 1
for S in 0 1; do
  echo "=== seed$S valid points (last 5)"
  python3 - "runs/tcompounde_GDELT_public_seed$S/curve.jsonl" <<'PY'
import json,sys
rows=[json.loads(l) for l in open(sys.argv[1])]
v=[r for r in rows if r.get('valid')]
for r in v[-5:]:
    print(r['epoch'], round(r['elapsed_seconds'],1), round(r['valid']['mrr'],6), round(r['valid']['h1'],5))
PY
done
echo "=== best"; for S in 0 1; do python3 -c "import json;d=json.load(open('runs/tcompounde_GDELT_public_seed$S/best.json'));print('s$S',d['epoch'],round(d['metrics']['mrr'],6))"; done
echo "=== epochs"; for S in 0 1; do echo "s$S: $(wc -l < runs/tcompounde_GDELT_public_seed$S/curve.jsonl)"; done
echo "=== out"; ls -l results/local/pub_tce 2>/dev/null