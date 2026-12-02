#!/bin/bash
cd /root/dsr || exit 1
ls -la results/local/timing
echo "---"
python3 - <<'PY'
import json, pathlib
keys = ("mrr","h1","h3","h10","build_s","backbone_s","retrieve_s","cp_s",
        "fuse_eval_s","total_s","online_s","ratio_total_over_backbone",
        "peak_gpu_MiB","store_MiB_resident","n_q")
for p in sorted(pathlib.Path("results/local/timing").glob("*.json")):
    d = json.loads(p.read_text())
    print(p.name)
    print("   " + "  ".join(f"{k}={d.get(k)}" for k in keys))
PY
echo "---"
tail -4 work_p2.log
