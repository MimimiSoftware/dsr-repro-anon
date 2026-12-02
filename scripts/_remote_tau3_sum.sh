#!/bin/bash
cd /root/dsr || exit 1
python3 - <<'PY'
import json, pathlib
rows = []
for tag in ["ICEWS14_TeRDy","ICEWS14_TCompoundE","ICEWS05-15_TeRDy",
            "ICEWS05-15_TCompoundE","GDELT_TeRDy","GDELT_TCompoundE"]:
    v = json.loads(pathlib.Path(f"results/local/tau3/{tag}_valid.json").read_text())
    t = json.loads(pathlib.Path(f"results/local/tau3/{tag}_test.json").read_text())
    pv = v["picks"]["both"]; pt = t["picks"]["both"]
    pvt = v["picks"]["dr"]; ptt = t["picks"]["dr"]
    print(f"{tag:24s} base_test={t['base']['all']:.6f} "
          f"picked g1={pv['g1']} g2={pv['g2']} | TEST both={pt['all']:.6f} "
          f"| TEST dr={ptt['all']:.6f} cpoff_g2={pv['g2']} "
          f"| cpmargin={pt['all']-ptt['all']:+.6f}")
PY
