import json
import sys
from pathlib import Path

run = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/tntcomplex_ICEWS14_fid_seed0")
best = json.loads((run / "best.json").read_text())
print("best:", json.dumps(best, ensure_ascii=False))
rows = [json.loads(l) for l in (run / "curve.jsonl").read_text().splitlines() if l.strip()]
print("epochs logged:", len(rows))
for r in rows[-8:]:
    print(r["epoch"], round(r["loss"], 4), round(r.get("valid", {}).get("mrr", -1), 5))
print("valid history:")
for r in rows:
    if "valid" in r:
        print("  ep%-4d %s" % (r["epoch"], round(r["valid"]["mrr"], 5)))
