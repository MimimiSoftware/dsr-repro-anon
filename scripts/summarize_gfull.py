"""Aggregate the three full-TEST runs of the public GDELT dual-source experiment."""
import json
import statistics as st
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
rows = []
for s in (0, 1, 2):
    d = json.loads((ROOT / "results" / "local" / f"gfull_s{s}_test.json").read_text(encoding="utf-8"))
    p = d["picks"]
    z = np.load(ROOT / "results" / "local" / f"gfull_s{s}_test_ranks.npz")
    key = [k for k in z.files if k.startswith("rank::both")][0]
    r = z[key]
    rows.append(
        dict(
            seed=s,
            base=d["base"]["all"],
            both=p["both"]["all"],
            dr=p["dr"]["all"],
            pure=p["pure"]["all"],
            cp=p["cp"]["all"],
            h1=float((r <= 1).mean()),
            h3=float((r <= 3).mean()),
            h10=float((r <= 10).mean()),
            cfg=(p["both"]["k"], p["both"]["tau"], p["both"]["g1"], p["both"]["g2"]),
            cp_margin=p["both"]["all"] - p["dr"]["all"],
        )
    )

for x in rows:
    print(
        "seed{seed} base={base:.6f} both={both:.6f} dr={dr:.6f} pure={pure:.6f} "
        "cpm={cp_margin:+.6f} H1={h1:.4f} H3={h3:.4f} H10={h10:.4f} cfg={cfg}".format(**x)
    )

print()
for k in ("base", "both", "dr", "pure", "cp", "h1", "h3", "h10", "cp_margin"):
    v = [x[k] for x in rows]
    print(f"mean {k:10s} {st.mean(v):.6f}   sd(sample) {st.stdev(v):.6f}")

summary = {k: st.mean([x[k] for x in rows]) for k in ("base", "both", "dr", "pure", "cp", "h1", "h3", "h10", "cp_margin")}
summary["sd"] = {k: st.stdev([x[k] for x in rows]) for k in ("base", "both", "dr", "pure")}
summary["per_seed"] = rows
out = ROOT / "results" / "local" / "gfull_p0_full_summary.json"
out.write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
print("\nwrote", out)
