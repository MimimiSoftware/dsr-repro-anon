"""Summarise the TCompoundE paper-hyperparameter reruns (results/local/paper_hp).

Usage (repo root):
    python scripts/summarize_paper_hp.py
"""
import json
from pathlib import Path
import numpy as np

TARGET = {"ICEWS14": 0.644, "ICEWS05-15": 0.692, "GDELT": 0.433}
ORDER = ["ICEWS14", "ICEWS05-15", "GDELT"]


def main():
    root = Path(__file__).resolve().parent.parent
    src = root / "results" / "local" / "paper_hp"
    rows = {}
    for ds in ORDER:
        pts = []
        for p in sorted(src.glob(f"{ds}_s*_test.json")):
            j = json.loads(p.read_text(encoding="utf-8"))
            m = j["filters"]["test_filter"]
            pts.append((j["seed"], m["mrr"], m["h1"], m["h3"], m["h10"], j["hp"]["rank"]))
        if pts:
            rows[ds] = pts

    print("dataset      seeds  rank   MRR(mean+-sd)        H@1     H@3     H@10   paper   gap")
    for ds in ORDER:
        if ds not in rows:
            print(f"{ds:<12} -      -      (no run yet)")
            continue
        pts = rows[ds]
        mrr = np.array([p[1] for p in pts])
        h1 = np.array([p[2] for p in pts]); h3 = np.array([p[3] for p in pts]); h10 = np.array([p[4] for p in pts])
        sd = mrr.std(ddof=1) if len(mrr) > 1 else 0.0
        rank = pts[0][5]
        gap = mrr.mean() - TARGET[ds]
        print(f"{ds:<12} {len(pts):<6} {rank:<6} {mrr.mean():.4f}+-{sd:.4f}      "
              f"{h1.mean():.4f}  {h3.mean():.4f}  {h10.mean():.4f}  {TARGET[ds]:.3f}  {gap:+.4f}")
        if len(pts) > 1:
            seeds = [p[0] for p in pts]
            print(f"{'':<12} per-seed: " + "  ".join(f"s{s}={m:.4f}" for s, m in zip(seeds, mrr)))


if __name__ == "__main__":
    main()
