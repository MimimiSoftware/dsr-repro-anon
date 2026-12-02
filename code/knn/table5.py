#!/usr/bin/env python3
"""Assemble the five-column main table from the pieces, with each single-source
column tuned on VALID and *applied* to TEST at that value.

Why this script exists: `ablation6.py` only ran the marginals of the picked
(g1,g2) on TEST, so its "+CP" cell is CP evaluated at the joint optimum's g1,
not at CP's own optimum.  For GDELT/TeRDy that reads 0.2373 instead of 0.3440.

Columns
  backbone   ablation6b/<tag>_test.json     -> base.all
  +CP        freqbase/<tag>_test.json      -> value at g1* picked on VALID
  +DR        gamma_boundary2_<tag>_test.json -> value at g2* picked on VALID
  +CP+DR     ablation6b/<tag>_test.json     -> picked all
  pure       ablation6b/<tag>_knn_only.json -> evidence_only[0].all
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

COMBOS = [
    ("ICEWS14_TeRDy", "ICEWS14", "TeRDy", 17926, 3),
    ("ICEWS14_TCompoundE", "ICEWS14", "TCompoundE", 17926, 3),
    ("ICEWS05-15_TeRDy", "ICEWS05-15", "TeRDy", 92184, 3),
    ("ICEWS05-15_TCompoundE", "ICEWS05-15", "TCompoundE", 92184, 3),
    ("GDELT_TeRDy", "GDELT", "TeRDy", 31546, 16),
    ("GDELT_TCompoundE", "GDELT", "TCompoundE", 31546, 16),
]


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def cp_cell(fb: dict):
    """Return the cp_default cell at g1 picked on VALID (v1 argmax) from TEST."""
    if not fb:
        return None
    for v in fb.get("variants", []):
        if v.get("name") == "cp_default":
            grid = v.get("grid", [])
            if not grid:
                return None
            pick = max(grid, key=lambda g: (g.get("v1", -9), g.get("v2", -9)))
            return {"g1": pick["g1"], "all": pick["all"], "v1": pick["v1"], "v2": pick["v2"]}
    return None


def dr_cell(gb: dict):
    if not gb:
        return None
    return gb.get("picked")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("results/local"))
    ap.add_argument("--out", type=Path, default=Path("results/local/table5.json"))
    args = ap.parse_args()
    R = args.root

    rows = []
    for tag, ds, bb, n, stride in COMBOS:
        ab = load(R / "ablation6b" / f"{tag}_test.json")
        kn = load(R / "ablation6b" / f"{tag}_knn_only.json")
        fb = load(R / "freqbase" / f"{tag}_test.json")
        gb = load(R / "gamma_boundary2" / f"{tag}_test.json") or load(R / f"gamma_boundary2_{tag}_test.json")

        base = ab["base"]["all"] if ab else None
        both = ab["picked"]["all"] if ab else None
        g1g2 = (ab["picked"].get("g1"), ab["picked"].get("g2")) if ab else None
        pure = None
        if kn:
            ev = kn.get("evidence_only") or []
            pure = ev[0]["all"] if ev else None
        cp = cp_cell(fb)
        dr = dr_cell(gb)
        row = {"tag": tag, "dataset": ds, "backbone": bb, "n": n,
               "q_stride": stride, "base": base, "both": both, "pure": pure,
               "g1g2": g1g2,
               "cp_g": cp and cp.get("g1"), "cp_all": cp and cp.get("all"),
               "dr_g": dr and dr.get("gamma"), "dr_all": dr and dr.get("all")}
        best_single = max([v for v in (row["cp_all"], row["dr_all"], pure) if v is not None], default=None)
        row["best_single"] = best_single
        row["d_vs_best"] = (both - best_single) if (both is not None and best_single is not None) else None
        rows.append(row)

    print(f"{'combo':22s} {'n':>7s} {'base':>8s} {'+CP':>8s} {'+DR':>8s} {'+CP+DR':>8s} {'pure':>8s} "
          f"{'best1':>8s} {'both-best1':>10s}")
    def f4(x):
        return f"{x:.4f}" if isinstance(x, float) else "   --   "

    for r in rows:
        d = f"{r['d_vs_best']:+.4f}" if r["d_vs_best"] is not None else "   --   "
        print(f"{r['tag']:22s} {r['n']:7d} {f4(r['base'])} {f4(r['cp_all'])} "
              f"{f4(r['dr_all'])} {f4(r['both'])} {f4(r['pure'])} "
              f"{f4(r['best_single'])} {d:>10s}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[out] {args.out}")
    missing = [r["tag"] for r in rows
               if any(r[k] is None for k in ("base", "both", "pure", "cp_all", "dr_all"))]
    if missing:
        print(f"[missing] {missing}")


if __name__ == "__main__":
    main()
