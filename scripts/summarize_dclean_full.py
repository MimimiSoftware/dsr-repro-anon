"""Summarise the D-clean GDELT full-scale five-arm run (q_stride=1, 504,718 directions).

Reads results/local/dclean_full/{TeRDy,TCE}_{valid,test}.json plus *_test_pure.json
and prints a tab:clean-shaped table.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("DSR_ROOT", Path(__file__).resolve().parents[1]))
L = ROOT / "results" / "local" / "dclean_full"

ROWS = [("TeRDy", "TeRDy"), ("TCompoundE", "TCE")]


def load(name: str):
    p = L / name
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def fmt(x, nd=4):
    return "—" if x is None else f"{x:.{nd}f}"


def main() -> None:
    out = {}
    print(f"{'组合':22s} {'n':>8s} {'骨干':>7s} {'CP':>7s} {'DR':>7s} {'双源':>7s} {'纯检索':>7s} {'Δ单一':>9s}")
    for label, tag in ROWS:
        t = load(f"{tag}_test.json")
        if t is None:
            print(f"{'GDELT / ' + label:22s}  (test json missing)")
            continue
        pure = load(f"{tag}_test_pure.json")
        base = t["base"]["all"]
        picks = t["picks"]
        cp = picks.get("cp", {}).get("all")
        dr = picks.get("dr", {}).get("all")
        both = picks.get("both", {}).get("all")
        # pure arm inside clean_eval excludes the backbone term; the separate knn_only
        # run is the retrieval-only score. Prefer the latter when present.
        if pure is not None:
            ev = pure.get("evidence_only") or []
            pure_mrr = ev[0]["all"] if ev else picks.get("pure", {}).get("all")
        else:
            pure_mrr = picks.get("pure", {}).get("all")
        singles = [v for v in (base, cp, dr, pure_mrr) if v is not None]
        best_single = max(singles)
        delta = both - best_single
        print(
            f"{'GDELT / ' + label:22s} {t['n_q']:8d} {fmt(base):>7s} {fmt(cp):>7s} {fmt(dr):>7s} "
            f"{fmt(both):>7s} {fmt(pure_mrr):>7s} {delta:+9.6f}"
        )
        out[label] = dict(
            n_q=t["n_q"],
            backbone=base,
            cp=cp,
            dr=dr,
            both=both,
            pure=pure_mrr,
            best_single=best_single,
            delta_vs_best_single=delta,
            picks=picks,
            test_json=f"{tag}_test.json",
            pure_json=f"{tag}_test_pure.json" if pure is not None else None,
        )

    if out:
        dest = L / "dclean_full_summary.json"
        dest.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\n[ok] wrote {dest.relative_to(ROOT)}")
    else:
        sys.exit("[abort] no test json found")


if __name__ == "__main__":
    main()
