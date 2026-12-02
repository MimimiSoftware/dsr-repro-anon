# -*- coding: utf-8 -*-
"""Summarise the public-split GDELT x TCompoundE runs into a Table-3 row.

Reads results/local/pub_tce/s{S}_{valid,test}.json, s{S}_test_pure.json and
s{S}_test_shuffled.json for every seed that exists, and prints the three-seed
mean +- sd for backbone / CP / DR / DSR / pure retrieval, plus the DSR-minus-best-
single-source gap, the CP marginal and the shuffled control.

Usage:
    python scripts/summarize_pub_tce.py [--dir results/local/pub_tce] [--seeds 0 1 2]
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def load(p: Path):
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def arm_all(js, name):
    """Return the MRR of one frozen arm from a clean_eval dump."""
    arms = js.get("arms")
    if isinstance(arms, list):
        for a in arms:
            if a.get("arm") == name:
                return a.get("all")
    elif isinstance(arms, dict) and name in arms:
        v = arms[name]
        # clean_eval stores {"cp": [ {...} ], ...}: the frozen pick is the single entry
        if isinstance(v, list):
            return v[0].get("all") if v else None
        return v.get("all")
    return None


def pure_all(js):
    ev = js.get("evidence_only")
    if isinstance(ev, list) and ev:
        return ev[0].get("all")
    return None


def pm(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "     n/a    "
    if len(xs) == 1:
        return f"{xs[0]:.4f}      "
    return f"{st.mean(xs):.4f}±{st.stdev(xs):.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(REPO / "results" / "local" / "pub_tce"))
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    a = ap.parse_args()
    d = Path(a.dir)

    rows = []
    for s in a.seeds:
        test = load(d / f"s{s}_test.json")
        if test is None:
            continue
        pure = load(d / f"s{s}_test_pure.json")
        shuf = load(d / f"s{s}_test_shuffled.json")
        base = (test.get("base") or {}).get("all")
        cp = arm_all(test, "cp")
        dr = arm_all(test, "dr")
        both = arm_all(test, "both")
        pr = pure_all(pure) if pure else None
        singles = [x for x in (base, cp, dr, pr) if x is not None]
        best = max(singles) if singles else None
        rows.append({
            "seed": s, "n_q": test.get("n_q"), "base": base, "cp": cp, "dr": dr,
            "both": both, "pure": pr, "best_single": best,
            "gap": (both - best) if (both is not None and best is not None) else None,
            "cp_marginal": (both - dr) if (both is not None and dr is not None) else None,
            "shuffled": arm_all(shuf, "both") if shuf else None,
            "cfg": (test.get("picks") or {}).get("both"),
        })

    if not rows:
        print(f"[empty] no s*_test.json under {d}")
        return
    for r in rows:
        print(f"seed {r['seed']}: n={r['n_q']} base={r['base']:.4f} cp={r['cp']:.4f} "
              f"dr={r['dr']:.4f} dsr={r['both']:.4f} pure={r['pure']:.4f} "
              f"gap={r['gap']:+.4f} cp_marg={r['cp_marginal']:+.4f} "
              f"cfg={r['cfg']}")
        if r["shuffled"] is not None:
            print(f"          shuffled DSR={r['shuffled']:.4f} "
                  f"(delta vs backbone {r['shuffled'] - r['base']:+.4f})")
    print()
    print("| 骨干 | CP | DR | DSR | 仅检索 | DSR−最佳单源 | CP 边际 |")
    print(f"| {pm([r['base'] for r in rows])} | {pm([r['cp'] for r in rows])} | "
          f"{pm([r['dr'] for r in rows])} | {pm([r['both'] for r in rows])} | "
          f"{pm([r['pure'] for r in rows])} | {pm([r['gap'] for r in rows])} | "
          f"{pm([r['cp_marginal'] for r in rows])} |")
    signs = {r["gap"] > 0 for r in rows if r["gap"] is not None}
    print(f"\nseeds with positive gap: {sum(1 for r in rows if (r['gap'] or 0) > 0)}/{len(rows)}"
          f"  (all same sign: {len(signs) <= 1})")


if __name__ == "__main__":
    main()
