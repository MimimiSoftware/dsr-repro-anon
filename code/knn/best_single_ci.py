"""Paired bootstrap of "CP+DR vs the best single source", including pure retrieval.

`analyze_buckets.py` compares both-vs-dr and both-vs-cp only, because the pure
retrieval arm's per-query ranks were not dumped.  For the two GDELT combos the
best single source is pure retrieval, so the comparison the paper actually needs
(both vs best-of-{CP, DR, pure}) is missing.  This script rebuilds that
comparison from the existing dumps:

  * base / cp / dr / both ranks  <- results/local/buckets2/<tag>_ranks.npz
                                    (rows 0..3, rhs block then lhs block)
  * pure ranks                   <- results/local/buckets2/<tag>_pure.npz
                                    (written by dump_pure_ranks.py)

Bootstrap resamples *facts* (the twin pair of a fact is averaged first), so the
unit is the fact, not the query direction.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

ARMS = ("base", "cp", "dr", "both")


def load(tag: str, root: pathlib.Path):
    d = np.load(root / f"{tag}_ranks.npz")
    ranks = d["ranks"]
    n_facts = int(d["n_facts"])
    pure_p = root / f"{tag}_pure.npz"
    pure = np.load(pure_p)["ranks"] if pure_p.exists() else None
    return ranks, n_facts, pure


def twin_mean(ranks: np.ndarray, n_facts: int) -> np.ndarray:
    """Average the two directions of each fact -> shape (n_facts,)."""
    r = 1.0 / ranks.astype(np.float64)
    return 0.5 * (r[:n_facts] + r[n_facts:2 * n_facts])


def boot(delta: np.ndarray, n_boot: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = len(delta)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = delta[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"delta": float(delta.mean()), "se": float(means.std(ddof=1)),
            "ci95": [float(lo), float(hi)], "p_le_0": float((means <= 0).mean())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=pathlib.Path, default=pathlib.Path("results/local/buckets2"))
    ap.add_argument("--tags", default="GDELT_TeRDy,GDELT_TCompoundE")
    ap.add_argument("--n_boot", type=int, default=5000)
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("results/local/best_single_ci.json"))
    args = ap.parse_args()

    out = {}
    for tag in args.tags.split(","):
        ranks, n_facts, pure = load(tag, args.root)
        per = {a: twin_mean(ranks[i], n_facts) for i, a in enumerate(ARMS)}
        if pure is not None:
            per["pure"] = twin_mean(pure, n_facts)
        arms = list(per)
        stack = np.stack([per[a] for a in arms], axis=1)          # (n_facts, n_arms)
        best_idx = stack.argmax(axis=1)
        best = stack[np.arange(len(best_idx)), best_idx]
        both = per["both"]
        rec = {"n_facts": n_facts, "arms": arms,
               "mrr": {a: float(v.mean()) for a, v in per.items()},
               "best_single_counts": {a: int((best_idx == i).sum()) for i, a in enumerate(arms)},
               "both_vs_best_single": boot(both - best, args.n_boot),
               "both_vs_dr": boot(both - per["dr"], args.n_boot)}
        if "pure" in per:
            rec["both_vs_pure"] = boot(both - per["pure"], args.n_boot)
        out[tag] = rec
        print(f"{tag}: " + json.dumps({k: rec[k] for k in ("mrr", "best_single_counts")}, ensure_ascii=False))
        print(f"   both-best_single {rec['both_vs_best_single']['delta']:+.6f} "
              f"CI {rec['both_vs_best_single']['ci95']}")
        if "both_vs_pure" in rec:
            print(f"   both-pure        {rec['both_vs_pure']['delta']:+.6f} "
                  f"CI {rec['both_vs_pure']['ci95']}")

    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[out] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
