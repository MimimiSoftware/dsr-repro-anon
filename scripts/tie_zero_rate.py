"""Zero-vote rate for pure retrieval, on the same query set and cache as tie_rules.py.

A query counts as zero-vote when the gold entity never appears among the top-K
retrieved values, i.e. when pure retrieval assigns it no evidence at all.  Under the
filtered ranking used in the paper such a query can only be placed by the score tie
that follows, which is exactly the situation the tie-rule sensitivity table reports.

Usage
-----
python scripts/tie_zero_rate.py --data data/ICEWS14 --nb work/tie14_TeRDy_nb.npz \
    --k 512 --out results/local/review/zero_ICEWS14_TeRDy.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "knn"))

import tkg_knn as T  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", default="test", choices=["valid", "test"])
    ap.add_argument("--nb", type=Path, required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--q_stride", type=int, default=1)
    ap.add_argument("--label", default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    train = T.read_split(args.data, "train")
    facts = T.read_split(args.data, args.split)
    n_ent, n_rel, _ = T.infer_sizes(train)
    if args.q_stride > 1:
        facts = facts[:: args.q_stride]
    queries = T.make_queries(facts, n_rel)
    gold = queries[:, 2].astype(np.int64)

    nb = np.load(args.nb)
    val = nb["val"]
    assert len(val) == len(gold), f"nb rows {len(val)} != queries {len(gold)}"
    k = min(args.k, val.shape[1])
    hit = (val[:, :k] == gold[:, None]).any(axis=1)
    n_q = int(len(gold))
    zero = int((~hit).sum())
    out = {
        "label": args.label or f"{args.data.name}",
        "data": str(args.data),
        "split": args.split,
        "n_q": n_q,
        "k": k,
        "q_stride": args.q_stride,
        "nb": str(args.nb),
        "zero_vote": zero,
        "zero_vote_rate": zero / n_q,
        "coverage_rate": 1.0 - zero / n_q,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[out] {args.out}  n_q={n_q} k={k} zero={zero} ({zero / n_q:.2%})")


if __name__ == "__main__":
    main()
