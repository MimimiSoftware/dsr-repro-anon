"""Dump per-query filtered ranks for the pure-retrieval (evidence-only) arm.

Needed to test "CP+DR vs the best single source *including* pure retrieval" with
a paired bootstrap: `bucket_ranks.py` dumps base / cp / dr / both, but not the
evidence-only arm.  For the two GDELT combos the best single source IS pure
retrieval, so without this the comparison is incomplete.

Layout matches `bucket_ranks.py`: int32, rhs block first then lhs block, so the
twin pair of a fact is at i and i + n_facts.

The evidence-only distribution is exactly the kNN vote at lambda = 1:
    p(o) = sum_{i in top-k, v_i = o} softmax(sim / tau)
so this mirrors `knn_only.py` (same filter table, same sorting, same stride).
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

import tkg_knn as T


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--nb", type=Path, required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--q_stride", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=4000)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    train = T.read_split(args.data, "train")
    facts = T.read_split(args.data, "test")
    n_ent, n_rel, _ = T.infer_sizes(train)
    with (args.data / "to_skip.pickle").open("rb") as fh:
        flt = pickle.load(fh)
    if args.q_stride > 1:
        facts = facts[:: args.q_stride]
    queries = T.make_queries(facts, n_rel)
    n_q = len(queries)

    nb = np.load(args.nb)
    sim, val = nb["sim"], nb["val"]
    order = np.argsort(-sim, axis=1)
    sim = np.take_along_axis(sim, order, axis=1)[:, : args.k]
    val = np.take_along_axis(val, order, axis=1)[:, : args.k]

    ranks = np.empty(n_q, dtype=np.int32)
    for c0 in range(0, n_q, args.chunk):
        c1 = min(c0 + args.chunk, n_q)
        logits = sim[c0:c1] / args.tau
        logits -= logits.max(axis=1, keepdims=True)
        w = np.exp(logits)
        w /= w.sum(axis=1, keepdims=True)
        p = np.zeros((c1 - c0, n_ent), dtype=np.float32)
        np.add.at(p, (np.arange(c1 - c0)[:, None].repeat(args.k, 1), val[c0:c1]),
                  w)
        ranks[c0:c1] = T.filtered_ranks(p, queries[c0:c1], flt, n_rel)

    np.savez_compressed(args.out, ranks=ranks)
    meta = {"n_q": int(n_q), "k": args.k, "tau": args.tau,
            "q_stride": args.q_stride, "source": "evidence_only",
            "mrr": float((1.0 / ranks).mean()),
            "h1": float((ranks == 1).mean()),
            "h3": float((ranks <= 3).mean()),
            "h10": float((ranks <= 10).mean())}
    print(json.dumps(meta))
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2),
                                             encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
