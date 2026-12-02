"""Dump BACKBONE filtered ranks (the g=0 end) for a run, so table B-2 can report
H@1/H@3/H@10 for both the backbone and the +DR arm.

Uses the same loader/filter protocol as cp_only.py:
  T.load_backbone(cfg) -> scores per query -> T.filtered_ranks(scores, queries, flt, n_rel)
"""
import argparse
import json
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tkg_knn as T  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runtime", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="test", choices=["valid", "test"])
    ap.add_argument("--q_stride", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    data = pathlib.Path(args.data)
    tr = T.read_split(data, "train")
    facts = T.read_split(data, args.split)
    n_ent, n_rel, _ = T.infer_sizes(tr)
    queries = T.make_queries(facts, n_rel)
    if args.q_stride > 1:
        keep = np.arange(0, len(queries), args.q_stride)
        queries = queries[keep]
    skip = T.load_pickle(data / "to_skip.pickle")

    model = T.load_backbone(pathlib.Path(args.run), pathlib.Path(args.runtime), prefer_cuda=True)
    n = len(queries)
    ranks = np.zeros(n, dtype=np.int32)
    for s in range(0, n, args.chunk):
        e = min(s + args.chunk, n)
        sc = T.backbone_scores(model, queries[s:e], n_ent)
        flt = T.filters_for(skip, queries[s:e], n_ent)
        ranks[s:e] = T.filtered_ranks(sc, queries[s:e], flt, n_rel)
    r = ranks.astype(np.float64)
    mrr = float((1.0 / r).mean())
    print(f"[base] n={n} MRR={mrr:.6f} H@1={(r <= 1).mean():.4f} "
          f"H@3={(r <= 3).mean():.4f} H@10={(r <= 10).mean():.4f}")
    np.savez_compressed(args.out, ranks=ranks)
    with open(args.out.replace(".npz", ".json"), "w", encoding="utf-8") as f:
        json.dump({"n": int(n), "mrr": mrr}, f)


if __name__ == "__main__":
    main()
