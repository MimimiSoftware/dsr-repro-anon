#!/usr/bin/env python3
"""Independent audit of the dense-key kNN fusion result.

Nothing here reuses the pipeline's ranking code (`tkg_knn.filtered_ranks`),
its query builder, its neighbour scan or its vote: the point is to recompute a
handful of queries from raw pickles + the checkpoint and compare the resulting
per-query ranks with the ones the pipeline dumped.

Checks
  A  data facts: n_rel is taken from the model (`sizes[1] // 2`), not from the
     data, so the 2026-11-06 "n_rel = max//2 + 1" class of bug cannot recur.
  B  base scores: `<run>/best_valid_ranks.npy` (written by the training code)
     vs our VALID base ranks.
  C  sampled fused ranks: brute-force top-k over every TRAIN fact, own vote,
     own fusion, own filtered rank; compared to `dump_*_ranks.npz`.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np


def load_facts(path):
    with path.open("rb") as fh:
        return np.asarray(pickle.load(fh), dtype=np.int64)


def build_queries(facts, n_rel):
    """rhs block then lhs block; relation of the lhs block is shifted by n_rel."""
    lhs = facts[:, [2, 1, 0, 3]].copy()
    lhs[:, 1] += n_rel
    return np.concatenate([facts, lhs])


def filtered_rank_row(score_row, gold, banned):
    """1 + #{e : score[e] > score[gold], e not banned}  (ties count as not above)."""
    g = score_row[gold]
    above = np.count_nonzero(score_row > g)
    if banned is not None and len(banned):
        above -= np.count_nonzero(score_row[banned] > g)
    return int(above) + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--runtime", type=Path, required=True)
    ap.add_argument("--ranks", type=Path, default=None,
                    help="dump_*_ranks.npz holding base/fused per-query ranks")
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--lam", type=float, default=0.2)
    ap.add_argument("--n_sample", type=int, default=200)
    ap.add_argument("--chunk", type=int, default=20000)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    import torch
    sys.path.insert(0, str(args.runtime))
    from models import TeRDy

    cfg = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    model = TeRDy(tuple(cfg["sizes"]), cfg["hp"]["rank"], alpha=10)
    model.load_state_dict(torch.load(args.run / "best.pt", map_location="cpu",
                                     weights_only=True))
    model.eval()
    rank_dim = model.rank
    n_ent, n_rel = int(cfg["sizes"][0]), int(cfg["sizes"][1]) // 2
    print(f"[cfg] n_ent={n_ent} n_rel={n_rel} rank={rank_dim} "
          f"sizes={cfg['sizes']}")

    train = load_facts(args.data / "train.pickle")
    facts = load_facts(args.data / f"{args.split}.pickle")
    assert train[:, 1].max() < n_rel, "relation ids exceed R"
    q = build_queries(facts, n_rel)
    n_q = len(q)
    with (args.data / "to_skip.pickle").open("rb") as fh:
        flt = pickle.load(fh)
    print(f"[facts] {args.split} rows={len(facts)} queries={n_q} "
          f"train={len(train)}")

    # ---------------- check B: base ranks vs training-time artifact ----------
    art = args.run / "best_valid_ranks.npy"
    if art.exists() and args.split == "valid":
        qv = build_queries(facts, n_rel)
        base_v = np.empty((len(qv), n_ent), dtype=np.float32)
        with torch.no_grad():
            rhs = model.get_rhs(0, n_ent)
            for s in range(0, len(qv), 1024):
                t = torch.as_tensor(qv[s:s + 1024], dtype=torch.long)
                base_v[s:s + 1024] = (model.get_queries(t) @ rhs).numpy()
        ours = np.array([filtered_rank_row(base_v[i], int(qv[i, 2]),
                                          flt["rhs" if qv[i, 1] < n_rel else "lhs"]
                                          .get((int(qv[i, 0]), int(qv[i, 1]),
                                                int(qv[i, 3]))))
                         for i in range(len(qv))])
        ref = np.load(art).ravel()
        if len(ref) == len(ours):
            eq = float(np.mean(ref == ours))
            print(f"[B] training-time ranks: exact-match {eq*100:.2f}%  "
                  f"mean|Δ|={np.mean(np.abs(ref-ours)):.4f}")
            b_res = {"n": int(len(ref)), "exact": eq,
                     "mean_abs_diff": float(np.mean(np.abs(ref - ours))),
                     "ref_mrr": float(np.mean(1.0 / ref)),
                     "our_mrr": float(np.mean(1.0 / ours))}
        else:
            print(f"[B] skipped: artifact length {len(ref)} != {len(ours)}")
            b_res = None
    else:
        b_res = None

    # ---------------- check C: sampled brute-force recomputation ------------
    rng = np.random.default_rng(7)
    idx = np.sort(rng.choice(n_q, size=min(args.n_sample, n_q), replace=False))
    qs = q[idx]
    print(f"[C] sampling {len(idx)} queries (k={args.k} tau={args.tau} "
          f"lam={args.lam})")

    # base scores for the sample: same model, but computed here, not loaded
    base = np.empty((len(qs), n_ent), dtype=np.float32)
    with torch.no_grad():
        rhs = model.get_rhs(0, n_ent)
        for s in range(0, len(qs), 256):
            t = torch.as_tensor(qs[s:s + 256], dtype=torch.long)
            base[s:s + 256] = (model.get_queries(t) @ rhs).numpy()

    # brute-force neighbours over every TRAIN fact, streamed
    qk = np.empty((len(qs), rank_dim), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(qs), 512):
            t = torch.as_tensor(qs[s:s + 512], dtype=torch.long)
            qk[s:s + 512] = model.get_queries(t)[:, :rank_dim].numpy()
    qk /= np.maximum(np.linalg.norm(qk, axis=1, keepdims=True), 1e-8)

    tq = build_queries(train, n_rel)
    k = args.k
    bs = np.full((len(qs), k), -np.inf, dtype=np.float32)
    bv = np.zeros((len(qs), k), dtype=np.int64)
    with torch.no_grad():
        for c0 in range(0, len(tq), args.chunk):
            c1 = min(c0 + args.chunk, len(tq))
            t = torch.as_tensor(tq[c0:c1], dtype=torch.long)
            blk = model.get_queries(t)[:, :rank_dim].numpy()
            blk /= np.maximum(np.linalg.norm(blk, axis=1, keepdims=True), 1e-8)
            sim = qk @ blk.T
            cat_s = np.concatenate([bs, sim], axis=1)
            cat_v = np.concatenate([bv, np.broadcast_to(
                tq[c0:c1, 2][None, :], (len(qs), c1 - c0))], axis=1)
            part = np.argpartition(-cat_s, k - 1, axis=1)[:, :k]
            bs = np.take_along_axis(cat_s, part, axis=1)
            bv = np.take_along_axis(cat_v, part, axis=1)

    order = np.argsort(-bs, axis=1)
    bs = np.take_along_axis(bs, order, axis=1)
    bv = np.take_along_axis(bv, order, axis=1)
    logits = bs / args.tau
    logits -= logits.max(axis=1, keepdims=True)
    w = np.exp(logits)
    w /= w.sum(axis=1, keepdims=True)
    p = np.zeros((len(qs), n_ent), dtype=np.float64)
    np.add.at(p, (np.arange(len(qs))[:, None].repeat(k, 1), bv), w)
    mass = p.sum(1)
    print(f"[C] vote mass min={mass.min():.6f} max={mass.max():.6f}")

    # fusion, written out here rather than imported
    bb = base.astype(np.float64)
    bb -= bb.max(axis=1, keepdims=True)
    pb = np.exp(bb)
    pb /= pb.sum(axis=1, keepdims=True)
    fused = np.log(np.maximum((1.0 - args.lam) * pb + args.lam * p, 1e-12))

    ours_b = np.empty(len(qs), dtype=np.int64)
    ours_f = np.empty(len(qs), dtype=np.int64)
    for i, row in enumerate(qs):
        s_, r_, t_ = int(row[0]), int(row[1]), int(row[3])
        banned = flt["rhs" if r_ < n_rel else "lhs"].get((s_, r_, t_))
        ours_b[i] = filtered_rank_row(base[i], int(row[2]), banned)
        ours_f[i] = filtered_rank_row(fused[i], int(row[2]), banned)

    res = {"data": args.data.name, "split": args.split, "run": str(args.run),
           "k": k, "tau": args.tau, "lam": args.lam, "n_sample": int(len(qs)),
           "mrr_base_ours": float(np.mean(1.0 / ours_b)),
           "mrr_fused_ours": float(np.mean(1.0 / ours_f))}
    print(f"[C] our sample: base={res['mrr_base_ours']:.6f} "
          f"fused={res['mrr_fused_ours']:.6f} "
          f"Δ={res['mrr_fused_ours']-res['mrr_base_ours']:+.6f}")

    if args.ranks is not None and args.ranks.exists():
        d = np.load(args.ranks)
        rb, rf = d["base"][idx], d["fused"][idx]
        eb = float(np.mean(rb == ours_b))
        ef = float(np.mean(rf == ours_f))
        print(f"[C] vs pipeline ranks: base exact {eb*100:.2f}% "
              f"(mean|Δ| {np.mean(np.abs(rb-ours_b)):.4f}), "
              f"fused exact {ef*100:.2f}% "
              f"(mean|Δ| {np.mean(np.abs(rf-ours_f)):.4f})")
        print(f"[C] pipeline sample: base={np.mean(1.0/rb):.6f} "
              f"fused={np.mean(1.0/rf):.6f} "
              f"Δ={np.mean(1.0/rf)-np.mean(1.0/rb):+.6f}")
        res.update({"base_exact": eb, "fused_exact": ef,
                    "base_mean_abs_diff": float(np.mean(np.abs(rb - ours_b))),
                    "fused_mean_abs_diff": float(np.mean(np.abs(rf - ours_f))),
                    "mrr_base_pipeline": float(np.mean(1.0 / rb)),
                    "mrr_fused_pipeline": float(np.mean(1.0 / rf))})
        worst = np.argsort(np.abs(rf - ours_f))[-5:]
        for j in worst:
            if abs(rf[j] - ours_f[j]) > 0:
                print(f"    q={qs[j].tolist()} pipeline={rf[j]} ours={ours_f[j]}")
    if b_res is not None:
        res["ranks_artifact_check"] = b_res
    if args.out:
        args.out.write_text(json.dumps(res, ensure_ascii=False, indent=2),
                            encoding="utf-8")
        print(f"[out] {args.out}")


if __name__ == "__main__":
    main()