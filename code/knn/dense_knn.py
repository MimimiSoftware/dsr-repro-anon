#!/usr/bin/env python3
"""Dense-representation kNN (the actual kNN-KGE mechanism) on ICEWS14.

Why this version
----------------
The discrete-count keys used so far (`tkg_knn.py`, `r2_candidate_knn.py`) gave
neighbour evidence whose discrimination against the backbone's own top-1 is
AUC 0.36-0.44 on the queries the backbone gets wrong, and a plain entity-frequency
prior beats them. kNN-KGE's own key is not a count vector: it is the *dense
hidden representation* of the model at the position where the answer should be
(its anchor is `h_[MASK]`). So the datastore here is

    key  = query vector the backbone produces,  q(s,r,t) = get_queries(s,r,t)
    value = the entity e (the answer, or a neighbour's target)

Two datastores, matching kNN-KGE's two sources
----------------------------------------------
  facts : every TRAIN fact in both directions -> (q(s,r,t), e) storing the
  QUERY vector. Retrieval for a validation query finds TRAIN queries whose
  backbone representation is close, and votes their answers. This is
  "if a similar (head, relation, time) question was asked before, what was the
  answer?"

  ents  : every entity -> the mean of its representation as head
  (`embeddings[0].weight[e,:rank]`), i.e. kNN-KGE's description store. Retrieval
  uses the subject's head representation and votes for similar entities -- a
  *transfer* prior rather than a memorised answer.

Fusion: kNN-KGE's interpolation on the probability scale,
`p = (1-lam) softmax(base) + lam p_kNN`, lam selected on VALID-V1 only.

The self-check recomputes `base` from the model for a few queries and asserts it
matches the cached scores, so the dense keys and the backbone scores are
guaranteed to be from the same weights.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tkg_knn as T  # noqa: E402


def dense_queries(model, facts, batch, device, chunk_rows=2048):
    """Query vectors for an (N,4) fact table, as float32 (N, rank)."""
    import torch
    out = []
    with torch.no_grad():
        for start in range(0, len(facts), chunk_rows):
            f = torch.as_tensor(facts[start:start + chunk_rows], dtype=torch.long,
                                device=device)
            q = model.get_queries(f)[:, :model.rank]
            out.append(q.float().cpu().numpy())
    return np.concatenate(out, axis=0)


def entity_matrix(model):
    w = model.embeddings[0].weight.data
    return w[:, :model.rank].float().cpu().numpy()


def knn_distances(qv, store, k, chunk=512, metric="cos"):
    """Top-k neighbours of each row of qv in `store` (both L2-normalised inside)."""
    qn = qv / np.maximum(np.linalg.norm(qv, axis=1, keepdims=True), 1e-8)
    sn = store / np.maximum(np.linalg.norm(store, axis=1, keepdims=True), 1e-8)
    n = len(qn)
    idx = np.zeros((n, k), dtype=np.int32)
    dist = np.zeros((n, k), dtype=np.float32)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        if metric == "cos":
            d = qn[start:end] @ sn.T                       # similarity in [-1,1]
        else:
            d = -np.sqrt(np.maximum(
                (qn[start:end] ** 2).sum(1, keepdims=True) - 2 * qn[start:end] @ sn.T
                + (sn ** 2).sum(1)[None, :], 0.0))
        part = np.argpartition(-d, k - 1, axis=1)[:, :k]
        idx[start:end] = part
        dist[start:end] = np.take_along_axis(d, part, axis=1)
    return idx, dist


def distribution(idx, dist, values, n_ent, tau, kernel="softmax"):
    """Turn neighbours into p_kNN over entities (kNN-KGE Eq. 6/7)."""
    n = len(idx)
    out = np.zeros((n, n_ent), dtype=np.float64)
    for i in range(n):
        v = values[idx[i]]
        if kernel == "softmax":
            logits = dist[i] / max(tau, 1e-9)
            logits = logits - logits.max()
            w = np.exp(logits)
        else:
            w = np.maximum(dist[i], 0.0)
        w = w / max(w.sum(), 1e-12)
        np.add.at(out[i], v, w)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--runtime", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--base-scores", type=Path, default=None)
    ap.add_argument("--store", choices=["facts", "ents", "both"], default="facts")
    ap.add_argument("--metric", choices=["cos", "l2"], default="cos")
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--lam-grid", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.2, 0.3])
    ap.add_argument("--split", default="valid", choices=["valid", "test"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--check", type=int, default=8)
    ap.add_argument("--dump-p", type=Path, default=None,
                    help="save the kNN distribution for the leakage audit")
    args = ap.parse_args()

    import torch
    sys.path.insert(0, str(args.runtime))
    from models import TeRDy

    cfg = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    model = TeRDy(tuple(cfg["sizes"]), cfg["hp"]["rank"], alpha=10)
    model.load_state_dict(torch.load(args.run / "best.pt", map_location="cpu",
                                    weights_only=True))
    model.to(args.device).eval()

    train = T.read_split(args.data, "train")
    facts = T.read_split(args.data, args.split)
    n_ent, n_rel, n_time = T.infer_sizes(train)
    with (args.data / "to_skip.pickle").open("rb") as fh:
        filters = pickle.load(fh)
    queries = T.make_queries(facts, n_rel)

    def _compute_base():
        import torch as _t
        rhs = model.get_rhs(0, n_ent)
        chunks = []
        with _t.no_grad():
            for start in range(0, len(queries), 1024):
                q = _t.as_tensor(queries[start:start + 1024], dtype=_t.long,
                                 device=args.device)
                chunks.append((model.get_queries(q) @ rhs).float().cpu().numpy())
        return np.concatenate(chunks)

    if args.base_scores is not None and args.base_scores.exists():
        base = np.load(args.base_scores)["scores"]
        # ---- consistency check: cached scores must come from these weights ---- #
        sel = np.arange(0, len(queries), max(1, len(queries) // args.check))[: args.check]
        with torch.no_grad():
            qv_sel = torch.as_tensor(queries[sel], dtype=torch.long, device=args.device)
            rec = (model.get_queries(qv_sel) @ model.get_rhs(0, n_ent)).float().cpu().numpy()
        err = float(np.abs(rec - base[sel]).max())
        print(f"[check] max |recomputed - cached| = {err:.3e}", flush=True)
        assert err < 1e-3, "cached base scores are not from this checkpoint"
    else:
        base = _compute_base()
        if args.base_scores is not None:
            args.base_scores.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(args.base_scores, scores=base.astype(np.float32))
            print(f"[base] saved {args.base_scores}", flush=True)

    t0 = time.perf_counter()
    # ---- datastore ------------------------------------------------------- #
    train_q = T.make_queries(train, n_rel)
    if args.cache and args.cache.exists():
        z = np.load(args.cache)
        store = z["store"]
        values = z["values"]
        print(f"[store] loaded {args.cache.name} {store.shape}", flush=True)
    else:
        store = dense_queries(model, train_q, batch=2048, device=args.device)
        values = train_q[:, 2].astype(np.int32)
        if args.cache:
            args.cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(args.cache, store=store.astype(np.float32), values=values)
        print(f"[store] facts {store.shape}", flush=True)
    t_store = time.perf_counter()

    if args.store == "ents":
        ent = entity_matrix(model)
        qv = ent[queries[:, 0]]
        store_use, values_use = ent, np.arange(n_ent, dtype=np.int32)
    else:
        qv = dense_queries(model, queries, batch=2048, device=args.device)
        store_use, values_use = store, values
    idx, dist = knn_distances(qv, store_use, args.k, metric=args.metric)
    t_knn = time.perf_counter()
    p = distribution(idx, dist, values_use, n_ent, args.tau)
    if args.dump_p:
        args.dump_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.dump_p, p=p.astype(np.float16))
    print(f"[knn] k={args.k} tau={args.tau} metric={args.metric} "
          f"store={args.store} mass={p.sum(1).mean():.4f} "
          f"({t_knn-t_store:.1f}s)", flush=True)

    gold = queries[:, 2]
    rows = np.arange(len(queries))
    ev_ranks = T.filtered_ranks(p, queries, filters, n_rel)
    base_ranks = T.filtered_ranks(base, queries, filters, n_rel)
    top1 = base.argmax(axis=1)
    wrong = top1 != gold
    print(f"[ev] MRR={T.mrr(ev_ranks):.4f} top1={np.mean(ev_ranks==1):.4f} | "
          f"base MRR={T.mrr(base_ranks):.4f} | on wrong queries gold beats top1: "
          f"{np.mean(p[rows, gold][wrong] > p[rows, top1][wrong]):.4f}", flush=True)

    rng = np.random.default_rng(0)
    nf = len(facts)
    v1 = np.zeros(len(queries), dtype=bool)
    v1[rng.permutation(nf)[: nf // 2]] = True
    v1[nf:] = v1[:nf]
    grid = []
    for lam in args.lam_grid:
        rk = T.filtered_ranks(base if lam == 0 else T.fuse(base, p, lam),
                              queries, filters, n_rel)
        grid.append({"lam": lam, "v1": T.mrr(rk[v1]), "v2": T.mrr(rk[~v1]),
                     "all": T.mrr(rk)})
        print(f"  lam={lam:<5g} v1={grid[-1]['v1']:.6f} v2={grid[-1]['v2']:.6f}", flush=True)
    best = max(grid, key=lambda g: (g["v1"], -g["lam"]))
    rk = T.filtered_ranks(base if best["lam"] == 0 else T.fuse(base, p, best["lam"]),
                          queries, filters, n_rel)
    rec_out = {"store": args.store, "metric": args.metric, "tau": args.tau, "k": args.k,
               "base_mrr": T.mrr(base_ranks), "ev_mrr": T.mrr(ev_ranks),
               "ev_top1": float(np.mean(ev_ranks == 1)),
               "gold_beats_top1_wrong": float(np.mean(p[rows, gold][wrong] > p[rows, top1][wrong])),
               "chosen": best, "v1_delta": best["v1"] - T.mrr(base_ranks[v1]),
               "v2_delta": T.mrr(rk[~v1]) - T.mrr(base_ranks[~v1]),
               "grid": grid, "store_sec": t_store - t0, "knn_sec": t_knn - t_store,
               "n_queries": int(len(queries))}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rec_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: rec_out[k] for k in ("store", "tau", "ev_mrr", "chosen",
                                              "v1_delta", "v2_delta")},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()