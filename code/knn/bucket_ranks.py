#!/usr/bin/env python3
"""Item 5 + item 6 in one pass: per-query ranks for four arms, plus the buckets.

For each combo it computes, chunk by chunk on the GPU:

    base  = log softmax(f_theta(q, .))
    z_cp  = standardised log1p(prior)        (time-decayed (s,r,*) count)
    z_dr  = log(max(p_knn, eps))             (top-k neighbour vote)

and evaluates four arms with the (g1, g2) that the ablation chain picked on
VALID-1: backbone, +CP, +DR, +CP+DR.  It writes

    ranks : int32 [4, n_q]        per-query filtered ranks (rhs block then lhs)
    stats : n_cp_hist, cp_top, dr_top, has_cp ...

so that two things can be done offline without touching the model again:

  * item 5 -- bucket by CP evidence coverage (0 / 1-9 / >=10 TRAIN facts with the
    same (s, r)) and by CP-vs-DR agreement (CP empty, agree, conflict);
  * item 6 -- paired bootstrap over queries, with the rhs/lhs twins of the same
    fact kept together (the rank array is [rhs block][lhs block], so a twin pair
    is (i, i + n_facts)).

Buckets are defined from TRAIN history and model output only -- never from
whether TEST happens to be right.

usage:
  python bucket_ranks.py --data data/GDELT --run runs/TeRDy_GDELT_seed0 \
      --backbone TeRDy --rank 6000 --nb work/abl_GDELT_TeRDy_test.npz \
      --q_stride 16 --g1 1 --g2 20 --tag GDELT_TeRDy --out results/local/buckets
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
from cache_scores import build_history, raw_prior  # noqa: E402

EPS = 1e-12


def log_softmax(x):
    x = x.astype(np.float64)
    x -= x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


def cp_std(pri):
    p = np.maximum(pri.astype(np.float64), 0.0)
    L = np.log1p(p)
    return (L - L.mean(axis=1, keepdims=True)) / (L.std(axis=1, keepdims=True) + 1e-6)


def dr_logp(sim, val, n_ent, k, tau):
    lg = sim[:, :k] / tau
    lg -= lg.max(axis=1, keepdims=True)
    w = np.exp(lg)
    w /= w.sum(axis=1, keepdims=True)
    p = np.zeros((sim.shape[0], n_ent), dtype=np.float32)
    np.add.at(p, (np.arange(sim.shape[0])[:, None].repeat(k, 1), val[:, :k]), w)
    return np.log(np.maximum(p.astype(np.float64), EPS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--runtime", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--backbone", required=True, choices=['TeRDy', 'TCompoundE', 'TNTComplEx'])
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--nb", type=Path, required=True)
    ap.add_argument("--split", default="test", choices=["valid", "test"])
    ap.add_argument("--filter", default="auto",
                    choices=list(T.FILTER_CHOICES),
                    help="filtered-eval table; auto = leak-free per split")
    ap.add_argument("--q_stride", type=int, default=1)
    ap.add_argument("--k", type=int, default=512)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--g1", type=float, required=True,
                    help="joint CP weight (CP+DR arm)")
    ap.add_argument("--g2", type=float, required=True,
                    help="joint DR weight (CP+DR arm)")
    ap.add_argument("--g1_cp", type=float, default=None,
                    help="CP-only weight; defaults to --g1 (should be CP's own VALID pick)")
    ap.add_argument("--g2_dr", type=float, default=None,
                    help="DR-only weight; defaults to --g2 (should be DR's own VALID pick)")
    ap.add_argument("--cp_tau", type=float, default=30.0)
    ap.add_argument("--cp_beta", type=float, default=64.0)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import torch
    sys.path.insert(0, str(args.runtime))
    from models import TeRDy, TCompoundE, build_backbone

    train = T.read_split(args.data, "train")
    facts = T.read_split(args.data, args.split)
    n_ent, n_rel, _ = T.infer_sizes(train)
    flt, flt_name = T.load_filter(args.data, args.split, args.filter)
    if args.q_stride > 1:
        facts = facts[:: args.q_stride]
    queries = T.make_queries(facts, n_rel)
    n_q = len(queries)

    cfg = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    sizes = tuple(int(s) for s in cfg["sizes"])
    assert sizes[1] == 2 * n_rel
    n_base = n_rel

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = build_backbone(args.backbone, sizes, args.rank)
    model.load_state_dict(torch.load(args.run / "best.pt", map_location=dev))
    model = model.to(dev).eval()
    with torch.no_grad():
        rhs_all = model.get_rhs(0, n_ent)
    hist = build_history(train)

    nb = np.load(args.nb)
    sim, val = nb["sim"], nb["val"]
    order = np.argsort(-sim, axis=1)
    sim = np.take_along_axis(sim, order, axis=1)
    val = np.take_along_axis(val, order, axis=1)
    assert len(sim) == n_q, f"nb rows {len(sim)} != n_q {n_q}"

    ranks = np.zeros((4, n_q), dtype=np.int32)
    g1c = args.g1 if args.g1_cp is None else args.g1_cp
    g2d = args.g2 if args.g2_dr is None else args.g2_dr
    print(f"[weights] cp-only g1={g1c} dr-only g2={g2d} joint g1={args.g1} g2={args.g2}",
          flush=True)
    n_cp_hist = np.zeros(n_q, dtype=np.int32)
    cp_top = np.full(n_q, -1, dtype=np.int32)
    dr_top = np.full(n_q, -1, dtype=np.int32)

    t0 = time.perf_counter()
    with torch.no_grad():
        for c0 in range(0, n_q, args.chunk):
            c1 = min(c0 + args.chunk, n_q)
            qc = queries[c0:c1]
            ex = torch.from_numpy(qc.astype("int64")).to(dev)
            base = (model.get_queries(ex) @ rhs_all).float().cpu().numpy()
            b = log_softmax(base)
            pri = raw_prior(qc[:, 0].astype(np.int64), qc[:, 1].astype(np.int64),
                            qc[:, 3].astype(np.int64), hist, n_base, n_ent,
                            args.cp_tau, args.cp_beta)
            zc = cp_std(pri)
            e = dr_logp(sim[c0:c1], val[c0:c1], n_ent, args.k, args.tau)

            for i, score in enumerate((base, b + g1c * zc, b + g2d * e,
                                       b + args.g1 * zc + args.g2 * e)):
                ranks[i, c0:c1] = T.filtered_ranks(score, qc, flt, n_rel)
            # how many candidate objects carry any TRAIN history for this (s, r, t);
            # a proxy for the support size of the copy channel
            n_cp_hist[c0:c1] = (pri > 0).sum(axis=1).astype(np.int32)
            cp_top[c0:c1] = zc.argmax(axis=1)
            dr_top[c0:c1] = val[c0:c1, 0]
            del base, b, zc, e, pri
            print(f"  [chunk] {c1}/{n_q} ({time.perf_counter() - t0:.0f}s)", flush=True)

    mrr = (1.0 / ranks).mean(axis=1)
    print(f"[{args.tag}] base={mrr[0]:.6f} cp={mrr[1]:.6f} dr={mrr[2]:.6f} "
          f"both={mrr[3]:.6f}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / f"{args.tag}_ranks.npz",
                        ranks=ranks, n_cp_hist=n_cp_hist,
                        cp_top=cp_top, dr_top=dr_top, n_facts=len(facts))
    meta = {"tag": args.tag, "dataset": args.data.name, "split": args.split,
            "q_stride": args.q_stride, "k": args.k, "tau": args.tau,
            "g1": args.g1, "g2": args.g2, "g1_cp": g1c, "g2_dr": g2d,
            "n_q": n_q, "n_facts": int(len(facts)),
            "mrr": {"base": float(mrr[0]), "cp": float(mrr[1]),
                    "dr": float(mrr[2]), "both": float(mrr[3])}}
    (args.out / f"{args.tag}_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[out] {args.out}/{args.tag}_ranks.npz", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
