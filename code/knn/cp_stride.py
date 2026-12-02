#!/usr/bin/env python3
"""CP prior cache for GDELT at q_stride S, computed on the remote GPU.

Reuses `cache_scores.py` exactly: `build_history`, `raw_prior` and the same
TeRDy model construction / row order (rhs block then lhs block) as
`cache_scores.main()`.  The only change is that only the stride-S query rows
are evaluated, because `dense_knn_stream.py --q_stride S` scores
`facts[::S]` and this keeps the CP cache row-aligned with
`work/base_GDELT_{split}_sS.base.npz` (row order: rhs facts[::S], then lhs
facts[::S]) while staying far below the 1 GB write budget.
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(os.environ.get("DSR_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "code/backbone"))
sys.path.insert(0, str(ROOT / "code/knn"))
from cache_scores import build_history, raw_prior  # noqa: E402
from models import TeRDy  # noqa: E402


def lp(p):
    with open(p, "rb") as fh:
        return pickle.load(fh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/GDELT"))
    ap.add_argument("--split", required=True, choices=["valid", "test"])
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--ckpt", default=str(ROOT / "runs/TeRDy_GDELT_seed0/best.pt"))
    ap.add_argument("--rank", type=int, default=6000)
    ap.add_argument("--alpha", type=float, default=10.0)
    ap.add_argument("--tau", type=float, default=30.0)
    ap.add_argument("--beta", type=float, default=64.0)
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = torch.device(args.device)
    train = lp(os.path.join(args.data, "train.pickle"))
    maxis = np.max(train, axis=0)
    n_ent = int(max(maxis[0], maxis[2]) + 1)
    n_pred = int(maxis[1] + 1) * 2
    n_base = n_pred // 2
    split = lp(os.path.join(args.data, f"{args.split}.pickle"))
    _v = lp(os.path.join(args.data, "valid.pickle"))
    _t = lp(os.path.join(args.data, "test.pickle"))
    n_ts = int(max(maxis[3], _v[:, 3].max(), _t[:, 3].max()) + 1)
    del _v, _t

    model = TeRDy((n_ent, n_pred, n_ent, n_ts), args.rank, alpha=args.alpha).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    model.eval()
    rhs_all = model.get_rhs(0, n_ent)
    hist = build_history(train)

    sel = split[:: args.stride]
    q = T_make_queries(sel, n_base)
    print(f"[stride] split={args.split} facts={len(split)} -> {len(sel)} "
          f"directions q={q.shape} n_ent={n_ent} n_ts={n_ts}", flush=True)
    t0 = time.time()
    BASE, PRI, TG = [], [], []
    with torch.no_grad():
        for b0 in range(0, len(q), args.batch):
            qn = q[b0:b0 + args.batch]
            qb = torch.from_numpy(qn.astype("int64")).to(device)
            base = (model.get_queries(qb) @ rhs_all).float().cpu().numpy()
            pr = raw_prior(qn[:, 0], qn[:, 1], qn[:, 3], hist, n_base, n_ent,
                           args.tau, args.beta, tau2=None, w1=0.5)
            BASE.append(base.astype(np.float32))
            PRI.append(pr.astype(np.float32))
            TG.append(qn[:, 2].astype(np.int32))
            if b0 % (args.batch * 20) == 0:
                print(f"  {b0}/{len(q)} {time.time()-t0:.0f}s", flush=True)
    BASE = np.concatenate(BASE); PRI = np.concatenate(PRI); TG = np.concatenate(TG)
    out = args.out
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, BASE=BASE, PRI=PRI, TG=TG, n_ent=np.int64(n_ent),
             facts=sel, stride=np.int64(args.stride))
    print(f"[out] {out} BASE{BASE.shape} PRI{PRI.shape} ({time.time()-t0:.0f}s)", flush=True)


def T_make_queries(facts, n_rel):
    """tkg_knn.make_queries: forward facts then reversed facts with r += n_rel."""
    lhs = facts[:, [2, 1, 0, 3]].copy()
    lhs[:, 1] = lhs[:, 1] + n_rel
    return np.concatenate([facts, lhs], axis=0)


if __name__ == "__main__":
    raise SystemExit(main())
