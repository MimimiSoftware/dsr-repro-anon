#!/usr/bin/env python3
"""Where exactly does the leaky filter change a VALID rank?

Cheap diagnostic for the 2026-11-11 reviewer finding: `to_skip.pickle` is
byte-identical to `test_filter.pickle`, so the VALID selection pass was filtered
with TEST answers.  This prints, per query, the rank under both tables, and
reports which V1/V2 half the changed queries fall in.

    python diag_filter_leak.py --data data/ICEWS14 \
        --runtime code/backbone --run runs/TeRDy_ICEWS14_seed0 \
        --backbone TeRDy --rank 6000 --q_stride 64
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tkg_knn as T  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--runtime", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--backbone", required=True, choices=['TeRDy', 'TCompoundE', 'TNTComplEx'])
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--split", default="valid", choices=["valid", "test"])
    ap.add_argument("--q_stride", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    import json

    import torch
    sys.path.insert(0, str(args.runtime))
    from models import TCompoundE, TeRDy, build_backbone

    train = T.read_split(args.data, "train")
    facts = T.read_split(args.data, args.split)
    n_ent, n_rel, _ = T.infer_sizes(train)
    if args.q_stride > 1:
        facts = facts[:: args.q_stride]
    queries = T.make_queries(facts, n_rel)
    n_q, n = len(queries), len(facts)

    flt_new, name_new = T.load_filter(args.data, args.split, "auto")
    flt_old, name_old = T.load_filter(args.data, args.split, "to_skip")
    print(f"[filter] clean={name_new}  legacy={name_old}")

    cfg = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    sizes = tuple(int(s) for s in cfg["sizes"])
    dev = torch.device(args.device)
    model = build_backbone(args.backbone, sizes, args.rank)
    model.load_state_dict(torch.load(args.run / "best.pt", map_location=dev))
    model = model.to(dev).eval()
    with torch.no_grad():
        rhs_all = model.get_rhs(0, n_ent)

    rk_new = np.zeros(n_q, np.int32)
    rk_old = np.zeros(n_q, np.int32)
    with torch.no_grad():
        for c0 in range(0, n_q, args.chunk):
            c1 = min(c0 + args.chunk, n_q)
            qc = queries[c0:c1]
            ex = torch.from_numpy(qc.astype("int64")).to(dev)
            sc = (model.get_queries(ex) @ rhs_all).float().cpu().numpy()
            rk_new[c0:c1] = T.filtered_ranks(sc, qc, flt_new, n_rel)
            rk_old[c0:c1] = T.filtered_ranks(sc, qc, flt_old, n_rel)
            del sc

    v1f = np.zeros(n, dtype=bool)
    v1f[np.random.default_rng(0).permutation(n)[: n // 2]] = True
    v1 = np.concatenate([v1f, v1f])

    diff = rk_new != rk_old
    print(f"[overall] queries={n_q} changed={int(diff.sum())} "
          f"({100.0 * diff.mean():.3f}%)")
    print(f"[split]   V1 changed={int(diff[v1].sum())}/{int(v1.sum())} | "
          f"V2 changed={int(diff[~v1].sum())}/{int((~v1).sum())}")
    for nm, m in (("all", np.ones(n_q, bool)), ("v1", v1), ("v2", ~v1)):
        print(f"[mrr] {nm}: clean={float((1.0/rk_new[m]).mean()):.7f} "
              f"legacy={float((1.0/rk_old[m]).mean()):.7f} "
              f"delta={float((1.0/rk_new[m]).mean()-(1.0/rk_old[m]).mean()):+.7f}")
    idx = np.flatnonzero(diff)[:10]
    for i in idx:
        print(f"  q{i} dir={'lhs' if queries[i,1] >= n_rel else 'rhs'} "
              f"gold={queries[i,2]} clean={rk_new[i]} legacy={rk_old[i]} "
              f"half={'V1' if v1[i] else 'V2'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
