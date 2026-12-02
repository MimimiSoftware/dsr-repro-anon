#!/usr/bin/env python3
"""Decompose a kNN fusion gain by train/valid overlap, from dumped ranks.

`score_from_nb.py --dump_ranks k:tau:lam` saves per-query base and fused ranks
(plus the VALID-V1 mask).  This script reuses the grouping of `split_gain.py`
but never needs the multi-GB fused score matrix.

  lookup   : (s,r,o,t) is a TRAIN fact        -> memorisation
  seen_srt : (s,r,t) in TRAIN, gold is not    -> cell interpolation
  unseen   : (s,r,t) not in TRAIN             -> genuine generalisation
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tkg_knn as T  # noqa: E402


def mrr(x):
    return float(np.mean(1.0 / x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", default="valid", choices=["valid", "test"])
    ap.add_argument("--ranks", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--q_stride", type=int, default=1,
                    help="must match the stride used for the scan; the rank dump "
                         "then holds 2 * ceil(n_facts / stride) rows")
    args = ap.parse_args()

    train = T.read_split(args.data, "train")
    facts = T.read_split(args.data, args.split)
    if args.q_stride > 1:
        facts = facts[:: args.q_stride]
    d = np.load(args.ranks)
    rb, rf, v1q = d["base"], d["fused"], d["v1"]
    assert len(rb) == len(rf) == len(v1q) == 2 * len(facts), (
        len(rb), len(rf), len(v1q), len(facts))

    train_quads = set(map(tuple, train.tolist()))
    train_srt = set(map(tuple, train[:, [0, 1, 3]].tolist()))
    rows = facts.tolist()
    lookup = np.array([tuple(r) in train_quads for r in rows])
    srt_hit = np.array([(r[0], r[1], r[3]) in train_srt for r in rows])

    def both(m):
        return np.concatenate([m, m])

    groups = [("all", np.ones(len(facts), bool)),
              ("lookup_gold_in_train", lookup),
              ("seen_srt_gold_not_in_train", srt_hit & ~lookup),
              ("unseen_srt", ~srt_hit)]

    _mix = float(d["lam"]) if "lam" in d.files else float(d["gamma"])
    out = {"dataset": args.data.name, "k": int(d["k"]), "tau": float(d["tau"]),
           "lam": _mix, "slices": {}, "groups": []}
    for sname, smask in (("both", np.ones(len(v1q), bool)), ("v1", v1q),
                         ("v2", ~v1q)):
        out["slices"][sname] = {
            "n": int((smask).sum()),
            "base": mrr(rb[smask]), "fused": mrr(rf[smask]),
            "delta": mrr(rf[smask]) - mrr(rb[smask])}
    tot = out["slices"]["both"]
    for name, m in groups:
        i = both(m)
        b, f = mrr(rb[i]), mrr(rf[i])
        out["groups"].append({
            "name": name, "n": int(i.sum()),
            "base": b, "fused": f, "delta": f - b,
            "share_of_total_delta": ((f - b) * i.sum() / len(rb) / tot["delta"]
                                     if tot["delta"] else 0.0)})

    print(f"== {args.data.name} valid  k={out['k']} tau={out['tau']} "
          f"lam={out['lam']}")
    for sname, s in out["slices"].items():
        print(f"  [{sname:<4}] n={s['n']:<6} base={s['base']:.6f} "
              f"fused={s['fused']:.6f} delta={s['delta']:+.6f}")
    for g in out["groups"]:
        print(f"  {g['name']:<28} n={g['n']:<7} base={g['base']:.4f} "
              f"fused={g['fused']:.4f} delta={g['delta']:+.4f} "
              f"share={g['share_of_total_delta']*100:5.1f}%")
    # direction split (rhs block / lhs block)
    n = len(facts)
    for dname, sl in (("rhs", slice(0, n)), ("lhs", slice(n, 2 * n))):
        b, f = mrr(rb[sl]), mrr(rf[sl])
        print(f"  [{dname}] n={n} base={b:.6f} fused={f:.6f} delta={f - b:+.6f}")
        out.setdefault("directions", {})[dname] = {"base": b, "fused": f,
                                                   "delta": f - b}
    if args.out:
        args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                            encoding="utf-8")
        print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
