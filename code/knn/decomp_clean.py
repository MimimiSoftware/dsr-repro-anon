#!/usr/bin/env python3
"""Seen/unseen decomposition of the DSR gain, from the clean rank dumps.

`clean_eval.py --dump_ranks` stores per-direction ranks for the backbone and for
every arm, keyed as ``rank::<arm>|<k>|<tau>|<g1>|<g2>``.  This script splits the
test queries by whether the query key ``(s, r, t)`` occurs in TRAIN and reports,
for a chosen arm pair, the per-query mean delta and the bucket's share of the
total MRR delta.  No score matrix is needed.

  lookup   : (s,r,o,t) is a TRAIN fact      -> memorisation (should be 0 here)
  seen_srt : (s,r,t) in TRAIN, gold is not  -> cell interpolation
  unseen   : (s,r,t) not in TRAIN           -> genuine generalisation

Example
-------
    python decomp_clean.py --data ../data/ICEWS14 \
        --ranks ../results/local/clean/ICEWS14_TeRDy_test_ranks.npz \
        --split test --base-arm backbone --arm both --baseline dr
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


def arm_keys(d):
    """Map arm name -> npz key, tolerating any (k, tau, g1, g2) suffix."""
    out = {}
    for key in d.files:
        if not key.startswith("rank::"):
            continue
        arm = key[len("rank::"):].split("|")[0]
        out.setdefault(arm, key)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True,
                    help="dataset dir holding train.pickle and <split>.pickle")
    ap.add_argument("--ranks", type=Path, required=True)
    ap.add_argument("--split", default="test", choices=["valid", "test"])
    ap.add_argument("--arm", default="both",
                    help="treatment arm; 'backbone' uses the stored base ranks")
    ap.add_argument("--baseline", default="backbone",
                    help="reference arm; 'backbone' uses the stored base ranks")
    ap.add_argument("--q_stride", type=int, default=None,
                    help="defaults to the stride recorded in the dump")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    d = np.load(args.ranks)
    stride = int(d["q_stride"]) if args.q_stride is None else args.q_stride
    keys = arm_keys(d)

    def ranks_of(name):
        if name == "backbone":
            return d["base"].astype(np.int64)
        if name not in keys:
            raise SystemExit(f"[abort] arm {name!r} not in {sorted(keys)}")
        return d[keys[name]].astype(np.int64)

    rt, rr = ranks_of(args.arm), ranks_of(args.baseline)

    facts = T.read_split(args.data, args.split)
    if stride > 1:
        facts = facts[::stride]
    train = T.read_split(args.data, "train")
    assert len(rt) == 2 * len(facts), (len(rt), len(facts), stride)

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

    tot_b, tot_t = mrr(rr), mrr(rt)
    total = tot_t - tot_b
    rec = {"dataset": args.data.name, "split": args.split, "stride": stride,
           "arm": args.arm, "baseline": args.baseline,
           "k": int(d["k"]) if "k" in d.files else None,
           "tau": float(d["tau"]) if "tau" in d.files else None,
           "n_q": int(len(rt) // 2),
           "overall": {"baseline": tot_b, "treatment": tot_t, "delta": total},
           "groups": []}
    for name, m in groups:
        i = both(m)
        if i.sum() == 0:
            rec["groups"].append({"name": name, "n": 0})
            continue
        b, t = mrr(rr[i]), mrr(rt[i])
        rec["groups"].append({
            "name": name, "n": int(i.sum()),
            "baseline": b, "treatment": t, "delta": t - b,
            "share_of_total_delta": ((t - b) * i.sum() / len(rr) / total
                                     if total else 0.0)})

    print(f"== {rec['dataset']} {rec['split']} stride={stride} "
          f"arm={args.arm} vs {args.baseline}")
    print(f"  overall  base={tot_b:.6f} treat={tot_t:.6f} delta={total:+.6f}")
    for g in rec["groups"]:
        if not g["n"]:
            print(f"  {g['name']:<28} n=0")
            continue
        print(f"  {g['name']:<28} n={g['n']:<7} base={g['baseline']:.6f} "
              f"treat={g['treatment']:.6f} delta={g['delta']:+.6f} "
              f"share={g['share_of_total_delta'] * 100:5.1f}%")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rec, ensure_ascii=False, indent=2),
                            encoding="utf-8")
        print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
