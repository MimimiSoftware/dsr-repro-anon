#!/usr/bin/env python3
"""Evidence-only (lambda = 1) metric from a neighbour cache, no backbone scores.

`score_from_nb.py` needs the backbone score matrix (`--base`) to mix
p_base and p_knn.  At lambda = 1 the fused distribution IS the kNN vote, so the
lambda=1 point of the curve can be evaluated from the neighbour cache alone --
which is what we need for GDELT seeds whose base .npz were deleted after use.

Protocol is identical to score_from_nb.py: same VALID-1/VALID-2 halves
(rng(0) over facts), same filtering table, same `filtered_ranks`, neighbours
sorted by similarity before taking top-k (the cache is unsorted!).
"""
from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path

import numpy as np

import tkg_knn as T


class Acc:
    def __init__(self):
        self.s = {"all": 0.0, "v1": 0.0, "v2": 0.0}
        self.n = {"all": 0, "v1": 0, "v2": 0}

    def add(self, rank, v1):
        r = 1.0 / rank.astype(np.float64)
        self.s["all"] += float(r.sum())
        self.n["all"] += len(r)
        self.s["v1"] += float(r[v1].sum())
        self.n["v1"] += int(v1.sum())
        self.s["v2"] += float(r[~v1].sum())
        self.n["v2"] += int((~v1).sum())

    def result(self):
        return {k: (self.s[k] / self.n[k] if self.n[k] else float("nan"))
                for k in ("all", "v1", "v2")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--filter", default="auto",
                    choices=list(T.FILTER_CHOICES),
                    help="filtered-eval table; auto = leak-free per split")
    ap.add_argument("--nb", type=Path, required=True)
    ap.add_argument("--configs", default="512:0.1")
    ap.add_argument("--chunk", type=int, default=4000)
    ap.add_argument("--q_stride", type=int, default=1)
    ap.add_argument("--shuffle_values", action="store_true")
    ap.add_argument("--dump_ranks", default=None,
                    help="K:TAU whose per-query ranks are saved")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    train = T.read_split(args.data, "train")
    facts = T.read_split(args.data, args.split)
    n_ent, n_rel, _ = T.infer_sizes(train)
    flt, flt_name = T.load_filter(args.data, args.split, args.filter)
    if args.q_stride > 1:
        facts = facts[:: args.q_stride]
        print(f"[pilot] q_stride={args.q_stride}: {len(facts)} facts", flush=True)
    queries = T.make_queries(facts, n_rel)
    n_q, n = len(queries), len(facts)

    nb = np.load(args.nb)
    sim, val = nb["sim"], nb["val"]
    order = np.argsort(-sim, axis=1)
    sim = np.take_along_axis(sim, order, axis=1)
    val = np.take_along_axis(val, order, axis=1)
    print(f"[nb] {sim.shape} sorted, top1 mean={sim[:, 0].mean():.4f}", flush=True)
    if args.shuffle_values:
        vperm = np.random.default_rng(123).permutation(val.shape[0])
        val = val[vperm]
        print("[shuffle] neighbour values permuted across queries", flush=True)

    v1f = np.zeros(n, dtype=bool)
    v1f[np.random.default_rng(0).permutation(n)[: n // 2]] = True
    v1q = np.concatenate([v1f, v1f])

    specs = [tuple(float(x) for x in s.split(":")) for s in args.configs.split(",")]
    acc = {s: Acc() for s in specs}
    dump = None
    if args.dump_ranks:
        dk, dtau = (float(x) for x in args.dump_ranks.split(":"))
        dump = {"k": int(dk), "tau": dtau, "ranks": []}
    t0 = time.perf_counter()
    for c0 in range(0, n_q, args.chunk):
        c1 = min(c0 + args.chunk, n_q)
        v1c, qc = v1q[c0:c1], queries[c0:c1]
        for spec in specs:
            k, tau = int(spec[0]), spec[1]
            logits = sim[c0:c1, :k] / tau
            logits = logits - logits.max(axis=1, keepdims=True)
            w = np.exp(logits)
            w /= w.sum(axis=1, keepdims=True)
            p = np.zeros((c1 - c0, n_ent), dtype=np.float32)
            np.add.at(p, (np.arange(c1 - c0)[:, None].repeat(k, 1),
                          val[c0:c1, :k]), w)
            rk = T.filtered_ranks(p, qc, flt, n_rel)
            acc[spec].add(rk, v1c)
            if (dump is not None and k == dump["k"]
                    and abs(tau - dump["tau"]) < 1e-12):
                dump["ranks"].append(rk)
        print(f"  [chunk] {c1}/{n_q} ({time.perf_counter()-t0:.0f}s)", flush=True)

    rec = {"dataset": args.data.name, "split": args.split,
           "q_stride": args.q_stride, "shuffle_values": bool(args.shuffle_values),
           "evidence_only": []}
    for spec in specs:
        r = acc[spec].result()
        rec["evidence_only"].append({"k": int(spec[0]), "tau": spec[1], **r})
        print(f"[evidence k={int(spec[0])} tau={spec[1]}] "
              f"all={r['all']:.6f} v1={r['v1']:.6f} v2={r['v2']:.6f}", flush=True)
    if dump is not None and dump["ranks"]:
        dst = args.out.with_name(args.out.stem + "_ranks.npz")
        np.savez_compressed(dst, fused=np.concatenate(dump["ranks"]),
                            base=np.zeros(1), k=dump["k"], tau=dump["tau"],
                            lam=1.0, v1=v1q)
        print(f"[dump] {dst}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(__import__("json").dumps(rec, indent=2), encoding="utf-8")
    print(f"[out] {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
