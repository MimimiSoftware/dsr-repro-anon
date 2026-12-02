#!/usr/bin/env python3
"""DR arm in the *unified residual form* of the paper (v10 eq. 2).

The published pilot fused in probability space,
    p = (1 - lam) * softmax(b) + lam * p_knn,
while the paper's unified framework writes every evidence source as an additive
residual on the backbone score,
    F_q(o) = b_q(o) + sum_m gamma_m * g_m(q) * e_{m,q}(o).
For the dense-retrieval (DR) source the natural choice is
    b = log softmax(backbone scores),  e = log p_knn,  g = 1,
so this script scores the DR arm as `F = b + gamma * e` on a gamma grid,
selecting gamma on VALID-V1 only and reporting V2 / TEST.

Why this matters for the paper: the two forms are *not* the same estimator
(the residual form keeps the backbone log-probability fixed and adds an
un-normalised log-prior, so it can also shift probability mass between the two
heads), hence the pilot number cannot simply be copied into the unified table.
Protocol (identical to `score_from_nb.py`): same V1/V2 split (rng(0)), same
`to_skip.pickle` filtered evaluation, both prediction directions.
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


class Acc:
    def __init__(self):
        self.s = {k: 0.0 for k in ("all", "v1", "v2")}
        self.c = {k: 0 for k in ("all", "v1", "v2")}

    def add(self, rk, v1_chunk):
        r = 1.0 / rk.astype(np.float64)
        self.s["all"] += float(r.sum())
        self.c["all"] += len(r)
        for key, mask in (("v1", v1_chunk), ("v2", ~v1_chunk)):
            self.s[key] += float(r[mask].sum())
            self.c[key] += int(mask.sum())

    def result(self):
        return {k: self.s[k] / self.c[k] for k in self.s}


def log_softmax(x):
    x = x.astype(np.float64)
    x -= x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", default="valid", choices=["valid", "test"])
    ap.add_argument("--filter", default="auto",
                    choices=list(T.FILTER_CHOICES),
                    help="filtered-eval table; auto = leak-free per split")
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--nb", type=Path, required=True)
    ap.add_argument("--configs", default="256:0.05", help="k:tau pairs")
    ap.add_argument("--gammas", default="0.05,0.1,0.2,0.3,0.5,0.75,1.0")
    ap.add_argument("--fixed_gamma", type=float, default=None,
                    help="for TEST: use this gamma (chosen on VALID-1), no grid")
    ap.add_argument("--chunk", type=int, default=4000)
    ap.add_argument("--q_stride", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dump_ranks", default="", metavar="K:TAU",
                    help="save per-query base / fused(best gamma) ranks")
    ap.add_argument("--shuffle_values", action="store_true")
    args = ap.parse_args()

    train = T.read_split(args.data, "train")
    facts = T.read_split(args.data, args.split)
    n_ent, n_rel, _ = T.infer_sizes(train)
    flt, flt_name = T.load_filter(args.data, args.split, args.filter)
    if args.q_stride > 1:
        facts = facts[:: args.q_stride]
    queries = T.make_queries(facts, n_rel)
    n_q, n = len(queries), len(facts)

    nb = np.load(args.nb)
    sim, val = nb["sim"], nb["val"]
    order = np.argsort(-sim, axis=1)
    sim = np.take_along_axis(sim, order, axis=1)
    val = np.take_along_axis(val, order, axis=1)
    if args.shuffle_values:
        vperm = np.random.default_rng(123).permutation(val.shape[0])
        val = val[vperm]
        print("[shuffle] neighbour values permuted across queries", flush=True)
    base = np.load(args.base)["scores"]

    v1f = np.zeros(n, dtype=bool)
    v1f[np.random.default_rng(0).permutation(n)[: n // 2]] = True
    v1q = np.concatenate([v1f, v1f])

    gammas = [float(x) for x in args.gammas.split(",")]
    if args.fixed_gamma is not None:
        gammas = [float(args.fixed_gamma)]
        print(f"[fixed] gamma={gammas[0]:g} (selected on VALID-1)", flush=True)
    specs = [tuple(float(x) for x in s.split(":")) for s in args.configs.split(",")]
    t0 = time.perf_counter()

    acc_b = Acc()
    acc_ev = {s: Acc() for s in specs}
    acc_f = {(s, g): Acc() for s in specs for g in gammas}
    keep = None
    if args.dump_ranks:
        dk, dtau = (float(x) for x in args.dump_ranks.split(":"))
        keep = {"k": int(dk), "tau": dtau, "base": [], "per_g": {g: [] for g in gammas}}

    for c0 in range(0, n_q, args.chunk):
        c1 = min(c0 + args.chunk, n_q)
        v1c, qc = v1q[c0:c1], queries[c0:c1]
        rb = T.filtered_ranks(base[c0:c1], qc, flt, n_rel)
        acc_b.add(rb, v1c)
        if keep is not None:
            keep["base"].append(rb)
        b = log_softmax(base[c0:c1])
        for spec in specs:
            k, tau = int(spec[0]), spec[1]
            logits = sim[c0:c1, :k] / tau
            logits -= logits.max(axis=1, keepdims=True)
            w = np.exp(logits)
            w /= w.sum(axis=1, keepdims=True)
            p = np.zeros((c1 - c0, n_ent), dtype=np.float32)
            np.add.at(p, (np.arange(c1 - c0)[:, None].repeat(k, 1),
                          val[c0:c1, :k]), w)
            acc_ev[spec].add(T.filtered_ranks(p, qc, flt, n_rel), v1c)
            e = np.log(np.maximum(p.astype(np.float64), 1e-12))
            for g in gammas:
                rf = T.filtered_ranks(b + g * e, qc, flt, n_rel)
                acc_f[(spec, g)].add(rf, v1c)
                if (keep is not None and int(spec[0]) == keep["k"]
                        and abs(spec[1] - keep["tau"]) < 1e-12):
                    keep["per_g"][g].append(rf)
        print(f"  [chunk] {c1}/{n_q} ({time.perf_counter()-t0:.0f}s)", flush=True)

    b_res = acc_b.result()
    print(f"[base] all={b_res['all']:.6f} v1={b_res['v1']:.6f} "
          f"v2={b_res['v2']:.6f}", flush=True)
    rec = {"dataset": args.data.name, "split": args.split,
           "form": "residual  F = b + gamma * log p_knn", "base": b_res,
           "configs": []}
    for spec in specs:
        ev = acc_ev[spec].result()
        rows = []
        for g in gammas:
            r = acc_f[(spec, g)].result()
            rows.append({"gamma": g, "all": r["all"], "v1": r["v1"],
                         "v2": r["v2"],
                         "dV1": r["v1"] - b_res["v1"],
                         "dV2": r["v2"] - b_res["v2"],
                         "dAll": r["all"] - b_res["all"]})
        best = max(rows, key=lambda x: x["dV1"])
        print(f"  k={int(spec[0])} tau={spec[1]} ev={ev['all']:.6f} "
              f"gamma*={best['gamma']:g} v1={best['v1']:.6f} v2={best['v2']:.6f} "
              f"dV1={best['dV1']:+.6f} dV2={best['dV2']:+.6f} "
              f"dAll={best['dAll']:+.6f}", flush=True)
        for row in rows:
            mark = " <== picked" if row is best else ""
            print(f"     gamma={row['gamma']:<5g} all={row['all']:.6f} "
                  f"dV1={row['dV1']:+.6f} dV2={row['dV2']:+.6f}{mark}", flush=True)
        rec["configs"].append({"k": int(spec[0]), "tau": spec[1], "ev": ev,
                               "best_gamma": best["gamma"], "grid": rows,
                               "v1": best["v1"], "v2": best["v2"],
                               "dV1": best["dV1"], "dV2": best["dV2"],
                               "dAll": best["dAll"]})

    if keep is not None and keep["base"]:
        dst = args.out.with_name(args.out.stem + "_ranks.npz")
        gstar = rec["configs"][0]["best_gamma"]
        np.savez_compressed(dst,
                            base=np.concatenate(keep["base"]),
                            fused=np.concatenate(keep["per_g"][gstar]),
                            k=keep["k"], tau=keep["tau"], gamma=gstar,
                            v1=v1q)
        print(f"[dump] {dst} (gamma={gstar:g})", flush=True)

    args.out.write_text(json.dumps(rec, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(f"[out] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())