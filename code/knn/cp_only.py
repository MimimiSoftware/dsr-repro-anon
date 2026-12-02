#!/usr/bin/env python3
"""CP-only scorer (no neighbour cache needed).

Why this exists: `cp_dr_lean.py` always loads a neighbour cache because it scores
the DR channel too, so it cannot be used to test prior variants alone.  This
script scores

    F_q(o) = log softmax(f_theta(q, o))  +  g1 * z_cp,q(o)

for several (cp_tau, cp_beta) settings, picks g1 on VALID-1 and reports TEST.

The point is item 4 of the plan: the CP channel *is* a frequency baseline --
`raw_prior` is a time-decayed count of (s, r, o) with an optional relation bonus.
Flattening the kernel (cp_tau -> inf) turns it into a pure repeat/frequency count,
so comparing the variants says how much of CP's gain comes from the time kernel
and how much from the relation bonus rather than from the count itself.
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
    mu = L.mean(axis=1, keepdims=True)
    sd = L.std(axis=1, keepdims=True)
    return (L - mu) / (sd + 1e-6)


class Acc:
    def __init__(self):
        self.s = {k: 0.0 for k in ("all", "v1", "v2")}
        self.c = {k: 0 for k in ("all", "v1", "v2")}

    def add(self, rk, v1c):
        r = 1.0 / rk.astype(np.float64)
        self.s["all"] += float(r.sum()); self.c["all"] += len(r)
        for key, m in (("v1", v1c), ("v2", ~v1c)):
            self.s[key] += float(r[m].sum()); self.c[key] += int(m.sum())

    def result(self):
        return {k: self.s[k] / self.c[k] for k in self.s}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--runtime", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--backbone", required=True, choices=['TeRDy', 'TCompoundE', 'TNTComplEx'])
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--split", default="valid", choices=["valid", "test"])
    ap.add_argument("--filter", default="auto",
                    choices=list(T.FILTER_CHOICES),
                    help="filtered-eval table; auto = leak-free per split")
    ap.add_argument("--q_stride", type=int, default=1)
    ap.add_argument("--variants", default="cp_default:30:64,cp_flat:1e9:0,cp_flat_beta:1e9:64,cp_notime_bonus_off:30:0")
    ap.add_argument("--g1", default="0,0.002,0.005,0.02,0.1,0.5,2,5")
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--label", default="")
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
    n_q, n = len(queries), len(facts)

    cfg = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    sizes = tuple(int(s) for s in cfg["sizes"])
    assert sizes[1] == 2 * n_rel, f"relation table {sizes[1]} != 2R {2 * n_rel}"
    n_base = n_rel

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = build_backbone(args.backbone, sizes, args.rank)
    model.load_state_dict(torch.load(args.run / "best.pt", map_location=dev))
    model = model.to(dev).eval()
    with torch.no_grad():
        rhs_all = model.get_rhs(0, n_ent)
    hist = build_history(train)

    v1f = np.zeros(n, dtype=bool)
    v1f[np.random.default_rng(0).permutation(n)[: n // 2]] = True
    v1q = np.concatenate([v1f, v1f])

    variants = []
    for v in args.variants.split(","):
        name, tau, beta = v.split(":")
        variants.append((name, float(tau), float(beta)))
    g1s = [float(x) for x in args.g1.split(",")]

    acc_b = Acc()
    acc = {(vn, g): Acc() for vn, _, _ in variants for g in g1s}

    t0 = time.perf_counter()
    with torch.no_grad():
        for c0 in range(0, n_q, args.chunk):
            c1 = min(c0 + args.chunk, n_q)
            qc = queries[c0:c1]
            ex = torch.from_numpy(qc.astype("int64")).to(dev)
            base = (model.get_queries(ex) @ rhs_all).float().cpu().numpy()
            v1c = v1q[c0:c1]
            acc_b.add(T.filtered_ranks(base, qc, flt, n_rel), v1c)
            b = log_softmax(base)
            for vn, tau, beta in variants:
                pri = raw_prior(qc[:, 0].astype(np.int64), qc[:, 1].astype(np.int64),
                                qc[:, 3].astype(np.int64), hist, n_base, n_ent, tau, beta)
                z = cp_std(pri)
                for g in g1s:
                    acc[(vn, g)].add(T.filtered_ranks(b + g * z, qc, flt, n_rel), v1c)
                del pri, z
            del base, b
            print(f"  [chunk] {c1}/{n_q} ({time.perf_counter() - t0:.0f}s)", flush=True)

    b_res = acc_b.result()
    print(f"[base] all={b_res['all']:.7f} v1={b_res['v1']:.7f} v2={b_res['v2']:.7f}", flush=True)

    rec = {"label": args.label, "dataset": args.data.name, "split": args.split,
           "form": "F = log softmax(f) + g1 * z_cp", "n_q": n_q,
           "protocol": {"filter": f"{flt_name}.pickle, both directions", "q_stride": args.q_stride,
                        "selection": "g1 by VALID-1 MRR"},
           "base": b_res, "variants": []}
    for vn, tau, beta in variants:
        rows = []
        for g in g1s:
            r = acc[(vn, g)].result()
            rows.append({"g1": g, "all": r["all"], "v1": r["v1"], "v2": r["v2"],
                         "dAll": r["all"] - b_res["all"],
                         "dV1": r["v1"] - b_res["v1"], "dV2": r["v2"] - b_res["v2"]})
        pick = max(rows, key=lambda x: (x["v1"], x["v2"]))
        rec["variants"].append({"name": vn, "cp_tau": tau, "cp_beta": beta,
                                "grid": rows, "picked": pick,
                                "best": max(x["all"] for x in rows)})
        print(f"[{vn}] tau={tau:g} beta={beta:g} picked g1={pick['g1']:g} "
              f"all={pick['all']:.7f} dAll={pick['dAll']:+.7f}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"[out] {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
