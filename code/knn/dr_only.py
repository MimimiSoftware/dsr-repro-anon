#!/usr/bin/env python3
"""DR-only scorer: sweep the injection strength past the old search boundary.

`residual_form.py` needs a materialised `<base>.npz`; the ablation chain deletes
those to keep the 30 GB overlay alive.  This script recomputes the backbone score
chunk by chunk (cheap: one forward per chunk) and sweeps gamma on the neighbour
cache alone:

    F_q(o) = log softmax(f_theta(q, o)) + gamma * log(max(p_knn,q(o), eps))

Gamma reaches 40, well past the 1.0 / 2.0 boundary that the published cells were
picked from, so the question "was the pick truncated?" can be answered on VALID
without touching TEST.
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

EPS = 1e-12


def log_softmax(x):
    x = x.astype(np.float64)
    x -= x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


def dr_logp(sim, val, n_ent, k, tau):
    lg = sim[:, :k] / tau
    lg -= lg.max(axis=1, keepdims=True)
    w = np.exp(lg)
    w /= w.sum(axis=1, keepdims=True)
    p = np.zeros((sim.shape[0], n_ent), dtype=np.float32)
    np.add.at(p, (np.arange(sim.shape[0])[:, None].repeat(k, 1), val[:, :k]), w)
    return np.log(np.maximum(p.astype(np.float64), EPS))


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
    ap.add_argument("--nb", type=Path, required=True)
    ap.add_argument("--split", default="valid", choices=["valid", "test"])
    ap.add_argument("--filter", default="auto",
                    choices=list(T.FILTER_CHOICES),
                    help="filtered-eval table; auto = leak-free per split")
    ap.add_argument("--q_stride", type=int, default=1)
    ap.add_argument("--k", type=int, default=512)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--gammas", default="0.1,0.2,0.3,0.5,0.75,1,1.5,2,3,5,8,12,20,40")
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

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = build_backbone(args.backbone, sizes, args.rank)
    model.load_state_dict(torch.load(args.run / "best.pt", map_location=dev))
    model = model.to(dev).eval()
    with torch.no_grad():
        rhs_all = model.get_rhs(0, n_ent)

    nb = np.load(args.nb)
    sim, val = nb["sim"], nb["val"]
    order = np.argsort(-sim, axis=1)
    sim = np.take_along_axis(sim, order, axis=1)
    val = np.take_along_axis(val, order, axis=1)
    assert len(sim) == n_q, f"nb rows {len(sim)} != n_q {n_q}"

    v1f = np.zeros(n, dtype=bool)
    v1f[np.random.default_rng(0).permutation(n)[: n // 2]] = True
    v1q = np.concatenate([v1f, v1f])

    gammas = [float(x) for x in args.gammas.split(",")]
    acc_b = Acc()
    acc = {g: Acc() for g in gammas}
    acc_ev = Acc()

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
            e = dr_logp(sim[c0:c1], val[c0:c1], n_ent, args.k, args.tau)
            acc_ev.add(T.filtered_ranks(e.copy(), qc, flt, n_rel), v1c)
            for g in gammas:
                acc[g].add(T.filtered_ranks(b + g * e, qc, flt, n_rel), v1c)
            del base, b, e
            print(f"  [chunk] {c1}/{n_q} ({time.perf_counter() - t0:.0f}s)", flush=True)

    b_res = acc_b.result()
    ev = acc_ev.result()
    rows = []
    for g in gammas:
        r = acc[g].result()
        rows.append({"gamma": g, "all": r["all"], "v1": r["v1"], "v2": r["v2"],
                     "dAll": r["all"] - b_res["all"],
                     "dV1": r["v1"] - b_res["v1"], "dV2": r["v2"] - b_res["v2"]})
    pick = max(rows, key=lambda x: (x["v1"], x["v2"]))
    print(f"[base] all={b_res['all']:.7f}")
    print(f"[evidence-only] all={ev['all']:.7f} dAll={ev['all'] - b_res['all']:+.7f}")
    print(f"[pick] gamma={pick['gamma']:g} all={pick['all']:.7f} dV1={pick['dV1']:+.7f}")
    print("[curve] " + " ".join(f"{r['gamma']:g}:{r['all']:.6f}" for r in rows))

    rec = {"label": args.label, "dataset": args.data.name, "split": args.split,
           "k": args.k, "tau": args.tau, "n_q": n_q, "base": b_res,
           "evidence_only": ev, "grid": rows, "picked": pick,
           "protocol": {"filter": f"{flt_name}.pickle, both directions",
                        "q_stride": args.q_stride,
                        "selection": "gamma by VALID-1 MRR; TEST untouched"}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"[out] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
