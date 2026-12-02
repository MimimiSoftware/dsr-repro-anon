#!/usr/bin/env python3
"""CP + DR joint residual stacking (paper table cell "+CP+DR").

Formal model
------------
    b_q(o)      = log softmax( f_backbone(q, o) )
    z_cp,q(o)   = log( eps + p_cp,q(o) )        (CP, prior-copy arm, residual form)
    z_dr,q(o)   = log( eps + p_dr,q(o) )        (DR, dense-retrieval arm, residual form)
    F_q(o)      = b_q(o) + g1 * z_cp,q(o) + g2 * z_dr,q(o)

with eps = 1e-12 exactly as `residual_form.py` (its `log(max(p, 1e-12))`).
`p_dr` is the top-k cosine-vote distribution of `residual_form.py`
(softmax(sim[:k] / tau) scattered onto `val[:k]`, float32 accumulation).
`p_cp` is the CP prior-support tensor `PRI` written by
`gate_v2_delivery/cache_scores.py` under one of two readings
(`--cp_mode logp` : row-normalised -> p_cp;  `--cp_mode std` : per-query
standardised log1p(PRI), the `gate_v2_delivery/gutil.standardise_prior` form
used by the "+CP (constant)" column).  Default is the residual form `logp`.

Selection protocol (identical to `residual_form.py` / the DR pilot)
-------------------------------------------------------------------
* V1/V2 split: rng(0) permutation of the facts, first n//2 are V1, duplicated
  across the rhs/lhs blocks (`v1q = concat(v1f, v1f)`).
* (g1, g2) chosen ONLY on VALID-1 MRR; VALID-2 and TEST are report-only.
* evaluation: `tkg_knn.filtered_ranks` with `to_skip.pickle`, both directions.

Outputs a json with the full 2-D grid, the picked cell, the single-source arms
(best gamma-1-only and gamma-2-only, each also picked on V1) and deltas.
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


def cp_evidence(pri, mode, norm):
    """Return z_cp, shape (n_q, n_ent), float64."""
    p = np.maximum(pri.astype(np.float64), 0.0)
    if mode == "logp":
        if norm == "rowsum":
            p = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
        return np.log(np.maximum(p, EPS))
    if mode == "std":
        L = np.log1p(p)
        mu = L.mean(axis=1, keepdims=True)
        sd = L.std(axis=1, keepdims=True)
        return (L - mu) / (sd + 1e-6)
    raise ValueError(mode)


def dr_evidence(sim, val, n_ent, k, tau):
    """Top-k dense-retrieval vote distribution -> log p, float64 (n_chunk, n_ent)."""
    logits = sim[:, :k] / tau
    logits -= logits.max(axis=1, keepdims=True)
    w = np.exp(logits)
    w /= w.sum(axis=1, keepdims=True)
    p = np.zeros((sim.shape[0], n_ent), dtype=np.float32)
    np.add.at(p, (np.arange(sim.shape[0])[:, None].repeat(k, 1), val[:, :k]), w)
    return np.log(np.maximum(p.astype(np.float64), EPS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", default="valid", choices=["valid", "test"])
    ap.add_argument("--filter", default="auto",
                    choices=list(T.FILTER_CHOICES),
                    help="filtered-eval table; auto = leak-free per split")
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--nb", type=Path, required=True)
    ap.add_argument("--cp", type=Path, required=True)
    ap.add_argument("--cp_mode", default="logp", choices=["logp", "std"])
    ap.add_argument("--cp_norm", default="rowsum", choices=["rowsum", "none"])
    ap.add_argument("--shuffle_cp", type=int, default=0,
                    help="if >0: control that permutes PRI rows within each direction "
                         "block (seed given by this value); destroys query->prior pairing")
    ap.add_argument("--dr_configs", default="512:0.05", help="k:tau[,k:tau]")
    ap.add_argument("--g1", default="0,0.1,0.2,0.3,0.5,0.75,1.0")
    ap.add_argument("--g2", default="0,0.1,0.2,0.3,0.5,0.75,1.0")
    ap.add_argument("--cells", default="", help="if set: 'g1,g2;g1,g2' restrict evaluation")
    ap.add_argument("--q_stride", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=4000)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", type=Path, required=True)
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

    base = np.load(args.base)["scores"]
    cpz = np.load(args.cp)
    pri = cpz["PRI"]
    cp_base = cpz.get("BASE")
    align = {}
    if cp_base is not None and cp_base.shape == base.shape:
        align = {"max_abs_diff_BASE": float(np.max(np.abs(cp_base.astype(np.float64) - base.astype(np.float64)))),
                 "mean_abs_diff_BASE": float(np.mean(np.abs(cp_base.astype(np.float64) - base.astype(np.float64))))}
    for name, arr in (("base", base), ("nb.sim", sim), ("cp.PRI", pri)):
        assert len(arr) == n_q, f"{name} rows {len(arr)} != n_q {n_q}"
    print(f"[load] n_q={n_q} n_ent={n_ent} n_rel={n_rel} alignment={align}", flush=True)

    v1f = np.zeros(n, dtype=bool)
    v1f[np.random.default_rng(0).permutation(n)[: n // 2]] = True
    v1q = np.concatenate([v1f, v1f])

    specs = [tuple(float(x) for x in s.split(":")) for s in args.dr_configs.split(",")]
    g1s = [float(x) for x in args.g1.split(",")]
    g2s = [float(x) for x in args.g2.split(",")]
    if args.cells:
        cells = [tuple(float(x) for x in c.split(",")) for c in args.cells.split(";") if c.strip()]
    else:
        cells = [(a, b) for a in g1s for b in g2s]

    t0 = time.perf_counter()
    acc_b = Acc()
    ev_acc = {s: Acc() for s in specs}
    cell_acc = {(spec, c): Acc() for spec in specs for c in cells}

    zcp = cp_evidence(pri, args.cp_mode, args.cp_norm)
    zcp = zcp.astype(np.float64)
    if args.shuffle_cp:
        rng = np.random.default_rng(args.shuffle_cp)
        perm = np.concatenate([rng.permutation(n), n + rng.permutation(n)])
        zcp = zcp[perm]

    for c0 in range(0, n_q, args.chunk):
        c1 = min(c0 + args.chunk, n_q)
        v1c, qc = v1q[c0:c1], queries[c0:c1]
        acc_b.add(T.filtered_ranks(base[c0:c1], qc, flt, n_rel), v1c)
        b = log_softmax(base[c0:c1])
        zc = zcp[c0:c1]
        for spec in specs:
            k, tau = int(spec[0]), float(spec[1])
            e = dr_evidence(sim[c0:c1], val[c0:c1], n_ent, k, tau)
            ev_acc[spec].add(T.filtered_ranks(e.copy(), qc, flt, n_rel), v1c)
            for cell in cells:
                g1, g2 = cell
                rf = T.filtered_ranks(b + g1 * zc + g2 * e, qc, flt, n_rel)
                cell_acc[(spec, cell)].add(rf, v1c)
            del e
        print(f"  [chunk] {c1}/{n_q} ({time.perf_counter() - t0:.0f}s)", flush=True)

    b_res = acc_b.result()
    print(f"[base] all={b_res['all']:.7f} v1={b_res['v1']:.7f} v2={b_res['v2']:.7f}", flush=True)

    rec = {
        "label": args.label, "dataset": args.data.name, "split": args.split,
        "form": "F = b + g1*log(eps+p_cp) + g2*log(eps+p_dr)",
        "protocol": {
            "eps": EPS, "cp_mode": args.cp_mode, "cp_norm": args.cp_norm,
            "shuffle_cp": args.shuffle_cp,
            "v1": "rng(0) permutation of facts, first n//2 (V1), duplicated over rhs/lhs blocks",
            "filter": f"{flt_name}.pickle via tkg_knn.filtered_ranks, both directions",
            "q_stride": args.q_stride,
            "selection": "gamma picked on VALID-1 MRR only; V2/TEST report-only",
        },
        "alignment": align,
        "base": b_res,
        "configs": [],
    }
    if args.split == "valid":
        pass

    best = None
    single_cp = None
    single_dr = None
    for spec in specs:
        ev = ev_acc[spec].result()
        rows = []
        for cell in cells:
            r = cell_acc[(spec, cell)].result()
            g1, g2 = cell
            rows.append({"g1": g1, "g2": g2, "all": r["all"], "v1": r["v1"], "v2": r["v2"],
                         "dAll": r["all"] - b_res["all"],
                         "dV1": r["v1"] - b_res["v1"], "dV2": r["v2"] - b_res["v2"]})
        # picked cell: highest V1, deterministic tie-break
        pick = max(rows, key=lambda x: (x["v1"], x["v2"], x["all"], -(x["g1"] + x["g2"])))
        # single-source arms restricted to this config
        cp_rows = [r for r in rows if r["g2"] == 0.0 and r["g1"] > 0.0]
        dr_rows = [r for r in rows if r["g1"] == 0.0 and r["g2"] > 0.0]
        cp_best = max(cp_rows, key=lambda x: (x["v1"], x["v2"], x["all"])) if cp_rows else None
        dr_best = max(dr_rows, key=lambda x: (x["v1"], x["v2"], x["all"])) if dr_rows else None
        rec["configs"].append({
            "k": int(spec[0]), "tau": spec[1], "ev": ev,
            "grid": rows, "picked": pick, "cp_only_best": cp_best, "dr_only_best": dr_best,
        })
        print(f"  k={int(spec[0])} tau={spec[1]} ev={ev['all']:.7f} "
              f"picked g1={pick['g1']:g} g2={pick['g2']:g} v1={pick['v1']:.7f} "
              f"v2={pick['v2']:.7f} dV1={pick['dV1']:+.7f} dV2={pick['dV2']:+.7f}", flush=True)
        for r in rows:
            mark = " <== picked" if r is pick else (
                " <== cp-only" if r is cp_best else (" <== dr-only" if r is dr_best else ""))
            print(f"     g1={r['g1']:<5g} g2={r['g2']:<5g} all={r['all']:.7f} "
                  f"v1={r['v1']:.7f} dV1={r['dV1']:+.7f} dV2={r['dV2']:+.7f}{mark}", flush=True)
        if best is None or pick["v1"] > best["pick"]["v1"]:
            best = {"config": spec, "pick": pick, "cp_only": cp_best, "dr_only": dr_best, "ev": ev}
        if cp_best is not None and (single_cp is None or cp_best["v1"] > single_cp["row"]["v1"]):
            single_cp = {"config": spec, "row": cp_best}
        if dr_best is not None and (single_dr is None or dr_best["v1"] > single_dr["row"]["v1"]):
            single_dr = {"config": spec, "row": dr_best}

    best_single = single_cp if (single_cp and (not single_dr or single_cp["row"]["v1"] >= single_dr["row"]["v1"])) else single_dr
    rec["picked"] = {
        "config": [int(best["config"][0]), best["config"][1]],
        "g1": best["pick"]["g1"], "g2": best["pick"]["g2"],
        "all": best["pick"]["all"], "v1": best["pick"]["v1"], "v2": best["pick"]["v2"],
        "delta_vs_base": {"all": best["pick"]["dAll"], "v1": best["pick"]["dV1"], "v2": best["pick"]["dV2"]},
    }
    rec["best_single"] = {
        "source": "cp" if best_single is single_cp else "dr",
        "config": [int(best_single["config"][0]), best_single["config"][1]],
        "g1": best_single["row"]["g1"], "g2": best_single["row"]["g2"],
        "all": best_single["row"]["all"], "v1": best_single["row"]["v1"], "v2": best_single["row"]["v2"],
        "delta_vs_base": {"all": best_single["row"]["dAll"], "v1": best_single["row"]["dV1"],
                          "v2": best_single["row"]["dV2"]},
    }
    rec["delta_vs_best_single"] = {
        "all": best["pick"]["all"] - best_single["row"]["all"],
        "v1": best["pick"]["v1"] - best_single["row"]["v1"],
        "v2": best["pick"]["v2"] - best_single["row"]["v2"],
    }
    rec["cp_only_best"] = ({"config": [int(single_cp["config"][0]), single_cp["config"][1]],
                            **{k: single_cp["row"][k] for k in ("g1", "g2", "all", "v1", "v2")}}
                           if single_cp else None)
    rec["dr_only_best"] = ({"config": [int(single_dr["config"][0]), single_dr["config"][1]],
                            **{k: single_dr["row"][k] for k in ("g1", "g2", "all", "v1", "v2")}}
                           if single_dr else None)
    rec["n_q"] = n_q
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"[out] {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
