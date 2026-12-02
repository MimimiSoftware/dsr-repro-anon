#!/usr/bin/env python3
"""Re-tune (k, tau) for the dense kNN evidence on the *corrected* pipeline.

Why: `k=64, tau=0.1` was picked during the period when `infer_sizes` returned
n_rel = max//2+1, i.e. every reverse query used the wrong relation vector.  The
config is therefore unvalidated.  This script does the expensive scan ONCE
(top-M neighbours, M = 512), dumps it, and then scores a (k, tau) grid from the
dump without rescanning.

Protocol: lam is selected on VALID-V1 only; V2 is held out and reported.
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

LAMS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)


def vote(sim, val, k, tau, n_ent):
    """top-k softmax(tau) vote -> (n_q, n_ent) prob matrix, float32."""
    n_q = sim.shape[0]
    p = np.zeros((n_q, n_ent), dtype=np.float32)
    for s in range(0, n_q, 2048):
        e = min(s + 2048, n_q)
        logits = sim[s:e, :k] / tau
        logits -= logits.max(axis=1, keepdims=True)
        w = np.exp(logits)
        w /= w.sum(axis=1, keepdims=True)
        idx = val[s:e, :k]
        np.add.at(p[s:e], (np.arange(e - s)[:, None].repeat(k, 1), idx), w)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--runtime", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--split", default="valid")
    ap.add_argument("--m", type=int, default=512, help="neighbours kept by the scan")
    ap.add_argument("--ks", default="16,64,256")
    ap.add_argument("--taus", default="0.05,0.1,0.2")
    ap.add_argument("--store-chunk", type=int, default=20000)
    ap.add_argument("--q-chunk", type=int, default=512)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import torch
    sys.path.insert(0, str(args.runtime))
    from models import TCompoundE, TeRDy, build_backbone

    cfg = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    _arch = cfg.get("model", "TeRDy")
if _arch == "TCompoundE":
    model = TCompoundE(tuple(cfg["sizes"]), cfg["hp"]["rank"])
elif _arch == "TeRDy":
    model = TeRDy(tuple(cfg["sizes"]), cfg["hp"]["rank"], alpha=10)
else:
    model = build_backbone(_arch, tuple(cfg["sizes"]), cfg["hp"]["rank"])
    model.load_state_dict(torch.load(args.run / "best.pt", map_location="cpu",
                                     weights_only=True))
    model.eval()

    train = T.read_split(args.data, "train")
    facts = T.read_split(args.data, args.split)
    n_ent, n_rel, n_time = T.infer_sizes(train)
    with (args.data / "to_skip.pickle").open("rb") as fh:
        filters = pickle.load(fh)
    queries = T.make_queries(facts, n_rel)
    train_q = T.make_queries(train, n_rel)
    n_q, m = len(queries), args.m
    print(f"[cfg] n_q={n_q} n_ent={n_ent} n_rel={n_rel} m={m}", flush=True)

    # ---- guard: the backbone must reproduce the run's recorded VALID MRR -- #
    if args.split == "valid":
        rec = json.loads((args.run / "best.json").read_text(encoding="utf-8"))
        rec_mrr = rec["metrics"]["mrr"]
        sys.path.insert(0, str(args.runtime))
        import common  # noqa: E402
        flt = common.filters([train, facts], n_rel)
        base_f = np.empty((n_q, n_ent), dtype=np.float32)
        with torch.no_grad():
            rhs = model.get_rhs(0, n_ent)
            for s in range(0, n_q, 1024):
                q = torch.as_tensor(queries[s:s + 1024], dtype=torch.long)
                base_f[s:s + 1024] = (model.get_queries(q) @ rhs).numpy()
        rk = T.filtered_ranks(base_f, queries, flt, n_rel)
        got = T.mrr(rk)
        print(f"[guard] official-filter MRR={got:.6f} recorded={rec_mrr:.6f}",
              flush=True)
        assert abs(got - rec_mrr) < 5e-3, (
            f"[guard] backbone MRR {got:.6f} != recorded {rec_mrr:.6f}; "
            "the relation-id side of make_queries is probably wrong again")
        del base_f, rk

    t0 = time.perf_counter()
    qkeys = np.empty((n_q, model.rank), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, n_q, 2048):
            f = torch.as_tensor(queries[s:s + 2048], dtype=torch.long)
            qkeys[s:s + 2048] = model.get_queries(f)[:, :model.rank].numpy()
    qn = qkeys / np.maximum(np.linalg.norm(qkeys, axis=1, keepdims=True), 1e-8)
    print(f"[keys] {qn.shape} ({time.perf_counter()-t0:.1f}s)", flush=True)

    best_sim = np.full((n_q, m), -np.inf, dtype=np.float32)
    best_val = np.zeros((n_q, m), dtype=np.int32)
    total = len(train_q)
    with torch.no_grad():
        for c0 in range(0, total, args.store_chunk):
            c1 = min(c0 + args.store_chunk, total)
            f = torch.as_tensor(train_q[c0:c1], dtype=torch.long)
            blk = model.get_queries(f)[:, :model.rank].numpy()
            bn = blk / np.maximum(np.linalg.norm(blk, axis=1, keepdims=True), 1e-8)
            vals = train_q[c0:c1, 2].astype(np.int32)
            for s in range(0, n_q, args.q_chunk):
                e = min(s + args.q_chunk, n_q)
                sim = qn[s:e] @ bn.T
                cat_sim = np.concatenate([best_sim[s:e], sim], axis=1)
                cat_val = np.concatenate(
                    [best_val[s:e], np.broadcast_to(vals, (e - s, len(vals)))], axis=1)
                part = np.argpartition(-cat_sim, m - 1, axis=1)[:, :m]
                best_sim[s:e] = np.take_along_axis(cat_sim, part, axis=1)
                best_val[s:e] = np.take_along_axis(cat_val, part, axis=1)
            if (c0 // args.store_chunk) % 5 == 0:
                print(f"  [scan] {c1}/{total} ({time.perf_counter()-t0:.0f}s)",
                      flush=True)
    print(f"[scan] done {time.perf_counter()-t0:.1f}s", flush=True)
    # argpartition leaves the kept block unordered: sort it descending so that
    # slicing [:k] really is the top-k for every k <= m.
    order = np.argsort(-best_sim, axis=1)
    best_sim = np.take_along_axis(best_sim, order, axis=1)
    best_val = np.take_along_axis(best_val, order, axis=1)
    print(f"[sort] top1 sim mean={best_sim[:, 0].mean():.4f} "
          f"top{m} sim mean={best_sim[:, -1].mean():.4f}", flush=True)
    if args.cache:
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.cache, sim=best_sim, val=best_val)

    # ---- backbone scores (project-style filter table, same as the run) --- #
    base = np.empty((n_q, n_ent), dtype=np.float32)
    with torch.no_grad():
        rhs = model.get_rhs(0, n_ent)
        for s in range(0, n_q, 1024):
            q = torch.as_tensor(queries[s:s + 1024], dtype=torch.long)
            base[s:s + 1024] = (model.get_queries(q) @ rhs).numpy()
    rk0 = T.filtered_ranks(base, queries, filters, n_rel)
    n = len(facts)
    v1 = np.zeros(len(queries), dtype=bool)
    rng = np.random.default_rng(0)
    pick = rng.permutation(n)[: n // 2]
    v1[pick] = True
    v1[n:] = v1[:n]
    print(f"[base] all={T.mrr(rk0):.6f} v1={T.mrr(rk0[v1]):.6f} "
          f"v2={T.mrr(rk0[~v1]):.6f}", flush=True)

    rows = []
    for k in [int(x) for x in args.ks.split(",")]:
        for tau in [float(x) for x in args.taus.split(",")]:
            p = vote(best_sim, best_val, k, tau, n_ent)
            ev = T.mrr(T.filtered_ranks(p, queries, filters, n_rel))
            grid = []
            for lam in LAMS:
                rk = T.filtered_ranks(T.fuse(base, p, lam), queries, filters, n_rel)
                grid.append({"lam": lam, "v1": T.mrr(rk[v1]),
                             "v2": T.mrr(rk[~v1])})
            sel = max(grid, key=lambda g: g["v1"])
            rows.append({"k": k, "tau": tau, "ev_mrr": ev,
                         "best_lam": sel["lam"], "v1": sel["v1"],
                         "v2": sel["v2"],
                         "v1_delta": sel["v1"] - T.mrr(rk0[v1]),
                         "v2_delta": sel["v2"] - T.mrr(rk0[~v1]),
                         "grid": grid})
            print(f"  k={k:<4} tau={tau:<5} ev={ev:.4f} lam*={sel['lam']:<5} "
                  f"v1={sel['v1']:.6f} v2={sel['v2']:.6f} "
                  f"dV2={rows[-1]['v2_delta']:+.6f}", flush=True)

    base_v2 = T.mrr(rk0[~v1])
    rec = {"dataset": args.data.name, "split": args.split, "m": m,
           "base": {"all": T.mrr(rk0), "v1": T.mrr(rk0[v1]), "v2": base_v2},
           "rows": rows}
    args.out.write_text(json.dumps(rec, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    top = max(rows, key=lambda r: r["v1_delta"])
    print(f"[best on V1] k={top['k']} tau={top['tau']} lam={top['best_lam']} "
          f"dV1={top['v1_delta']:+.6f} dV2={top['v2_delta']:+.6f}", flush=True)


if __name__ == "__main__":
    main()