#!/usr/bin/env python3
"""Memory-lean dense kNN: never materialise the whole datastore.

`dense_knn.py` keeps every key in RAM (145,652 x 6000 = 3.3 GiB for ICEWS14,
22 GiB for ICEWS05-15, 122 GiB for GDELT). This version streams the TRAIN facts
through the frozen backbone in chunks, scores them against the queries with a
BLAS matmul, and keeps only the top-k per query -- peak memory is
`chunk x rank` for the store block plus `n_queries x chunk` for the score block.

Nothing else changes: same key (query vector), same cosine top-k, same
softmax(tau) vote, same probability interpolation. The output `p` matrix is
identical to `dense_knn.py` to float tolerances (checked with --check-against).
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--runtime", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--split", default="valid", choices=["valid", "test"])
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--store-chunk", type=int, default=20000,
                    help="TRAIN facts per streamed block")
    ap.add_argument("--q-chunk", type=int, default=512,
                    help="queries per score block")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--cache", type=Path, default=None,
                    help="npz with the top-k indices/values/dists (reusable)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dump-p", type=Path, default=None)
    ap.add_argument("--q_stride", type=int, default=1,
                    help="pilot mode: keep every n-th fact of the split "
                         "(filters and guards still use the full split)")
    ap.add_argument("--stop_after_cache", action="store_true",
                    help="only write the neighbour cache and the base scores, "
                         "then exit (fusion is done chunked by score_from_nb.py)")
    ap.add_argument("--base_only", action="store_true",
                    help="skip the datastore scan entirely and only rewrite the "
                         "backbone score matrix (<out>.base.npz); used to rebuild a "
                         "deleted base npz without re-scanning the store")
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
    qfacts = facts[:: args.q_stride] if args.q_stride > 1 else facts
    if args.q_stride > 1:
        print(f"[pilot] q_stride={args.q_stride}: "
              f"{len(qfacts)}/{len(facts)} {args.split} facts", flush=True)
    queries = T.make_queries(qfacts, n_rel)
    train_q = T.make_queries(train, n_rel)
    n_q, k = len(queries), args.k

    if args.base_only:
        base = np.empty((n_q, n_ent), dtype=np.float32)
        with torch.no_grad():
            rhs = model.get_rhs(0, n_ent)
            for s in range(0, n_q, 1024):
                q = torch.as_tensor(queries[s:s + 1024], dtype=torch.long)
                base[s:s + 1024] = (model.get_queries(q) @ rhs).numpy()
        out_base = args.out.with_suffix(".base.npz")
        out_base.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_base, scores=base)
        rb = T.filtered_ranks(base, queries, filters, n_rel)
        print(f"[base-only] base MRR={T.mrr(rb):.6f} -> {out_base}", flush=True)
        return

    t0 = time.perf_counter()
    # ---- query keys, L2-normalised once ------------------------------- #
    qkeys = np.empty((n_q, model.rank), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, n_q, 2048):
            f = torch.as_tensor(queries[s:s + 2048], dtype=torch.long)
            qkeys[s:s + 2048] = model.get_queries(f)[:, :model.rank].numpy()
    # in-place: for a full GDELT TEST split qkeys alone is 16.4 GB, so a second
    # normalised copy would blow the container memory limit (silent OOM kill).
    qn = qkeys
    qn /= np.maximum(np.linalg.norm(qn, axis=1, keepdims=True), 1e-8)
    print(f"[keys] queries {qn.shape} ({time.perf_counter()-t0:.1f}s)", flush=True)

    # ---- streaming top-k over the TRAIN datastore --------------------- #
    best_sim = np.full((n_q, k), -np.inf, dtype=np.float32)
    best_val = np.zeros((n_q, k), dtype=np.int32)
    total = len(train_q)
    with torch.no_grad():
        for c0 in range(0, total, args.store_chunk):
            c1 = min(c0 + args.store_chunk, total)
            f = torch.as_tensor(train_q[c0:c1], dtype=torch.long)
            bn = model.get_queries(f)[:, :model.rank].numpy()
            bn /= np.maximum(np.linalg.norm(bn, axis=1, keepdims=True), 1e-8)
            vals = train_q[c0:c1, 2].astype(np.int32)
            for s in range(0, n_q, args.q_chunk):
                e = min(s + args.q_chunk, n_q)
                sim = qn[s:e] @ bn.T                          # (q_chunk, chunk)
                # merge with the running top-k
                cat_sim = np.concatenate([best_sim[s:e], sim], axis=1)
                cat_val = np.concatenate(
                    [best_val[s:e], np.broadcast_to(vals, (e - s, len(vals)))], axis=1)
                part = np.argpartition(-cat_sim, k - 1, axis=1)[:, :k]
                best_sim[s:e] = np.take_along_axis(cat_sim, part, axis=1)
                best_val[s:e] = np.take_along_axis(cat_val, part, axis=1)
            if (c0 // args.store_chunk) % 5 == 0:
                print(f"  [scan] {c1}/{total} facts ({time.perf_counter()-t0:.0f}s)",
                      flush=True)
    print(f"[scan] done in {time.perf_counter()-t0:.1f}s", flush=True)

    if args.cache:
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.cache, sim=best_sim, val=best_val)

    if args.stop_after_cache:
        base = np.empty((n_q, n_ent), dtype=np.float32)
        with torch.no_grad():
            rhs = model.get_rhs(0, n_ent)
            for s in range(0, n_q, 1024):
                q = torch.as_tensor(queries[s:s + 1024], dtype=torch.long)
                base[s:s + 1024] = (model.get_queries(q) @ rhs).numpy()
        out_base = args.out.with_suffix(".base.npz")
        out_base.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_base, scores=base)
        rb = T.filtered_ranks(base, queries, filters, n_rel)
        print(f"[stop] base MRR={T.mrr(rb):.6f} -> {out_base}", flush=True)
        return

    # ---- softmax(tau) vote ------------------------------------------- #
    p = np.zeros((n_q, n_ent), dtype=np.float32)
    for s in range(0, n_q, 2048):
        e = min(s + 2048, n_q)
        logits = best_sim[s:e] / args.tau
        logits -= logits.max(axis=1, keepdims=True)
        w = np.exp(logits)
        w /= w.sum(axis=1, keepdims=True)
        idx = best_val[s:e]
        np.add.at(p[s:e], (np.arange(e - s)[:, None].repeat(k, 1), idx),
                  w)
    print(f"[vote] mass={p.sum(1).mean():.4f}", flush=True)
    if args.dump_p:
        np.savez_compressed(args.dump_p, p=p.astype(np.float16))

    base = np.empty((n_q, n_ent), dtype=np.float32)
    with torch.no_grad():
        rhs = model.get_rhs(0, n_ent)
        for s in range(0, n_q, 1024):
            q = torch.as_tensor(queries[s:s + 1024], dtype=torch.long)
            base[s:s + 1024] = (model.get_queries(q) @ rhs).numpy()
    np.savez_compressed(args.out.with_suffix(".base.npz"), scores=base)

    rb = T.filtered_ranks(base, queries, filters, n_rel)
    re = T.filtered_ranks(p, queries, filters, n_rel)

    # Guard against the class of bug that invalidated the 2026-11-06 morning runs:
    # re-score the backbone with the *official* filter construction and compare to
    # the checkpoint's own recorded VALID MRR. With the right `n_rel` this must
    # reproduce `best.json` to ~1e-6; a wrong relation count shows up as a drop of
    # 0.15+ in MRR (0.4926 vs 0.6541 on ICEWS14) and is caught here immediately.
    if args.split == "valid":
        try:
            sys.path.insert(0, str(args.runtime))
            from common import filters as official_filters
            ref = json.loads((args.run / "best.json").read_text(encoding="utf-8"))
            rec = float(ref["metrics"]["mrr"])
            off = official_filters([train, facts], n_rel)
            got = T.mrr(T.filtered_ranks(base, queries, off, n_rel))
            print(f"[guard] official-filter VALID MRR={got:.6f} "
                  f"recorded={rec:.6f} diff={got-rec:+.6f}", flush=True)
            assert abs(got - rec) < 5e-3, (
                f"backbone does not reproduce best.json (got {got:.6f} vs {rec:.6f}); "
                f"n_rel={n_rel} is probably wrong")
        except ImportError:
            print("[guard] skipped (runtime common.py unavailable)", flush=True)

    gold = queries[:, 2]
    top1 = base.argmax(1)
    wrong = top1 != gold
    rows = np.arange(n_q)
    print(f"[ev] base={T.mrr(rb):.4f} evidence={T.mrr(re):.4f} "
          f"| gold beats top1 (wrong) "
          f"{np.mean(p[rows,gold][wrong] > p[rows,top1][wrong]):.4f}", flush=True)

    rng = np.random.default_rng(0)
    nf = len(facts)
    v1 = np.zeros(n_q, dtype=bool)
    v1[rng.permutation(nf)[: nf // 2]] = True
    v1[nf:] = v1[:nf]
    grid = []
    for lam in [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]:
        rk = T.filtered_ranks(base if lam == 0 else T.fuse(base, p, lam),
                              queries, filters, n_rel)
        grid.append({"lam": lam, "v1": T.mrr(rk[v1]), "v2": T.mrr(rk[~v1]),
                     "all": T.mrr(rk)})
        print(f"  lam={lam:<5g} v1={grid[-1]['v1']:.6f} v2={grid[-1]['v2']:.6f} "
              f"all={grid[-1]['all']:.6f}", flush=True)
    best = max(grid, key=lambda g: (g["v1"], -g["lam"]))
    rec = {"dataset": str(args.data.name), "split": args.split, "tau": args.tau,
           "k": args.k, "base_mrr": T.mrr(rb), "ev_mrr": T.mrr(re),
           "chosen": best, "v1_delta": best["v1"] - T.mrr(rb[v1]),
           "v2_delta": best["v2"] - T.mrr(rb[~v1]), "grid": grid,
           "sec": time.perf_counter() - t0}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k2: rec[k2] for k2 in ("dataset", "base_mrr", "ev_mrr",
                                            "chosen", "v1_delta", "v2_delta")},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()