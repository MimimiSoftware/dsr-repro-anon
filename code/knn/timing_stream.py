"""Wall-clock breakdown of the DSR phases, streaming variant (review item 09).

`timing_breakdown.py` materialises the whole key datastore as one host matrix:
ICEWS05-15 needs 737,924 x 8,000 fp32 ~= 24 GB and GDELT needs ~110 GB, so on a
33 GB container both are OOM-killed (rc=137).  This variant streams the store in
blocks exactly like `dense_knn_gpu.py` and keeps only O(n_q*k) state, so the same
five phases can be timed on the two large datasets.

Phases (all wall-clock, GPU synced at the boundaries):
  1. build     : encode every TRAIN fact into a key (one-off; discarded here)
  2. backbone  : score every query against all entity candidates
  3. retrieve  : streamed cosine top-k over the TRAIN store + softmax vote
  4. cp        : time-decayed copy prior for every (s, r, t)
  5. fuse_eval : base + g1*z_cp + g2*log p_knn, then filtered ranking

`store_MiB_resident` is the hypothetical size of the full key matrix (what the
paper quotes); the implementation never holds it, only `store_chunk` rows.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tkg_knn as T  # noqa: E402
from cache_scores import build_history, raw_prior  # noqa: E402
from cp_dr_lean import cp_evidence, dr_evidence, log_softmax  # noqa: E402


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def l2_rows(x, eps=1e-8):
    return x.div_(x.norm(2, dim=1, keepdim=True).clamp_min(eps))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--runtime", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--split", default="test", choices=["valid", "test"])
    ap.add_argument("--filter", default="auto", choices=list(T.FILTER_CHOICES))
    ap.add_argument("--k", type=int, default=512)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--g1", type=float, default=0.005)
    ap.add_argument("--g2", type=float, default=0.2)
    ap.add_argument("--q_stride", type=int, default=1)
    ap.add_argument("--q-chunk", type=int, default=512)
    ap.add_argument("--store-chunk", type=int, default=20000)
    ap.add_argument("--key-chunk", type=int, default=4096)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    train = T.read_split(args.data, "train")
    facts = T.read_split(args.data, args.split)
    n_ent, n_rel, n_time = T.infer_sizes(train)
    cfg = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    cfg["runtime"] = str(args.runtime)
    sizes = tuple(cfg["sizes"])
    assert sizes[1] == 2 * n_rel, f"relation table {sizes[1]} != 2R {2 * n_rel}"
    if args.q_stride > 1:
        facts = facts[:: args.q_stride]
    queries = T.make_queries(facts, n_rel)
    train_q = T.make_queries(train, n_rel)
    n_q = len(queries)
    flt, flt_name = T.load_filter(args.data, args.split, args.filter)
    model = T.load_backbone(cfg, args.run, dev)
    rank, k = model.rank, args.k
    print(f"[setup] {args.label} n_q={n_q} n_ent={n_ent} rank={rank} "
          f"store={len(train_q)} k={k} tau={args.tau} filter={flt_name}",
          flush=True)

    P = {"label": args.label, "dataset": args.data.name, "run": args.run.name,
         "split": args.split, "n_q": int(n_q), "k": k, "tau": args.tau,
         "g1": args.g1, "g2": args.g2, "q_stride": args.q_stride,
         "train_facts": int(len(train)), "store_n": int(len(train_q)),
         "filter": flt_name, "device": str(dev),
         "streaming": True, "store_chunk": args.store_chunk,
         "q_chunk": args.q_chunk}

    # ---- 1. build: encode every TRAIN fact once (one-off) ----------------
    sync(); t0 = time.perf_counter()
    with torch.no_grad():
        for c0 in range(0, len(train_q), args.key_chunk):
            c1 = min(c0 + args.key_chunk, len(train_q))
            f = torch.as_tensor(train_q[c0:c1], dtype=torch.long, device=dev)
            l2_rows(model.get_queries(f)[:, :rank])
    sync(); P["build_s"] = round(time.perf_counter() - t0, 2)
    P["store_MiB_resident"] = round(len(train_q) * rank * 4 / 2 ** 20, 1)
    print(f"[build] {P['build_s']}s ({len(train_q)/P['build_s']:.0f} facts/s); "
          f"full-resident keys would be {P['store_MiB_resident']:.0f} MiB",
          flush=True)
    torch.cuda.empty_cache()

    # ---- 2. backbone ------------------------------------------------------
    sync(); t0 = time.perf_counter()
    base = T.backbone_scores(model, queries, n_ent, 1024, dev)
    sync(); P["backbone_s"] = round(time.perf_counter() - t0, 2)
    P["backbone_MiB"] = round(base.nbytes / 2 ** 20, 1)
    print(f"[backbone] {P['backbone_s']}s", flush=True)

    # ---- 3. retrieve: streamed top-k + vote ------------------------------
    # Query keys are computed ONCE (host buffer, n_q x rank fp32); recomputing
    # them per store block would multiply the encoder cost by the block count.
    logp = np.zeros((n_q, n_ent), dtype=np.float32)
    qkeys = np.empty((n_q, rank), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, n_q, args.key_chunk):
            e = min(s + args.key_chunk, n_q)
            q = torch.as_tensor(queries[s:e], dtype=torch.long, device=dev)
            qkeys[s:e] = l2_rows(model.get_queries(q)[:, :rank]).cpu().numpy()
    P["qkeys_MiB"] = round(qkeys.nbytes / 2 ** 20, 1)
    best_sim = torch.full((n_q, k), float("-inf"), dtype=torch.float32, device=dev)
    best_val = torch.zeros((n_q, k), dtype=torch.int32, device=dev)
    sync(); t0 = time.perf_counter()
    with torch.no_grad():
        for c0 in range(0, len(train_q), args.store_chunk):
            c1 = min(c0 + args.store_chunk, len(train_q))
            f = torch.as_tensor(train_q[c0:c1], dtype=torch.long, device=dev)
            bn = l2_rows(model.get_queries(f)[:, :rank])
            bt = bn.t().contiguous()
            del bn
            for s in range(0, n_q, args.q_chunk):
                e = min(s + args.q_chunk, n_q)
                qn = torch.as_tensor(qkeys[s:e], dtype=torch.float32, device=dev)
                sim = qn @ bt                                  # (chunk, m)
                cat_s = torch.cat([best_sim[s:e], sim], dim=1)
                cat_v = torch.cat([
                    best_val[s:e],
                    torch.as_tensor(train_q[c0:c1, 2].astype(np.int32),
                                    dtype=torch.int32, device=dev)
                    .unsqueeze(0).expand(e - s, -1)], dim=1)
                top = torch.topk(cat_s, k, dim=1)
                best_sim[s:e] = top.values
                best_val[s:e] = torch.gather(cat_v, 1, top.indices)
                del sim, cat_s, cat_v, top
            del bt
        # vote, query-chunked
        for s in range(0, n_q, args.q_chunk):
            e = min(s + args.q_chunk, n_q)
            sv = best_sim[s:e].cpu().numpy()
            vv = best_val[s:e].cpu().numpy()
            logp[s:e] = dr_evidence(sv, vv, n_ent, k, args.tau).astype(np.float32)
    sync(); P["retrieve_s"] = round(time.perf_counter() - t0, 2)
    del best_sim, best_val
    torch.cuda.empty_cache()
    print(f"[retrieve] {P['retrieve_s']}s", flush=True)

    # ---- 4. cp ------------------------------------------------------------
    hist = build_history(train)
    zc = np.empty((n_q, n_ent), dtype=np.float32)
    sync(); t0 = time.perf_counter()
    for c0 in range(0, n_q, 2048):
        c1 = min(c0 + 2048, n_q)
        qc = queries[c0:c1]
        pri = raw_prior(qc[:, 0].astype(np.int64), qc[:, 1].astype(np.int64),
                        qc[:, 3].astype(np.int64), hist, n_rel, n_ent, 30.0, 64.0)
        zc[c0:c1] = cp_evidence(pri, "std", "rowsum").astype(np.float32)
        del pri
    sync(); P["cp_s"] = round(time.perf_counter() - t0, 2)
    print(f"[cp] {P['cp_s']}s", flush=True)

    # ---- 5. fuse + filtered ranking --------------------------------------
    sync(); t0 = time.perf_counter()
    b = log_softmax(base).astype(np.float32, copy=False)
    del base
    fused = b
    fused += np.float32(args.g1) * zc
    fused += np.float32(args.g2) * logp
    del zc, logp
    ranks = T.filtered_ranks(fused, queries, flt, n_rel)
    sync(); P["fuse_eval_s"] = round(time.perf_counter() - t0, 2)
    P["mrr"] = round(float((1.0 / ranks).mean()), 7)
    P["h1"] = round(float((ranks == 1).mean()), 5)
    P["h3"] = round(float((ranks <= 3).mean()), 5)
    P["h10"] = round(float((ranks <= 10).mean()), 5)
    print(f"[fuse] {P['fuse_eval_s']}s mrr={P['mrr']:.6f}", flush=True)

    total = sum(P[x] for x in ("build_s", "backbone_s", "retrieve_s", "cp_s",
                               "fuse_eval_s"))
    online = sum(P[x] for x in ("retrieve_s", "cp_s", "fuse_eval_s"))
    P["total_s"] = round(total, 2)
    P["online_s"] = round(online, 2)
    P["ratio_total_over_backbone"] = round(total / max(P["backbone_s"], 1e-9), 2)
    P["ratio_online_over_backbone"] = round(online / max(P["backbone_s"], 1e-9), 2)
    P["per_query_ms"] = {x: round(1000.0 * P[x] / n_q, 3) for x in
                         ("backbone_s", "retrieve_s", "cp_s", "fuse_eval_s")}
    if torch.cuda.is_available():
        P["peak_gpu_MiB"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
    P["notes"] = ("build is one-off; online = retrieve + cp + fuse_eval; "
                  "store_MiB_resident is the hypothetical full key matrix, never "
                  "materialised (store is streamed in store_chunk blocks)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(P, indent=2), encoding="utf-8")
    print(json.dumps(P, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
