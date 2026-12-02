"""Wall-clock breakdown of the DSR phases (plan item 8).

Separates the numbers the full runs only report in aggregate:
  1. build_dr  : encode TRAIN keys (one-off datastore, amortised)
  2. backbone  : score every query against all candidates
  3. retrieve  : cosine top-k + softmax vote on the CPU/GPU (DR channel)
  4. cp        : raw-prior lookup for every (s, r, t) (CP channel)
  5. fuse      : base + g1*z_cp + g2*log p_knn (residual injection)

Signatures follow the repository: `T.load_backbone(cfg, run_dir, device)` needs a
cfg dict carrying `runtime`; `T.backbone_scores(model, queries, n_ent, batch, dev)`;
`build_history(train)` / `raw_prior(...)` come from `cache_scores`.
"""
from __future__ import annotations

import argparse
import json
import pickle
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

EPS = 1e-12


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--runtime", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--split", default="test", choices=["valid", "test"])
    ap.add_argument("--filter", default="auto",
                    choices=list(T.FILTER_CHOICES),
                    help="filtered-eval table; auto = leak-free per split")
    ap.add_argument("--k", type=int, default=512)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--g1", type=float, default=0.005)
    ap.add_argument("--g2", type=float, default=0.2)
    ap.add_argument("--q_stride", type=int, default=1)
    ap.add_argument("--q-chunk", type=int, default=512)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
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
    n_q = len(queries)
    flt, flt_name = T.load_filter(args.data, args.split, args.filter)

    model = T.load_backbone(cfg, args.run, dev)
    P = {"label": args.label, "dataset": args.data.name, "run": args.run.name,
         "split": args.split, "n_q": int(n_q), "k": args.k, "tau": args.tau,
         "g1": args.g1, "g2": args.g2, "q_stride": args.q_stride,
         "train_facts": int(len(train))}

    # ---- 1. datastore: encode TRAIN keys (one-off) -----------------------
    sync(); t0 = time.perf_counter()
    tr_q = T.make_queries(train, n_rel)
    keys, vals = [], []
    with torch.no_grad():
        for c0 in range(0, len(tr_q), 8192):
            q = tr_q[c0:c0 + 8192]
            idx = torch.as_tensor(q, device=dev)
            keys.append(model.get_queries(idx)[:, : model.rank].float().cpu().numpy())
            vals.append(q[:, 2].astype(np.int64))
    K = np.concatenate(keys)
    V = np.concatenate(vals)
    K /= np.maximum(np.linalg.norm(K, axis=1, keepdims=True), 1e-8)
    sync(); P["build_s"] = round(time.perf_counter() - t0, 2)
    P["store_n"] = int(len(K))
    P["store_MiB"] = round(K.nbytes / 2 ** 20, 1)

    # ---- 2. backbone scores ---------------------------------------------
    sync(); t0 = time.perf_counter()
    base = T.backbone_scores(model, queries, n_ent, 1024, dev)
    sync(); P["backbone_s"] = round(time.perf_counter() - t0, 2)
    P["backbone_MiB"] = round(base.nbytes / 2 ** 20, 1)
    # ICEWS05-15 needs 92184 x 10488 f32 = 3.9 GiB per matrix.  Fold the backbone
    # scores into log-probabilities right away so `base` is not resident alongside
    # logp / pri / zc (that peak is what got the process OOM-killed).
    b = log_softmax(base).astype(np.float32)
    del base

    # ---- 3. retrieval + vote --------------------------------------------
    logp = np.zeros((n_q, n_ent), dtype=np.float32)
    sync(); t0 = time.perf_counter()
    for c0 in range(0, n_q, args.q_chunk):
        c1 = min(c0 + args.q_chunk, n_q)
        idx = torch.as_tensor(queries[c0:c1], device=dev)
        with torch.no_grad():
            qv = model.get_queries(idx)[:, : model.rank].float().cpu().numpy()
        qv /= np.maximum(np.linalg.norm(qv, axis=1, keepdims=True), 1e-8)
        sim = qv @ K.T
        top = np.argpartition(-sim, args.k - 1, axis=1)[:, : args.k]
        s = np.take_along_axis(sim, top, axis=1)
        order = np.argsort(-s, axis=1)
        top = np.take_along_axis(top, order, axis=1)
        s = np.take_along_axis(s, order, axis=1)
        logp[c0:c1] = dr_evidence(s, V[top], n_ent, args.k, args.tau).astype(np.float32)
    sync(); P["retrieve_s"] = round(time.perf_counter() - t0, 2)

    # ---- 4. CP prior -----------------------------------------------------
    hist = build_history(train)
    sync(); t0 = time.perf_counter()
    pri = np.zeros((n_q, n_ent), dtype=np.float32)
    for c0 in range(0, n_q, 2048):
        c1 = min(c0 + 2048, n_q)
        qc = queries[c0:c1]
        pri[c0:c1] = raw_prior(qc[:, 0].astype(np.int64), qc[:, 1].astype(np.int64),
                               qc[:, 3].astype(np.int64), hist, n_rel, n_ent,
                               30.0, 64.0)
    zc = cp_evidence(pri, "std", "rowsum").astype(np.float32)
    del pri  # 05-15: 92184 x 10488 float32 ~ 3.9 GiB; drop before fusing
    sync(); P["cp_s"] = round(time.perf_counter() - t0, 2)

    # ---- 5. fusion + filtered ranking (what the paper reports) ----------
    sync(); t0 = time.perf_counter()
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

    total = P["build_s"] + P["backbone_s"] + P["retrieve_s"] + P["cp_s"] + P["fuse_eval_s"]
    online = P["retrieve_s"] + P["cp_s"] + P["fuse_eval_s"]
    P["total_s"] = round(total, 2)
    P["online_s"] = round(online, 2)
    P["ratio_total_over_backbone"] = round(total / max(P["backbone_s"], 1e-9), 2)
    P["ratio_online_over_backbone"] = round(online / max(P["backbone_s"], 1e-9), 2)
    P["per_query_ms"] = {k: round(1000.0 * P[k] / n_q, 3) for k in
                         ("backbone_s", "retrieve_s", "cp_s", "fuse_eval_s")}
    if torch.cuda.is_available():
        P["peak_gpu_MiB"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
    P["notes"] = ("build is one-off and amortised over all queries; online = "
                  "retrieve + cp + fuse_eval; backbone_s is the frozen model forward")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(P, indent=2), encoding="utf-8")
    print(json.dumps(P, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
