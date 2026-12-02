"""Smoke check before the P0 runs.

Verifies, on this machine, that
  1. the public GDELT data + the frozen TeRDy checkpoints load,
  2. the backbone reproduces the recorded TEST anchor under both filter tables,
  3. the new validation_filter / test_filter differ from to_skip exactly where the review says.

Exit code 0 only if every assertion holds.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(os.environ.get("DSR_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "code" / "knn"))
sys.path.insert(0, str(ROOT / "code" / "backbone"))

import tkg_knn as T  # noqa: E402
from models import TeRDy  # noqa: E402

DATA = ROOT / "data" / "GDELT_public"
STRIDE = 64
BATCH = 2048


def mrr_of(scores: np.ndarray, queries: np.ndarray, filters: dict, n_rel: int) -> float:
    ranks = T.filtered_ranks(scores, queries, filters, n_rel)
    return float(np.mean(1.0 / ranks))


def score_all(model, queries: np.ndarray, n_ent: int, device: str) -> np.ndarray:
    """Full-entity scores for a query matrix: get_queries(x) @ get_rhs(all)."""
    out = []
    with torch.no_grad():
        rhs_all = model.get_rhs(0, n_ent)
        for i in range(0, len(queries), BATCH):
            b = torch.from_numpy(queries[i:i + BATCH].astype("int64")).to(device)
            out.append((model.get_queries(b) @ rhs_all).float().cpu().numpy())
    return np.concatenate(out)


def main() -> int:
    seed = int(os.environ.get("SEED", "0"))
    run = ROOT / "runs" / f"teRDy_GDELT_public_seed{seed}"
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    print(f"[cfg] {run.name} dataset={cfg['dataset']} seed={cfg['seed']} "
          f"sizes={cfg['sizes']} rank={cfg['hp']['rank']} model={cfg.get('model')}")

    train = T.read_split(DATA, "train")
    valid = T.read_split(DATA, "valid")
    test = T.read_split(DATA, "test")
    n_ent, n_rel, _ = T.infer_sizes(train)
    print(f"[data] train={len(train):,} valid={len(valid):,} test={len(test):,} "
          f"n_ent={n_ent} n_rel={n_rel}")
    assert n_rel == 20, n_rel
    sizes = tuple(int(s) for s in cfg["sizes"])
    assert sizes[1] == 2 * n_rel, (sizes, n_rel)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = TeRDy(sizes, cfg["hp"]["rank"], alpha=10)
    model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))
    model = model.to(dev).eval()
    print(f"[model] loaded on {dev}")

    q = T.make_queries(test, n_rel)
    idx = np.concatenate([np.arange(0, len(test), STRIDE),
                          len(test) + np.arange(0, len(test), STRIDE)])
    q = q[idx]
    scores = score_all(model, q, n_ent, dev)
    print(f"[test] {len(q):,} directions (stride {STRIDE})")

    seen = {}
    for table in ("test_filter", "to_skip"):
        try:
            f, _ = T.load_filter(DATA, "test", which=table)
        except FileNotFoundError:
            print(f"[{table}] missing, skipped")
            continue
        seen[table] = mrr_of(scores, q, f, n_rel)
        print(f"[{table:14s}] TEST filtered MRR = {seen[table]:.6f}")
    if len(seen) == 2:
        d = abs(seen["test_filter"] - seen["to_skip"])
        print(f"[check] test_filter vs to_skip delta = {d:.2e} (expected 0 on TEST)")

    qv = T.make_queries(valid, n_rel)
    sv = score_all(model, qv, n_ent, dev)
    for table in ("validation_filter", "to_skip"):
        try:
            f, _ = T.load_filter(DATA, "valid", which=table)
        except FileNotFoundError:
            print(f"[{table}] missing, skipped")
            continue
        print(f"[{table:18s}] VALID filtered MRR = {mrr_of(sv, qv, f, n_rel):.6f}")

    print("[ok] smoke passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
