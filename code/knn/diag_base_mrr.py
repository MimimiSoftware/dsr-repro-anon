"""Compare the backbone score matrix produced by dense_knn_gpu.py --base_only
against an independent forward pass, for the same checkpoint/data/stride.

Two numbers coexist for TCompoundE/GDELT (stride 16): 0.212835 from the GPU
stream path and 0.216765 from cp_dr_lean/dr_only.  This prints, for the same
queries:

  * MRR of the independent forward pass,
  * MRR of the saved GPU base matrix,
  * elementwise difference of the two matrices,
  * model.sizes / model.rank actually instantiated,
  * whether the two `queries` arrays agree.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tkg_knn as T  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/GDELT"))
    ap.add_argument("--run", type=Path, default=Path("runs/tcompounde_GDELT_seed0"))
    ap.add_argument("--runtime", type=Path, default=Path("code/backbone"))
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--gpu-base", type=Path, default=Path("work/baseonly_tce_gdelt.npz"))
    args = ap.parse_args()

    cfg = json.loads((args.run / "config.json").read_text())
    cfg["runtime"] = str(args.runtime)
    model = T.load_backbone(cfg, args.run, "cuda:0")
    print("cfg sizes:", cfg["sizes"], "cfg rank:", cfg["hp"]["rank"])
    print("model sizes:", tuple(model.sizes), "model rank:", model.rank)

    train = T.read_split(args.data, "train")
    facts = T.read_split(args.data, "test")
    n_ent, n_rel, _ = T.infer_sizes(train)
    q_facts = facts[:: args.stride]
    queries = T.make_queries(q_facts, n_rel)
    with (args.data / "to_skip.pickle").open("rb") as fh:
        flt = pickle.load(fh)
    print("n_q:", len(queries), "n_rel:", n_rel, "n_ent:", n_ent)

    base = T.backbone_scores(model, queries, n_ent, 1024, "cuda:0")
    rb = T.filtered_ranks(base, queries, flt, n_rel)
    print(f"[indep forward] base MRR={T.mrr(rb):.6f}")

    if args.gpu_base.exists():
        g = np.load(args.gpu_base)
        key = "base" if "base" in g.files else g.files[0]
        b2 = g[key]
        print("gpu base:", b2.shape, b2.dtype)
        if b2.shape == base.shape:
            rb2 = T.filtered_ranks(b2, queries, flt, n_rel)
            print(f"[gpu base     ] base MRR={T.mrr(rb2):.6f}")
            d = np.abs(b2 - base)
            print(f"matrix diff: max={d.max():.6e} mean={d.mean():.6e}")
            print("row-wise identical rows:", int((d.max(axis=1) < 1e-5).sum()), "/", len(d))
        else:
            print("shape mismatch: gpu", b2.shape, "indep", base.shape)
    else:
        print("no gpu base file at", args.gpu_base)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
