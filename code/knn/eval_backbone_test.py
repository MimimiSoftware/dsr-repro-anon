#!/usr/bin/env python3
"""TEST evaluation of a frozen TeRDy checkpoint under two filter tables.

Motivation: the kNN experiments hang off `GCP_Unified_Rerun_20261030/runs/
TeRDy_ICEWS14_seed0`, a frozen checkpoint that was selected on VALID and never
evaluated on TEST.  The project's standard-protocol baseline (0.6472194) is a
*different* training run, so to compare the two families at all we need this
checkpoint's TEST number, under both

  * to_skip  — the repository's production table (train+valid+test answers)
  * official — train+test only, i.e. what `common.filters` builds for TEST

Both are reported bidirectional (queries + reverse queries), filtered MRR with
H@1/3/10.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--runtime", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--src", type=Path, required=True,
                    help="dir holding tkg_knn.py")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    sys.path.insert(0, str(args.src))
    import tkg_knn as T  # noqa: E402
    import torch  # noqa: E402
    sys.path.insert(0, str(args.runtime))
    from models import TCompoundE, TeRDy, build_backbone  # noqa: E402
    import common  # noqa: E402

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
    n_ent, n_rel, _ = T.infer_sizes(train)
    queries = T.make_queries(facts, n_rel)
    n_q = len(queries)
    print(f"[cfg] {args.split} rows={len(facts)} queries={n_q} "
          f"n_ent={n_ent} n_rel={n_rel}", flush=True)

    t0 = time.perf_counter()
    base = np.empty((n_q, n_ent), dtype=np.float32)
    with torch.no_grad():
        rhs = model.get_rhs(0, n_ent)
        for s in range(0, n_q, 1024):
            q = torch.as_tensor(queries[s:s + 1024], dtype=torch.long)
            base[s:s + 1024] = (model.get_queries(q) @ rhs).numpy()
    print(f"[scores] {base.shape} ({time.perf_counter()-t0:.1f}s)", flush=True)

    with (args.data / "to_skip.pickle").open("rb") as fh:
        prod = pickle.load(fh)
    tables = {"to_skip": prod,
              "official": common.filters([train, facts], n_rel)}

    out = {"dataset": args.data.name, "split": args.split,
           "run": str(args.run), "n_queries": int(n_q), "tables": {}}
    for name, flt in tables.items():
        rk = T.filtered_ranks(base, queries, flt, n_rel)
        m = T.mrr(rk)
        out["tables"][name] = {
            "mrr": m,
            "h1": float((rk <= 1).mean()),
            "h3": float((rk <= 3).mean()),
            "h10": float((rk <= 10).mean()),
        }
        t = out["tables"][name]
        print(f"  [{name:<8}] MRR={t['mrr']:.6f} H@1={t['h1']:.4f} "
              f"H@3={t['h3']:.4f} H@10={t['h10']:.4f}", flush=True)

    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(f"[out] {args.out}", flush=True)


if __name__ == "__main__":
    main()