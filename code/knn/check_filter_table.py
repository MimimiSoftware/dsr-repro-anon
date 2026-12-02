#!/usr/bin/env python3
"""Does the kNN delta survive the *official* filter table?

The kNN experiments use the repository's production `to_skip.pickle` table, which
is built from train+valid+test answers.  The official TeRDy protocol filters with
train+valid only when evaluating VALID.  The two tables give the backbone
0.6571 vs 0.6541, so the natural question is whether the (tiny) fused delta is an
artefact of the looser table.

Also reports each configuration under BOTH tables side by side.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tkg_knn as T  # noqa: E402
from dense_knn_retune import vote  # noqa: E402


def split_v1(facts, seed=0):
    n = len(facts)
    v1 = np.zeros(n, dtype=bool)
    pick = np.random.default_rng(seed).permutation(n)[: n // 2]
    v1[pick] = True
    return np.concatenate([v1, v1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--runtime", type=Path, required=True)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--nb", type=Path, default=None, help="top-m neighbour dump")
    ap.add_argument("--configs", default="64:0.1:0.1,256:0.05:0.2",
                    help="k:tau:lam triples, scored from --nb")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    sys.path.insert(0, str(args.runtime))
    import common  # noqa: E402

    train = T.read_split(args.data, "train")
    facts = T.read_split(args.data, "valid")
    n_ent, n_rel, _ = T.infer_sizes(train)
    with (args.data / "to_skip.pickle").open("rb") as fh:
        prod = pickle.load(fh)
    official = common.filters([train, facts], n_rel)
    queries = T.make_queries(facts, n_rel)
    v1 = split_v1(facts)
    base = np.load(args.base)["scores"]
    nb = np.load(args.nb) if args.nb else None

    def rep(scores, table):
        rk = T.filtered_ranks(scores, queries, table, n_rel)
        return {"all": T.mrr(rk), "v1": T.mrr(rk[v1]), "v2": T.mrr(rk[~v1])}

    out = {"dataset": args.data.name, "base": {}, "configs": []}
    print(f"== {args.data.name}")
    for name, table in (("to_skip", prod), ("official", official)):
        out["base"][name] = rep(base, table)
    for name in ("to_skip", "official"):
        b = out["base"][name]
        print(f"  base[{name:<8}] all={b['all']:.6f} v1={b['v1']:.6f} "
              f"v2={b['v2']:.6f}")

    for spec in args.configs.split(","):
        k, tau, lam = (float(x) for x in spec.split(":"))
        k = int(k)
        if nb is None:
            continue
        p = vote(nb["sim"], nb["val"], k, tau, n_ent)
        rec = {"k": k, "tau": tau, "lam": lam}
        for name, table in (("to_skip", prod), ("official", official)):
            ev = rep(p, table)
            fu = rep(T.fuse(base, p, lam), table)
            rec[name] = {"ev": ev, "fused": fu,
                         "delta_v1": fu["v1"] - out["base"][name]["v1"],
                         "delta_v2": fu["v2"] - out["base"][name]["v2"]}
            print(f"  k={k} tau={tau} lam={lam} [{name:<8}] "
                  f"ev={ev['all']:.4f} all={fu['all']:.6f} "
                  f"dV1={rec[name]['delta_v1']:+.6f} "
                  f"dV2={rec[name]['delta_v2']:+.6f}")
        out["configs"].append(rec)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2),
                        encoding="utf-8")


if __name__ == "__main__":
    main()