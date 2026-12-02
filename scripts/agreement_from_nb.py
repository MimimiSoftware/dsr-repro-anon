"""Rebuild the CP-vs-DR agreement bucket table without re-running the model.

Same argument as `coverage_from_dumps.py`: the bucket masks use only
  * `n_cp_hist` -- TRAIN history, model-free;
  * `cp_top`    -- argmax of the CP prior, model-free;
  * `dr_top`    -- the top-1 near-neighbour entity, which is `val[:, 0]` of the
                  neighbour cache.
and the per-arm *ranks* are already dumped in `results/local/clean/`.

So the only missing ingredient per (combo, seed) is the neighbour cache. This
script takes it from wherever it is (`--nb`), reads the dump for the ranks, and
prints the three agreement buckets.

Usage:
  python scripts/agreement_from_nb.py --ds ICEWS14 --bb TeRDy --suffix _s1 \
      --nb work/loc_ICEWS14_TeRDy_s1_test_nb.npz --out work/agr_ICEWS14_TeRDy_s1.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "code/knn")
import tkg_knn as T  # noqa: E402
from cache_scores import build_history, raw_prior  # noqa: E402


def mrr(r: np.ndarray) -> float:
    return float((1.0 / r).mean()) if len(r) else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True)
    ap.add_argument("--bb", required=True)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--nb", required=True)
    ap.add_argument("--cp_tau", type=float, default=30.0)
    ap.add_argument("--cp_beta", type=float, default=64.0)
    ap.add_argument("--dump", default=None,
                    help="rank dump; default results/local/clean/<ds>_<bb><suffix>_test_ranks.npz")
    ap.add_argument("--combo", default=None,
                    help="combo label; default <ds>/<bb>")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    data = Path("data") / a.ds
    train = T.read_split(data, "train")
    n_ent, n_rel, _ = T.infer_sizes(train)
    hist = build_history(train)
    facts = T.read_split(data, "test")

    dump = (Path(a.dump) if a.dump else
            Path("results/local/clean") / f"{a.ds}_{a.bb}{a.suffix}_test_ranks.npz")
    z = np.load(dump)
    stride = int(z["q_stride"])
    arms = {k[6:].split("|")[0]: z[k] for k in z if k.startswith("rank::")}
    n_dump = len(arms["both"])

    q = T.make_queries(facts, n_rel)
    if stride > 1:  # dumps subsample inside each direction block
        half = len(q) // 2
        keep = np.concatenate([
            np.arange(0, half, stride), half + np.arange(0, half, stride)
        ])
        q = q[keep]
    assert len(q) == n_dump, f"{len(q)} vs {n_dump}"

    pri = raw_prior(q[:, 0].astype(np.int64), q[:, 1].astype(np.int64),
                    q[:, 3].astype(np.int64), hist, n_rel, n_ent,
                    a.cp_tau, a.cp_beta)
    n_hist = (pri > 0).sum(axis=1)
    cp_top = pri.argmax(axis=1)

    nb = np.load(a.nb)
    sim, val = nb["sim"], nb["val"]
    if len(sim) != n_dump:  # nb built on the full query list
        order = np.argsort(-sim, axis=1)
        val = val[np.arange(len(val))[:, None], order][:, :1]
        val = val[keep] if stride > 1 else val
    else:
        order = np.argsort(-sim, axis=1)
        val = val[np.arange(len(val))[:, None], order][:, :1]
    dr_top = val[:, 0].astype(np.int64)
    del nb, sim

    out = {"combo": a.combo or f"{a.ds}/{a.bb}", "seed": a.suffix.lstrip("_") or "s0",
           "n_q": int(n_dump), "buckets": {}}
    for name, mask in (("cp_empty", n_hist == 0),
                       ("agree", (n_hist > 0) & (cp_top == dr_top)),
                       ("conflict", (n_hist > 0) & (cp_top != dr_top))):
        if not mask.any():
            continue
        b = {"n": int(mask.sum())}
        for x in ("cp", "dr", "both"):
            b[x] = round(mrr(arms[x][mask]), 6)
        b["both_minus_dr"] = round(b["both"] - b["dr"], 6)
        b["share"] = round(float(mask.mean()), 4)
        out["buckets"][name] = b

    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"== {out['combo']} {out['seed']} n_q={n_dump}")
    for k, v in out["buckets"].items():
        print(f"   {k:9s} n={v['n']:6d} share={v['share']:.3f} "
              f"cp={v['cp']:.4f} dr={v['dr']:.4f} both={v['both']:.4f} d_dr={v['both_minus_dr']:+.4f}")


if __name__ == "__main__":
    main()