"""Rebuild the CP-coverage bucket table for every combo and seed, with no GPU.

Why this can be done offline: the coverage bucket is defined purely by how many
candidate objects carry TRAIN history for the query's (subject, relation, time)
-- `n_cp_hist` in `bucket_ranks.py` is `(pri > 0).sum(axis=1)` and `pri` comes
from `raw_prior`, which only reads TRAIN and the query. The model never enters.
What the model *does* contribute is the per-arm rank of each query, and those
are already dumped in `results/local/clean/<ds>_<bb>[_s1|_s2]_test_ranks.npz`.

So: n_hist from TRAIN + ranks from the dump = the coverage table for any seed.
(The CP-DR agreement buckets are different: `dr_top` is the top-1 near
neighbour, which needs the neighbour cache. Those still need a rescan.)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "code/knn")
import tkg_knn as T  # noqa: E402
from cache_scores import build_history, raw_prior  # noqa: E402

ARMS = ("base", "cp", "dr", "both")
COMBOS = (
    ("ICEWS14", "TeRDy", "TeRDy"),
    ("ICEWS14", "TCompoundE", "TCompoundE"),
    ("ICEWS05-15", "TeRDy", "TeRDy"),
    ("ICEWS05-15", "TCompoundE", "TCompoundE"),
    ("GDELT", "TeRDy", "TeRDy"),
    ("GDELT", "TCompoundE", "TCompoundE"),
)
SUFFIX = ("", "_s1", "_s2")


def mrr(r: np.ndarray) -> float:
    return float((1.0 / r).mean()) if len(r) else float("nan")


def main() -> None:
    out: dict = {}
    for ds, bb, _ in COMBOS:
        data = Path("data") / ds
        train = T.read_split(data, "train")
        n_ent, n_rel, _ = T.infer_sizes(train)
        hist = build_history(train)
        facts = T.read_split(data, "test")
        q = T.make_queries(facts, n_rel)
        pri = raw_prior(
            q[:, 0].astype(np.int64), q[:, 1].astype(np.int64),
            q[:, 3].astype(np.int64), hist, n_rel, n_ent, 30.0, 64.0,
        )
        nh = (pri > 0).sum(axis=1)

        per_seed = []
        for suf in SUFFIX:
            p = Path("results/local/clean") / f"{ds}_{bb}{suf}_test_ranks.npz"
            if not p.exists():
                continue
            z = np.load(p)
            arms = {k[6:].split("|")[0]: z[k] for k in z if k.startswith("rank::")}
            arms["base"] = z["base"]  # the backbone arm is dumped under its own key
            # The dumps are [rhs block][lhs block]; a stride-s subsample is taken
            # inside each block (ceil(n_facts/s) rows per direction), so slicing
            # the concatenated array would mix directions. Split first.
            stride = int(z["q_stride"])
            half = len(nh) // 2
            nh_s = np.concatenate([nh[:half][::stride], nh[half:][::stride]]) if stride > 1 else nh
            if len(nh_s) != len(arms["both"]):
                print(f"[warn] {ds}/{bb}{suf}: n_hist {len(nh_s)} vs ranks {len(arms['both'])}")
                continue
            rec = {"seed": suf.lstrip("_") or "s0", "n_q": int(len(nh_s)), "buckets": {}}
            for name, mask in (
                ("no_history", nh_s == 0),
                ("few_1_9", (nh_s >= 1) & (nh_s <= 9)),
                ("many_10plus", nh_s >= 10),
            ):
                if not mask.any():
                    continue
                b = {"n": int(mask.sum())}
                for a in ARMS:
                    b[a] = round(mrr(arms[a][mask]), 6)
                b["both_minus_dr"] = round(b["both"] - b["dr"], 6)
                rec["buckets"][name] = b
            per_seed.append(rec)
        out[f"{ds}/{bb}"] = per_seed

    Path("work/v8_coverage.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    for combo, seeds in out.items():
        print(f"== {combo}  ({len(seeds)} seed)")
        for s in seeds:
            parts = " | ".join(
                f"{k}: n={v['n']} both={v['both']:.4f} d_dr={v['both_minus_dr']:+.4f}"
                for k, v in s["buckets"].items()
            )
            print(f"   {s['seed']:3s} {parts}")
    print("\n[out] work/v8_coverage.json")


if __name__ == "__main__":
    main()
