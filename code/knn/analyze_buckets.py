#!/usr/bin/env python3
"""Items 5 and 6 offline: CP-coverage / CP-DR-agreement buckets and paired CIs.

Input is what `bucket_ranks.py` wrote: per-query filtered ranks for four arms
(backbone, +CP, +DR, +CP+DR) plus the CP support size and each channel's top-1.

Bucketing uses TRAIN history (support size) and model output (top-1 agreement)
only -- never TEST correctness -- so the buckets cannot be tuned to flatter DSR.

The bootstrap resamples *facts*, not query rows: the rank array is
[rhs block][lhs block] over the same fact list, so fact i owns rows i and
i + n_facts.  Resampling facts keeps a fact's two directions together, which is
what the plan asks for.  Seed-level std is a separate, stronger check and is not
computed here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ARMS = ("base", "cp", "dr", "both")


def mrr(r):
    return float((1.0 / r).mean())


def paired_delta(r_a, r_b, idx):
    """mean(1/rank_a - 1/rank_b) over the selected rows."""
    return float((1.0 / r_a[idx] - 1.0 / r_b[idx]).mean())


def bootstrap_facts(ra, rb, n_facts, n_boot=5000, seed=0):
    """Paired bootstrap over facts; ra/rb are [2n] rank vectors (rhs then lhs)."""
    d = 1.0 / ra - 1.0 / rb
    d = 0.5 * (d[:n_facts] + d[n_facts:])      # one value per fact (twin average)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_facts, size=(n_boot, n_facts))
    boot = d[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"delta": float(d.mean()), "se": float(boot.std(ddof=1)),
            "ci95": [float(lo), float(hi)],
            "p_le_0": float((boot <= 0).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--tags", default="")
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    tags = ([t.strip() for t in args.tags.split(",") if t.strip()]
            if args.tags else
            sorted(p.name[:-10] for p in args.dir.glob("*_ranks.npz")))
    report = {}
    for tag in tags:
        f = args.dir / f"{tag}_ranks.npz"
        m = args.dir / f"{tag}_meta.json"
        if not f.exists():
            print(f"[skip] {tag}")
            continue
        d = np.load(f)
        ranks, n_hist = d["ranks"], d["n_cp_hist"]
        cp_top, dr_top, n_facts = d["cp_top"], d["dr_top"], int(d["n_facts"])
        meta = json.loads(m.read_text()) if m.exists() else {}

        rec = {"meta": meta, "arms": {a: mrr(ranks[i]) for i, a in enumerate(ARMS)}}

        # ---- item 5a: CP evidence coverage -------------------------------
        cov = {}
        for name, mask in (("no_history", n_hist == 0),
                           ("few_1_9", (n_hist >= 1) & (n_hist <= 9)),
                           ("many_10plus", n_hist >= 10)):
            if not mask.any():
                continue
            cov[name] = {"n": int(mask.sum()),
                         **{a: mrr(ranks[i][mask]) for i, a in enumerate(ARMS)}}
            cov[name]["both_minus_dr"] = cov[name]["both"] - cov[name]["dr"]
            cov[name]["both_minus_cp"] = cov[name]["both"] - cov[name]["cp"]
        rec["cp_coverage"] = cov

        # ---- item 5b: CP vs DR agreement ---------------------------------
        agree = {}
        masks = (("cp_empty", n_hist == 0),
                 ("agree", (n_hist > 0) & (cp_top == dr_top)),
                 ("conflict", (n_hist > 0) & (cp_top != dr_top)))
        for name, mask in masks:
            if not mask.any():
                continue
            agree[name] = {"n": int(mask.sum()),
                           **{a: mrr(ranks[i][mask]) for i, a in enumerate(ARMS)}}
            agree[name]["both_minus_dr"] = agree[name]["both"] - agree[name]["dr"]
            agree[name]["both_minus_best_single"] = (
                agree[name]["both"] - max(agree[name]["cp"], agree[name]["dr"]))
        rec["cp_dr_agreement"] = agree

        # ---- item 6: paired bootstrap over facts -------------------------
        rec["bootstrap"] = {
            "both_vs_dr": bootstrap_facts(ranks[3], ranks[2], n_facts, args.boot),
            "both_vs_cp": bootstrap_facts(ranks[3], ranks[1], n_facts, args.boot),
            "dr_vs_base": bootstrap_facts(ranks[2], ranks[0], n_facts, args.boot),
            "cp_vs_base": bootstrap_facts(ranks[1], ranks[0], n_facts, args.boot),
        }
        report[tag] = rec
        b = rec["bootstrap"]
        print(f"[{tag}] base={rec['arms']['base']:.4f} cp={rec['arms']['cp']:.4f} "
              f"dr={rec['arms']['dr']:.4f} both={rec['arms']['both']:.4f} | "
              f"both-dr {b['both_vs_dr']['delta']:+.4f} "
              f"CI[{b['both_vs_dr']['ci95'][0]:+.4f},{b['both_vs_dr']['ci95'][1]:+.4f}] | "
              f"both-cp {b['both_vs_cp']['delta']:+.4f} "
              f"CI[{b['both_vs_cp']['ci95'][0]:+.4f},{b['both_vs_cp']['ci95'][1]:+.4f}]",
              flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[out] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
