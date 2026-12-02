#!/usr/bin/env python3
"""Paired bootstrap for the kNN fusion gain, straight from a ranks dump.

`dump_*_ranks.npz` holds the filtered rank of the gold answer for every query
(rhs block then lhs block).  delta_i = 1/r_fused_i - 1/r_base_i is paired, so
the only question worth asking is whether the mean of that column is
distinguishable from zero.  Reports the full-set mean, a 10k bootstrap CI, the
per-direction split, and the V1/V2 halves (V1 is where lambda was chosen).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def boot(x, n_boot, rng):
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    return np.mean(x[idx], axis=1)


def summarise(name, d):
    m = float(np.mean(d))
    se = float(np.std(d, ddof=1) / np.sqrt(len(d)))
    return {"slice": name, "n": int(len(d)), "delta": m, "se": se,
            "z": m / se if se else 0.0,
            "frac_improved": float(np.mean(d > 0)),
            "frac_worse": float(np.mean(d < 0))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ranks", type=Path, nargs="+", required=True)
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    rng = np.random.default_rng(2026)
    report = []
    for path in args.ranks:
        d = np.load(path)
        base, fused = d["base"].astype(np.float64), d["fused"].astype(np.float64)
        diff = 1.0 / fused - 1.0 / base
        n = len(diff)
        half = n // 2
        v1 = d["v1"] if "v1" in d.files else np.arange(n) % 2 == 0
        for name, x in (("all", diff), ("rhs", diff[:half]), ("lhs", diff[half:]),
                        ("v1", diff[v1]), ("v2", diff[~v1])):
            if len(x) < 2:
                continue
            row = summarise(name, x)
            bs = boot(x, args.n_boot, rng)
            row["ci_lo"] = float(np.percentile(bs, 2.5))
            row["ci_hi"] = float(np.percentile(bs, 97.5))
            row["p_neg"] = float(np.mean(bs <= 0.0))
            report.append({"file": path.name, "k": int(d["k"]),
                           "tau": float(d["tau"]), "lam": float(d["lam"]),
                           **row})
            print(f"{path.name:34s} {name:4s} n={row['n']:6d} "
                  f"Δ={row['delta']:+.6f} se={row['se']:.6f} "
                  f"CI=[{row['ci_lo']:+.6f},{row['ci_hi']:+.6f}] "
                  f"P(Δ≤0)={row['p_neg']:.3f}")
        print()
    if args.out:
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                            encoding="utf-8")
        print(f"[out] {args.out}")


if __name__ == "__main__":
    main()