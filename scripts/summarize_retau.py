#!/usr/bin/env python3
"""Compare P0 (tau_CP=30, untuned) with the re-run at tau_CP=3 (the width the
kernel ablation actually picked). Both use the same protocol: g picked on
VALID-1, TEST frozen, CP-off control at the joint (k, tau_DR, g_DR)."""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(os.environ.get("DSR_ROOT", Path(__file__).resolve().parents[1]))
L = ROOT / "results" / "local"
SEEDS = ("0", "1", "2")


def j(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def mean(xs):
    return sum(xs) / len(xs)


def sd(xs):
    m = mean(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5


def hk(ranks_path: Path, arm_prefix: str) -> dict:
    import numpy as np
    z = np.load(ranks_path)
    key = [k for k in z.files if k.startswith(f"rank::{arm_prefix}|")]
    assert len(key) == 1, (ranks_path.name, arm_prefix, z.files)
    r = z[key[0]].astype("float64")
    return {"mrr": float((1.0 / r).mean()),
            "h1": float((r <= 1).mean()),
            "h3": float((r <= 3).mean()),
            "h10": float((r <= 10).mean())}


def main() -> int:
    out = {"p0": [], "retau": []}
    print(f"{'seed':>4} {'variant':>8} {'VALID both':>11} {'TEST both':>10} "
          f"{'TEST cpoff':>11} {'CP margin':>10} {'pick (k,tau,g1,g2)':>24}")
    for s in SEEDS:
        p0v, p0t = j(L / ("gpub_s%s_valid.json" % s)), j(L / ("gpub_s%s_test.json" % s))
        p0o = j(L / ("gpub_s%s_cpoff_test.json" % s))
        if "dr" not in p0o["picks"]:
            p0o = j(L / ("gpub_s%s_cpoff_joint.json" % s))
        p0both = p0t["picks"]["both"]["all"]
        p0off = p0o["picks"]["dr"]["all"]
        p0p = p0v["picks"]["both"]
        print(f"{s:>4} {'tau30':>8} {p0p['all']:11.6f} {p0both:10.6f} "
              f"{p0off:11.6f} {p0both - p0off:+10.6f} "
              f"{p0p['k']},{p0p['tau']},{p0p['g1']},{p0p['g2']:>19}")
        rv, rt = j(L / "retau" / f"retau_s{s}_valid.json"), j(L / "retau" / f"retau_s{s}_test.json")
        ro = j(L / "retau" / f"retau_s{s}_cpoff.json")
        rboth = rt["picks"]["both"]["all"]
        roff = ro["picks"]["dr"]["all"]
        rp = rv["picks"]["both"]
        print(f"{s:>4} {'tau3':>8} {rp['all']:11.6f} {rboth:10.6f} "
              f"{roff:11.6f} {rboth - roff:+10.6f} "
              f"{rp['k']},{rp['tau']},{rp['g1']},{rp['g2']:>19}")
        out["p0"].append({"seed": s, "valid": p0p["all"], "test": p0both,
                          "cpoff": p0off, "margin": p0both - p0off,
                          "pick": p0p, "base_valid": p0v["base"]["all"],
                          "base_test": p0t["base"]["all"]})
        out["retau"].append({"seed": s, "valid": rp["all"], "test": rboth,
                             "cpoff": roff, "margin": rboth - roff,
                             "pick": rp, "base_valid": rv["base"]["all"],
                             "base_test": rt["base"]["all"]})

    for k in ("p0", "retau"):
        t = [r["test"] for r in out[k]]
        m = [r["margin"] for r in out[k]]
        print(f"[{k}] TEST mean {mean(t):.6f} sd {sd(t):.6f} | "
              f"CP margin mean {mean(m):+.6f} sd {sd(m):.6f}")

    print("\nH@k (TEST, both arm):")
    for s in SEEDS:
        h_p0 = hk(L / ("gpub_s%s_test_ranks.npz" % s), "both")
        h_rt = hk(L / "retau" / f"retau_s{s}_test_ranks.npz", "both")
        out.setdefault("hk", []).append({"seed": s, "p0": h_p0, "retau": h_rt})
        print(f"  seed {s}: tau30 {h_p0['mrr']:.6f} "
              f"({h_p0['h1']:.4f}/{h_p0['h3']:.4f}/{h_p0['h10']:.4f}) | "
              f"tau3 {h_rt['mrr']:.6f} "
              f"({h_rt['h1']:.4f}/{h_rt['h3']:.4f}/{h_rt['h10']:.4f})")

    dest = L / "retau_summary.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[out] {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())




