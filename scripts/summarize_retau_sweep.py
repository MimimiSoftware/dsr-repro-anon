#!/usr/bin/env python3
"""CP kernel width sweep on the dual-source model (public GDELT, 3 seeds).

tau_CP = 30 (P0 default), 3, 2, 1. Same protocol throughout: g picked on
VALID-1 only, TEST frozen, and a CP-off control evaluated at the joint
(k, tau_DR, g_DR) of each seed so the CP margin is paired.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("DSR_ROOT", Path(__file__).resolve().parents[1]))
L = ROOT / "results" / "local"
SEEDS = ("0", "1", "2")

# tau -> (valid, test, cpoff) relative paths
SOURCES = {
    30: ("gpub_s{s}_valid.json", "gpub_s{s}_test.json", "gpub_s{s}_cpoff_test.json"),
    3: ("retau/retau_s{s}_valid.json", "retau/retau_s{s}_test.json",
        "retau/retau_s{s}_cpoff.json"),
    2: ("retau_t2/retau_t2_s{s}_valid.json", "retau_t2/retau_t2_s{s}_test.json",
        "retau_t2/retau_t2_s{s}_cpoff.json"),
    1: ("retau_t1/retau_t1_s{s}_valid.json", "retau_t1/retau_t1_s{s}_test.json",
        "retau_t1/retau_t1_s{s}_cpoff.json"),
}
RANKS = {
    30: "gpub_s{s}_test_ranks.npz",
    3: "retau/retau_s{s}_test_ranks.npz",
    2: "retau_t2/retau_t2_s{s}_test_ranks.npz",
    1: "retau_t1/retau_t1_s{s}_test_ranks.npz",
}
# seed-0 CP-off at tau=30 was rebuilt later (the earlier file used g_DR=40)
CPOFF_OVERRIDE = {30: {"0": "gpub_s0_cpoff_joint.json"}}


def j(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def mean(xs):
    return sum(xs) / len(xs)


def sd(xs):
    m = mean(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5


def cpoff(rec: dict) -> float:
    picks = rec["picks"]
    if "dr" in picks:
        return picks["dr"]["all"]
    raise KeyError("no dr arm in this CP-off file")


def hk(path: Path) -> dict:
    z = np.load(path)
    keys = [k for k in z.files if k.startswith("rank::both|")]
    assert len(keys) == 1, (path.name, keys)
    r = z[keys[0]].astype("float64")
    return {"mrr": float((1.0 / r).mean()), "h1": float((r <= 1).mean()),
            "h3": float((r <= 3).mean()), "h10": float((r <= 10).mean())}


def main() -> int:
    out = {"base": {}, "taus": []}
    for s in SEEDS:
        out["base"][s] = j(L / f"gpub_s{s}_test.json")["base"]

    print(f"{'tau':>4} {'TEST mean':>10} {'sd':>8} {'margin':>9} {'msd':>8} "
          f"{'H@1':>7} {'H@3':>7} {'H@10':>7}   picks")
    for tau in sorted(SOURCES, reverse=True):
        v_t, t_t, o_t = SOURCES[tau]
        recs, hks, picks = [], [], []
        for s in SEEDS:
            v = j(L / v_t.format(s=s))
            t = j(L / t_t.format(s=s))
            opath = CPOFF_OVERRIDE.get(tau, {}).get(s, o_t.format(s=s))
            o = j(L / opath)
            both = t["picks"]["both"]["all"]
            off = cpoff(o)
            p = v["picks"]["both"]
            recs.append({"seed": s, "valid": p["all"], "test": both,
                         "cpoff": off, "margin": both - off, "pick": p,
                         "cpoff_file": opath})
            hks.append(hk(L / RANKS[tau].format(s=s)))
            picks.append(f"{int(p['k'])}/{p['tau']:g}/{p['g1']:g}/{p['g2']:g}")
        tests = [r["test"] for r in recs]
        marg = [r["margin"] for r in recs]
        row = {"tau_cp": tau, "per_seed": recs,
               "test_mean": mean(tests), "test_sd": sd(tests),
               "margin_mean": mean(marg), "margin_sd": sd(marg),
               "h1": mean([h["h1"] for h in hks]),
               "h3": mean([h["h3"] for h in hks]),
               "h10": mean([h["h10"] for h in hks])}
        out["taus"].append(row)
        print(f"{tau:>4} {row['test_mean']:10.6f} {row['test_sd']:8.6f} "
              f"{row['margin_mean']:+9.6f} {row['margin_sd']:8.6f} "
              f"{row['h1']:7.4f} {row['h3']:7.4f} {row['h10']:7.4f}   "
              f"{' '.join(picks)}")

    print(f"\nbackbone TEST mean "
          f"{mean([out['base'][s]['all'] for s in SEEDS]):.6f}")
    dest = L / "retau_sweep_summary.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[out] {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
