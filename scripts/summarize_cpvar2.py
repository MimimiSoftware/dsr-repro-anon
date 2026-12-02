#!/usr/bin/env python3
"""Summarise the second CP kernel pass (results/local/cpvar2): tau turning point
and a wider relation bonus. g1 is picked on VALID-1 and frozen on TEST."""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(os.environ.get("DSR_ROOT", Path(__file__).resolve().parents[1]))
SEEDS = ("0", "1", "2")
VARIANTS = ["cp_tau1_beta64", "cp_tau2_beta64", "cp_tau3_beta64",
            "cp_tau5_beta64", "cp_tau3_beta16", "cp_tau3_beta256"]


def load(d: str, seed: str, split: str) -> dict:
    return json.loads((ROOT / "results" / "local" / d /
                       f"{d}_s{seed}_{split}.json").read_text(encoding="utf-8"))


def pick(rec: dict, name: str) -> dict:
    for v in rec["variants"]:
        if v["name"] == name:
            return v
    raise KeyError(name)


def mean(xs):
    return sum(xs) / len(xs)


def std(xs):
    m = mean(xs)
    return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5


def main() -> int:
    rows = []
    base_test = mean([load("cpvar2", s, "test")["base"]["all"] for s in SEEDS])
    for name in VARIANTS:
        vals = []
        for s in SEEDS:
            # cp_tau3_beta64 lives in the first pass; the rest in cpvar2
            d = "cpvar" if name == "cp_tau3_beta64" else "cpvar2"
            vrec = load(d, s, "valid")
            trec = load(d, s, "test")
            g1 = pick(vrec, name)["picked"]["g1"]
            hit = [r for r in pick(trec, name)["grid"] if abs(r["g1"] - g1) < 1e-12]
            assert len(hit) == 1, (s, name, g1)
            vals.append(hit[0]["all"])
        rows.append({"name": name, "test": mean(vals), "dtest": mean(vals) - base_test,
                     "sd": std(vals), "per_seed": vals})

    print(f"base TEST {base_test:.6f}")
    for r in rows:
        print(f"{r['name']:18s} {r['test']:.6f} {r['dtest']:+.6f} sd={r['sd']:.6f}")

    out = ROOT / "results" / "local" / "cpvar2_summary.json"
    out.write_text(json.dumps({"base_test": base_test, "variants": rows}, indent=2),
                   encoding="utf-8")
    print(f"[out] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
