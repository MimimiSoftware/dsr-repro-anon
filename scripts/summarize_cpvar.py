#!/usr/bin/env python3
"""Summarise the CP kernel / relation-bonus ablation (results/local/cpvar).

For each variant: pick g1 on VALID-1 (v1) and report the frozen TEST value,
so the table answers "how much of CP comes from the time kernel and the
relation bonus versus a plain repeat count" without TEST peeking.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(os.environ.get("DSR_ROOT", Path(__file__).resolve().parents[1]))
LOCAL = ROOT / "results" / "local" / "cpvar"
SEEDS = ("0", "1", "2")
VARIANTS = ["cp_flat", "cp_flat_beta", "cp_tau30_beta0", "cp_tau90_beta64",
            "cp_tau30_beta64", "cp_tau10_beta64", "cp_tau3_beta64",
            "cp_tau30_beta8"]


def load(seed: str, split: str) -> dict:
    p = LOCAL / f"cpvar_s{seed}_{split}.json"
    return json.loads(p.read_text(encoding="utf-8"))


def pick(rec: dict, name: str) -> dict:
    for v in rec["variants"]:
        if v["name"] == name:
            return v
    raise KeyError(name)


def main() -> int:
    test_rows: dict[str, list[float]] = {v: [] for v in VARIANTS}
    valid_rows: dict[str, list[float]] = {v: [] for v in VARIANTS}
    base_valid, base_test = [], []

    for s in SEEDS:
        vrec, trec = load(s, "valid"), load(s, "test")
        base_valid.append(vrec["base"]["all"])
        base_test.append(trec["base"]["all"])
        for name in VARIANTS:
            pv = pick(vrec, name)["picked"]
            g1 = pv["g1"]
            # frozen TEST score at the VALID-1 pick
            tv = [r for r in pick(trec, name)["grid"] if abs(r["g1"] - g1) < 1e-12]
            assert len(tv) == 1, (s, name, g1)
            valid_rows[name].append(pv["all"])
            test_rows[name].append(tv[0]["all"])

    def mean(xs):
        return sum(xs) / len(xs)

    def std(xs):
        m = mean(xs)
        return (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5

    bv, bt = mean(base_valid), mean(base_test)
    print(f"base VALID {bv:.6f} TEST {bt:.6f}")
    print(f"{'variant':18s} {'VALID':>9s} {'TEST':>9s} {'dTEST':>9s} {'sd':>8s}")
    out = {"base": {"valid": bv, "test": bt}, "variants": []}
    for name in VARIANTS:
        mv, mt = mean(valid_rows[name]), mean(test_rows[name])
        row = {"name": name,
               "valid": mv, "test": mt, "dtest": mt - bt,
               "test_sd": std(test_rows[name]),
               "per_seed_test": test_rows[name]}
        out["variants"].append(row)
        print(f"{name:18s} {mv:9.6f} {mt:9.6f} {mt - bt:+9.6f} {row['test_sd']:8.6f}")

    dest = ROOT / "results" / "local" / "cpvar_summary.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[out] {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
