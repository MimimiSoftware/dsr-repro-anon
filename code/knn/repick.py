"""Re-derive the VALID picks from saved clean_eval JSONs under an explicit,
documented tie-break rule, and report whether the stored picks change.

The rule (fixed before looking at TEST):
    (1) highest VALID-1 MRR;
    (2) on ties, smaller g1 + g2;
    (3) then smaller k;
    (4) then smaller tau.

`clean_eval.py` used `max(rows, key=v1)`, which resolves ties by candidate
enumeration order.  This script checks that the two agree on the data we
actually produced, so the manuscript can state the rule without lying.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def key(row: dict):
    return (-round(row["v1"], 12), round(row["g1"] + row["g2"], 12),
            int(row["k"]), float(row["tau"]))


def repick(obj: dict) -> dict:
    out = {}
    for arm, rows in obj["arms"].items():
        best = sorted(rows, key=key)[0]
        out[arm] = {k: best[k] for k in ("k", "tau", "g1", "g2", "v1", "all")}
    return out


def same(a: dict, b: dict) -> bool:
    return (int(a["k"]) == int(b["k"]) and abs(a["tau"] - b["tau"]) < 1e-12
            and abs(a["g1"] - b["g1"]) < 1e-12
            and abs(a["g2"] - b["g2"]) < 1e-12)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    report = {"files": [], "arms_checked": 0, "arms_changed": 0}
    for p in sorted(args.dir.glob("*_valid.json")):
        obj = json.loads(p.read_text(encoding="utf-8"))
        if "arms" not in obj or "picks" not in obj:
            continue
        new = repick(obj)
        changed = [a for a in new if not same(new[a], obj["picks"][a])]
        report["files"].append({
            "file": p.name,
            "n_cells": sum(len(v) for v in obj["arms"].values()),
            "arms": list(new),
            "changed": changed,
            "picks": {a: {"k": new[a]["k"], "tau": new[a]["tau"],
                          "g1": new[a]["g1"], "g2": new[a]["g2"],
                          "v1": new[a]["v1"]} for a in new},
        })
        report["arms_checked"] += len(new)
        report["arms_changed"] += len(changed)
        tag = "SAME" if not changed else f"CHANGED {','.join(changed)}"
        print(f"[{p.stem}] {tag}")

    print(f"\narms_checked {report['arms_checked']} / changed "
          f"{report['arms_changed']}")
    if args.out:
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                            encoding="utf-8")
        print(f"[out] {args.out}")
    return 0 if report["arms_changed"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
