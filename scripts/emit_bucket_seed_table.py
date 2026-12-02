"""Extract per-seed joint picks (k, tau, g1, g2) used for the bucket tables.

Reads results/local/clean/<ds>_<bb>[_s1|_s2]_valid.json -> picks.both, which is
the VALID-1-selected joint configuration for that seed. Emits a shell-ready
table so the remote bucket script needs no JSON parsing.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "results" / "local" / "clean"

COMBOS = [
    ("ICEWS14", "TeRDy", "TeRDy", 6000, 1),
    ("ICEWS14", "TCompoundE", "TCompoundE", 2000, 1),
    ("ICEWS05-15", "TeRDy", "TeRDy", 8000, 1),
    ("ICEWS05-15", "TCompoundE", "TCompoundE", 2000, 1),
    ("GDELT", "TeRDy", "TeRDy", 6000, 16),
    ("GDELT", "TCompoundE", "TCompoundE", 2000, 16),
]
SEEDS = [("_s1", "s1"), ("_s2", "s2")]


def main() -> None:
    lines = []
    for ds, bb, model, rank, stride in COMBOS:
        for suf, tag in SEEDS:
            p = CLEAN / f"{ds}_{bb}{suf}_valid.json"
            if not p.exists():
                print(f"[warn] missing {p.name}")
                continue
            js = json.loads(p.read_text(encoding="utf-8"))
            pk = js["picks"]["both"]
            lines.append(
                f"{ds}|{bb}|{tag}|{model}|{rank}|{pk['k']}|{pk['tau']:g}|"
                f"{pk['g1']:g}|{pk['g2']:g}|{stride}"
            )
    out = ROOT / "work" / "bucket_seed_table.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for ln in lines:
        print(ln)
    print(f"\n[out] {out}  ({len(lines)} rows)")


if __name__ == "__main__":
    main()