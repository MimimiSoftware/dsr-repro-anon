"""Single-source isolation at a fixed joint retrieval configuration.

Review item 02: the main table compares the full dual-source model against
"the best single source chosen on VALID-1".  That difference mixes two
changes -- dropping CP *and* switching K/tau/g_DR to whatever the single
arm preferred.  This script reports the cleanly isolated quantity: keep the
jointly selected (K, tau, g_DR) and only switch CP off (g_CP = 0).

Sources (read-only, both already in the repository):
  * results/local/clean/<combo>_valid.json   -- VALID-1 / VALID-2 arms
  * results/local/ablation6b/<combo>_test.json -- TEST re-evaluation of the
    picked joint cell and its two edges (g1=0 and g2=0)

Note that ablation6b re-evaluated an older GDELT grid, so its joint cell for
the two GDELT rows is *not* the locked configuration of the main table; for
those two rows only the VALID numbers are reported here.

Usage:
    python isolation.py --out results/local/review/isolation.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

COMBOS = [
    ("ICEWS14", "TeRDy"),
    ("ICEWS14", "TCompoundE"),
    ("ICEWS05-15", "TeRDy"),
    ("ICEWS05-15", "TCompoundE"),
    ("GDELT", "TeRDy"),
    ("GDELT", "TCompoundE"),
]


def _name(ds: str, bb: str, suffix: str) -> str:
    return f"{ds}_{bb}{suffix}"


def valid_row(path: Path) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    pick = d["picks"]["both"]
    k, tau = pick["k"], pick["tau"]
    g1, g2 = pick["g1"], pick["g2"]
    both = off = None
    for cell in d["arms"]["both"]:
        if cell["k"] != k or abs(cell["tau"] - tau) > 1e-12:
            continue
        if abs(cell["g2"] - g2) > 1e-12:
            continue
        if abs(cell["g1"]) < 1e-12:
            off = cell
        elif abs(cell["g1"] - g1) < 1e-12:
            both = cell
    if off is None:
        raise SystemExit(f"{path.name}: no g_CP=0 cell at the picked (k,tau,g2)")
    if both is None:
        raise SystemExit(f"{path.name}: picked joint cell not found in arms.both")
    return {
        "k": k,
        "tau": tau,
        "g_cp": both["g1"],
        "g_dr": g2,
        "mrr_v1": both["v1"],
        "mrr_v2": both["v2"],
        "cp_off_v1": off["v1"],
        "cp_off_v2": off["v2"],
        "cp_marginal_v1": both["v1"] - off["v1"],
        "cp_marginal_v2": both["v2"] - off["v2"],
        "grid_joint": len(d["arms"]["both"]),
        "grid_cp": len(d["arms"]["cp"]),
        "grid_dr": len(d["arms"]["dr"]),
        "pick_cp": d["picks"]["cp"],
        "pick_dr": d["picks"]["dr"],
        "pick_pure": d["picks"]["pure"],
        "base_v1": d["base"]["v1"],
        "base_v2": d["base"]["v2"],
    }


def test_row(path: Path, k: int, tau: float, g2: float) -> dict | None:
    d = json.loads(path.read_text(encoding="utf-8"))
    cfg = d["configs"][0]
    both = off = None
    for cell in cfg["grid"]:
        if abs(cell["g2"] - g2) > 1e-12:
            continue
        if abs(cell["g1"]) < 1e-12:
            off = cell
        else:
            both = cell
    if both is None or off is None:
        return None  # locked config not present in this older grid
    return {
        "k": cfg["k"],
        "tau": cfg["tau"],
        "both": both["all"],
        "cp_off": off["all"],
        "cp_marginal": both["all"] - off["all"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    local = args.root / "results" / "local"

    rows = []
    for ds, bb in COMBOS:
        v = valid_row(local / "clean" / _name(ds, bb, "_valid.json"))
        t = test_row(
            local / "ablation6b" / _name(ds, bb, "_test.json"),
            v["k"],
            v["tau"],
            v["g_dr"],
        )
        rows.append({"dataset": ds, "backbone": bb, "valid": v, "test": t})
        tv = f"{t['cp_marginal']:+.6f}" if t else "      --"
        print(
            f"{ds:10s}/{bb:11s} g1={v['g_cp']:<6} g2={v['g_dr']:<6} "
            f"V1 {v['mrr_v1']:.6f} vs CP-off {v['cp_off_v1']:.6f} "
            f"({v['cp_marginal_v1']:+.6f})  V2 ({v['cp_marginal_v2']:+.6f})  "
            f"TEST ({tv})"
        )
    print(
        "grids: joint "
        + "/".join(str(r["valid"]["grid_joint"]) for r in rows)
        + "  cp "
        + "/".join(str(r["valid"]["grid_cp"]) for r in rows)
        + "  dr "
        + "/".join(str(r["valid"]["grid_dr"]) for r in rows)
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"rows": rows}, indent=1), encoding="utf-8")
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
