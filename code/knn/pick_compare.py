"""Compare the hyper-parameter picks made before vs after the VALID-filter fix.

The reviewer's P0-1 requires recording whether the corrected filter changes any
selection.  This script answers that from the two result trees:

  * legacy: results/local/ablation6b/<ds>_<bb>_{valid,test}.json  (to_skip.pickle)
  * clean : results/local/clean/<ds>_<bb>_{valid,test}.json       (split-aware filter)

Only the *picks* are compared -- numbers are not, because the two trees also
differ in which cells were explored.  A pick is "moved" when the (k, tau, g1,
g2) tuple of the fused arm differs, or when the arm deemed strongest on VALID-1
differs.

Usage:
    python pick_compare.py --legacy ../../results/local/ablation6b \
        --clean ../../results/local/clean --out pick_compare.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ARMS = ("cp", "dr", "both", "pure")
COMBOS = [("ICEWS14", "TeRDy"), ("ICEWS14", "TCompoundE"),
          ("ICEWS05-15", "TeRDy"), ("ICEWS05-15", "TCompoundE"),
          ("GDELT", "TeRDy"), ("GDELT", "TCompoundE")]


def cfg_key(p: dict) -> tuple:
    """(k, tau, g1, g2) rounded, so float noise does not count as a move."""
    return (int(p.get("k", 0)), round(float(p.get("tau", 0.0)), 6),
            round(float(p.get("g1", 0.0)), 6), round(float(p.get("g2", 0.0)), 6))


def legacy_picks(d: dict) -> dict:
    """ablation6b stores cp_only_best / dr_only_best / picked; no pure arm."""
    out = {}
    if d.get("cp_only_best"):
        out["cp"] = d["cp_only_best"]
    if d.get("dr_only_best"):
        out["dr"] = d["dr_only_best"]
    if d.get("picked"):
        out["both"] = d["picked"]
    return out


def clean_picks(d: dict) -> dict:
    return {a: p for a, p in (d.get("picks") or {}).items() if a in ARMS}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--legacy", type=Path,
                    default=Path("../../results/local/ablation6b"))
    ap.add_argument("--clean", type=Path,
                    default=Path("../../results/local/clean"))
    ap.add_argument("--out", type=Path, default=Path("pick_compare.json"))
    args = ap.parse_args(argv)

    report = {"combos": [], "moved": [], "unchanged": [], "missing": []}
    for ds, bb in COMBOS:
        tag = f"{ds}_{bb}"
        lv = args.legacy / f"{tag}_valid.json"
        cv = args.clean / f"{tag}_valid.json"
        if not (lv.exists() and cv.exists()):
            report["missing"].append(tag)
            continue
        L = legacy_picks(json.loads(lv.read_text(encoding="utf-8")))
        C = clean_picks(json.loads(cv.read_text(encoding="utf-8")))
        row = {"combo": tag, "legacy": {}, "clean": {}, "moved_arms": []}
        for a in ARMS:
            if a not in L or a not in C:
                row.setdefault("skipped", []).append(a)
                continue
            kl, kc = cfg_key(L[a]), cfg_key(C[a])
            row["legacy"][a] = kl
            row["clean"][a] = kc
            if kl != kc:
                row["moved_arms"].append(a)
        # Which single source looks strongest on VALID-1?
        def best(d, picks):
            cand = [a for a in ("cp", "dr", "pure") if a in picks]
            if not cand:
                return None
            return max(cand, key=lambda a: picks[a].get("v1", -1))
        bl, bc = best(L, L), best(C, C)
        row["best_single_legacy"] = bl
        row["best_single_clean"] = bc
        if bl != bc:
            row["moved_arms"].append("best_single")
        report["combos"].append(row)
        (report["moved"] if row["moved_arms"] else report["unchanged"]).append(tag)
        mark = "MOVED  " + ",".join(row["moved_arms"]) if row["moved_arms"] else "same"
        print(f"[{tag}] {mark}  best_single {bl} -> {bc}")

    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    print(f"\nmoved {len(report['moved'])} / unchanged {len(report['unchanged'])}"
          f" / missing {len(report['missing'])}")
    print(f"[out] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
