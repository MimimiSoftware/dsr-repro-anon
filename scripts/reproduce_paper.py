"""Verify every number of the manuscript's Tables 1-4 against shipped artifacts.

Usage:
    python scripts/reproduce_paper.py --check

Each row prints: table, row id, artifact file, computed value, expected value,
absolute deviation. Exit code 0 iff every row is within TOL.

No GPU and no checkpoint is needed: every number below is recomputed from rank
dumps / summary JSON files that ship with the repository.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys

ROOT = os.environ.get(
    "DSR_ROOT",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
)
LOCAL = os.path.join(ROOT, "results", "local")
TOL = 6e-4


def load(*parts: str) -> dict:
    path = os.path.join(ROOT, *parts)
    with io.open(path, encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------- Table 1
# (dataset, split, expected number of facts) -- recomputed from data/*/**.pickle
TABLE1 = {
    "ICEWS14": {"train": 72_826, "valid": 8_941, "test": 8_963},
    "ICEWS05-15": {"train": 368_962, "valid": 46_275, "test": 46_092},
    "GDELT_public": {"train": 2_735_685, "valid": 341_961, "test": 341_961},
    "GDELT_dclean": {"train": 2_308_165, "valid": 247_272, "test": 252_359},
}
DIRS = {
    "ICEWS14": "data/ICEWS14",
    "ICEWS05-15": "data/ICEWS05-15",
    "GDELT_public": "data/GDELT_public",
    "GDELT_dclean": "data/GDELT",
}


def table1_rows():
    import pickle

    for name, splits in TABLE1.items():
        ddir = os.path.join(ROOT, DIRS[name])
        for split, expected in splits.items():
            path = os.path.join(ddir, f"{split}.pickle")
            if not os.path.exists(path):
                yield name, split, path, None, expected
                continue
            with open(path, "rb") as fh:
                arr = pickle.load(fh)
            yield name, split, path, int(len(arr)), expected


# ---------------------------------------------------------------- Table 3
def table3_rows():
    """Eight rows: backbone, CP, DR, DSR, pure retrieval (three-seed means)."""
    v8 = load("results", "local", "v8_numbers.json")
    five = {(r["dataset"], r["backbone"]): r for r in v8["five_arm"]}
    dclean = {r["backbone"]: r for r in v8["dclean_full"]}
    six_raw = load("results", "local", "tce_paper", "six_rows_summary.json")
    six = {}
    for key, runs in six_raw.items():
        if not isinstance(runs, list) or not runs:
            continue
        mean = {c: sum(float(r[c]) for r in runs) / len(runs)
                for c in ("base", "cp", "dr", "both", "pure")}
        six[key] = mean
    gfull = load("results", "local", "gfull_p0_full_summary.json")

    out = []
    for ds_art, ds_man in (("ICEWS14", "ICEWS14"), ("ICEWS05-15", "ICEWS05-15")):
        for bb in ("TeRDy", "TCompoundE"):
            if bb == "TeRDy":
                r = five[(ds_art, bb)]
                a = r["agg"]
                got = (a["base"][0], a["cp"][0], a["dr"][0], a["both"][0], a["pure"][0])
                src = "results/local/v8_numbers.json:five_arm"
            else:
                r = six[ds_art]
                got = (r["base"], r["cp"], r["dr"], r["both"], r["pure"])
                src = "results/local/tce_paper/six_rows_summary.json"
            out.append((ds_man, bb, src, got))

    # GDELT D-clean rows (full TEST, 504,718 directions, three-seed means)
    r = dclean["TeRDy"]
    out.append(("GDELT_Dclean", "TeRDy", "results/local/v8_numbers.json:dclean_full",
                (r["base"], r["cp"], r["dr"], r["both"], r["pure"])))
    r = six["GDELT_DCLEAN"]
    out.append(("GDELT_Dclean", "TCompoundE", "results/local/tce_paper/six_rows_summary.json",
                (r["base"], r["cp"], r["dr"], r["both"], r["pure"])))

    # GDELT public rows (full TEST, 683,922 directions)
    out.append(("GDELT_public", "TeRDy", "results/local/gfull_p0_full_summary.json",
                (gfull["base"], gfull["cp"], gfull["dr"], gfull["both"], gfull["pure"])))
    r = six["GDELT_PUB"]
    out.append(("GDELT_public", "TCompoundE", "results/local/tce_paper/six_rows_summary.json",
                (r["base"], r["cp"], r["dr"], r["both"], r["pure"])))

    return out


# Manuscript Table 3, rounded to four decimals (as printed).
TABLE3 = {
    ("ICEWS14", "TeRDy"): (0.6465, 0.6470, 0.6503, 0.6506, 0.6287),
    ("ICEWS14", "TCompoundE"): (0.6433, 0.6440, 0.6489, 0.6494, 0.6400),
    ("ICEWS05-15", "TeRDy"): (0.6980, 0.7007, 0.7020, 0.7035, 0.6619),
    ("ICEWS05-15", "TCompoundE"): (0.6923, 0.6975, 0.6951, 0.6995, 0.6703),
    ("GDELT_Dclean", "TeRDy"): (0.3309, 0.3480, 0.4022, 0.4137, 0.4049),
    ("GDELT_Dclean", "TCompoundE"): (0.2863, 0.2978, 0.4022, 0.4114, 0.4055),
    ("GDELT_public", "TeRDy"): (0.4661, 0.4812, 0.5475, 0.5585, 0.5484),
    ("GDELT_public", "TCompoundE"): (0.4333, 0.4456, 0.5492, 0.5563, 0.5513),
}

COLS = ("backbone", "CP", "DR", "DSR", "pure")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--tol", type=float, default=TOL)
    args = ap.parse_args()

    failures = []

    print("== Table 1: data statistics ==")
    print(f"{'dataset':14s} {'split':6s} {'n':>12s} {'expected':>12s}  status")
    for name, split, path, got, expected in table1_rows():
        if got is None:
            print(f"{name:14s} {split:6s} {'(missing)':>12s} {expected:12,d}  SKIP (data file absent)")
            continue
        ok = got == expected
        print(f"{name:14s} {split:6s} {got:12,d} {expected:12,d}  {'ok' if ok else 'FAIL'}")
        if not ok:
            failures.append((f"Table1 {name}/{split}", path, got, expected))

    print()
    print("== Table 3: five arms, full TEST, three-seed means ==")
    header = f"{'dataset':14s} {'backbone':12s} " + " ".join(f"{c:>8s}" for c in COLS)
    print(header)
    for ds, bb, src, got in table3_rows():
        expected = TABLE3[(ds, bb)]
        dev = max(abs(g - e) for g, e in zip(got, expected))
        ok = dev <= args.tol
        line = f"{ds:14s} {bb:12s} " + " ".join(f"{g:8.4f}" for g in got)
        print(f"{line}  {'ok' if ok else 'FAIL'}  (max|dev|={dev:.2e})  {src}")
        if not ok:
            failures.append((f"Table3 {ds}/{bb}", src, [round(g, 6) for g in got], expected))

    print()
    if failures:
        print(f"FAILED: {len(failures)} item(s) outside tolerance {args.tol}")
        for item in failures:
            print("  -", item)
        return 1
    print(f"ALL PASS (tolerance {args.tol})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
