"""Merge the full-scale GDELT buckets into the v8 bucket-table inputs.

The two bucket tables in `main_v8.tex` (tab:coverage, tab:agreement) were built
from GDELT D-clean *subsamples* (31,546 directions, q_stride 16). Both buckets
can be rebuilt on the full 504,718 directions:

  * coverage  -- model-free, already recomputed from the full-rank dumps:
                `results/local/coverage_gdelt_full.json`
  * agreement -- needs the top-1 near-neighbour entity per direction, produced on
                the 3090 by `scripts/_remote_agr_full.sh` into
                `results/local/agreement_full/GDELT_<bb>_s<k>.json`

This script splices those six full-scale records into the existing
`work/v8_coverage.json` / `work/v8_agreement.json` (ICEWS entries untouched,
they were already full-scale) and writes

  work/v8_coverage.json   (rewritten)
  work/v8_agreement.json  (rewritten)
  results/local/coverage_3seed.json / agreement_3seed.json  (tracked copies)

Usage:
  python scripts/merge_bucket_full.py --check      # report only
  python scripts/merge_bucket_full.py --write
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COV_FULL = ROOT / "results" / "local" / "coverage_gdelt_full.json"
AGR_FULL_DIR = ROOT / "results" / "local" / "agreement_full"
COV_V8 = ROOT / "work" / "v8_coverage.json"
AGR_V8 = ROOT / "work" / "v8_agreement.json"


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="apply; default is --check")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()

    cov = load(COV_V8)
    agr = load(AGR_V8)

    # ---- coverage: replace GDELT/<bb> with the full-scale records ---------- #
    cov_full = load(COV_FULL)
    n_cov = 0
    for bb in ("TeRDy", "TCompoundE"):
        recs = cov_full[bb]
        assert len(recs) == 3, f"coverage_gdelt_full[{bb}] has {len(recs)} seeds"
        for r in recs:
            assert r["n_q"] == 504718, r["n_q"]
            assert list(r["buckets"]) == ["many_10plus"], list(r["buckets"])
        cov[f"GDELT/{bb}"] = recs
        n_cov += len(recs)
    print(f"[coverage] spliced {n_cov} full-scale GDELT records "
          f"(n={cov_full['TeRDy'][0]['n_q']:,} directions each)")

    # ---- agreement: replace the six GDELT records ------------------------- #
    n_agr = 0
    for bb in ("TeRDy", "TCompoundE"):
        for s in (0, 1, 2):
            src = AGR_FULL_DIR / f"GDELT_{bb}_s{s}.json"
            if not src.exists():
                if a.write:
                    raise SystemExit(f"[abort] missing {src.relative_to(ROOT)}")
                print(f"[agreement] pending {src.relative_to(ROOT)}")
                continue
            rec = load(src)
            assert rec["n_q"] == 504718, f"{src.name}: n_q={rec['n_q']}"
            agr[src.stem] = rec
            n_agr += 1
            buckets = ", ".join(f"{k}={v['n']:,}" for k, v in rec["buckets"].items())
            print(f"[agreement] {src.stem}: n_q={rec['n_q']:,} {buckets}")

    print(f"[agreement] spliced {n_agr} full-scale GDELT records "
          f"(ICEWS {sum(1 for k in agr if k.startswith('ICEWS'))} untouched)")

    if not a.write:
        print("[check] nothing written; rerun with --write")
        return

    for p in (COV_V8, AGR_V8):
        shutil.copy2(p, p.with_suffix(".json.bak_subsample"))
    COV_V8.write_text(json.dumps(cov, ensure_ascii=False, indent=1), encoding="utf-8")
    AGR_V8.write_text(json.dumps(agr, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[write] {COV_V8.relative_to(ROOT)}  {COV_V8.stat().st_size:,} B")
    print(f"[write] {AGR_V8.relative_to(ROOT)}  {AGR_V8.stat().st_size:,} B")

    for src, dst in ((COV_V8, ROOT / "results/local/coverage_3seed.json"),
                     (AGR_V8, ROOT / "results/local/agreement_3seed.json")):
        shutil.copy2(src, dst)
        print(f"[copy] {dst.relative_to(ROOT)}  {dst.stat().st_size:,} B")


if __name__ == "__main__":
    main()
