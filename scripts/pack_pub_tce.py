# -*- coding: utf-8 -*-
"""Pack the upload bundle for the public-split GDELT x TCompoundE run.

Contents (all relative to the bundle root):
    code/                 backbone + knn training/eval code
    pubdata/GDELT/        public split: train/valid/test, both filters, metadata_clean.json
    scripts/_pub_tce.sh   the tmux chain (train -> cache -> VALID select -> TEST -> shuffle -> pure)
    ref/                  reference config of the D-clean TCompoundE run (same recipe)

Excluded on purpose: data/GDELT_public/to_skip.pickle (216 MB, not read when
test_filter.pickle exists), probas.pickle, all caches, all checkpoints.

Usage:
    python scripts/pack_pub_tce.py [--out dist/pub_tce_bundle.tar.gz]
"""
from __future__ import annotations

import argparse
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "GDELT_public"
KEEP_DATA = ["train.pickle", "valid.pickle", "test.pickle",
             "validation_filter.pickle", "test_filter.pickle", "metadata_clean.json"]


def add(tf: tarfile.TarFile, path: Path, arc: str):
    tf.add(path, arcname=arc.replace("\\", "/"), recursive=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "dist" / "pub_tce_bundle.tar.gz"))
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    missing = [f for f in KEEP_DATA if not (DATA / f).exists()]
    if missing:
        raise SystemExit(f"missing data files: {missing}")

    n = 0
    with tarfile.open(out, "w:gz", compresslevel=6) as tf:
        for sub in ("code/backbone", "code/knn"):
            for p in sorted((REPO / sub).glob("*.py")):
                add(tf, p, f"{sub}/{p.name}")
                n += 1
        for f in KEEP_DATA:
            add(tf, DATA / f, f"pubdata/GDELT/{f}")
            n += 1
        add(tf, REPO / "scripts" / "_pub_tce.sh", "scripts/_pub_tce.sh")
        add(tf, REPO / "runs" / "tcompounde_GDELT_seed0" / "config.json",
            "ref/tcompounde_GDELT_seed0_config.json")
        n += 2

    print(f"[ok] {out} {out.stat().st_size:,} B, {n} members")


if __name__ == "__main__":
    main()
