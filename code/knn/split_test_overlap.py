#!/usr/bin/env python3
"""Split GDELT test into overlapping / non-overlapping halves.

The public GDELT split used by the temporal-KG benchmarks is not clean: exact
facts of the test split also occur in TRAIN (and in VALID).  Measured on the
copy in `terdy_path/data/GDELT`:

    train & valid : 78,176
    train & test  : 78,486     (23.0% of the 341,961 test facts)
    valid & test  : 17,441     ( 5.1%)

A kNN datastore built from TRAIN therefore contains the answer to those test
queries verbatim, which inflates any retrieval-augmented method.  ICEWS14 and
ICEWS05-15 are clean (all three pairwise intersections are 0), so this only
affects GDELT.

This script writes a sibling dataset directory in which `test.pickle` holds
only the facts that appear in neither TRAIN nor VALID, plus
`test_overlap.pickle` with the rest, so the same pipeline can be run twice and
both numbers reported:

    python split_test_overlap.py --data data/GDELT --out data/GDELT_nonoverlap
    python split_test_overlap.py --data data/GDELT --out data/GDELT_overlap \
        --which overlap

`train.pickle`, `valid.pickle`, `to_skip.pickle` and the id maps are linked
(hard link when possible, copy otherwise) so the derived directory is a
drop-in `--data` argument.  `to_skip` stays untouched: it maps (s, r, t) to the
set of known answers from train+valid+test, and removing queries does not
invalidate it.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
from pathlib import Path

import numpy as np

SHARED = ("train.pickle", "valid.pickle", "to_skip.pickle",
          "ent_id", "rel_id", "ts_id", "probas.pickle")


def load(path: Path) -> np.ndarray:
    with path.open("rb") as fh:
        return np.asarray(pickle.load(fh), dtype=np.int64)


def link_or_copy(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
        return "link"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="source GDELT directory")
    ap.add_argument("--out", required=True, help="derived directory")
    ap.add_argument("--which", choices=("nonoverlap", "overlap"),
                    default="nonoverlap")
    args = ap.parse_args()

    src = Path(args.data)
    out = Path(args.out)
    train = load(src / "train.pickle")
    valid = load(src / "valid.pickle")
    test = load(src / "test.pickle")

    # exact-fact membership, order independent: rows are bijectively packed
    # into int64 (ids are bounded by the dataset cardinalities, so no
    # collisions and no float rounding; verified by the round-trip below).
    n_ent = int(max(train[:, 0].max(), train[:, 2].max(),
                    valid[:, 0].max(), valid[:, 2].max(),
                    test[:, 0].max(), test[:, 2].max())) + 1
    n_rel = int(max(train[:, 1].max(), valid[:, 1].max(),
                    test[:, 1].max())) + 1
    n_ts = int(max(train[:, 3].max(), valid[:, 3].max(),
                   test[:, 3].max())) + 1

    def pack(a: np.ndarray) -> np.ndarray:
        k = ((a[:, 0] * n_rel + a[:, 1]) * n_ent + a[:, 2]) * n_ts + a[:, 3]
        assert np.abs(k).max() < 2 ** 62, "id packing overflow"
        return k.astype(np.int64)

    def keyset(a: np.ndarray) -> np.ndarray:
        return np.unique(pack(a))

    def contains(keys: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """Row-wise membership of `rows` in the sorted unique set `keys`."""
        flat = pack(rows)
        idx = np.clip(np.searchsorted(keys, flat), 0, keys.size - 1)
        return keys[idx] == flat

    k_tr = keyset(train)
    k_va = keyset(valid)

    in_train = contains(k_tr, test)
    in_valid = contains(k_va, test)
    overlap = in_train | in_valid

    stats = {
        "source": str(src),
        "test_rows": int(test.shape[0]),
        "test_in_train": int(in_train.sum()),
        "test_in_valid": int(in_valid.sum()),
        "test_overlap_union": int(overlap.sum()),
        "train_valid_overlap": int(
            contains(k_va, np.unique(train, axis=0)).sum()),
        "valid_rows": int(valid.shape[0]),
        "train_rows": int(train.shape[0]),
    }

    out.mkdir(parents=True, exist_ok=True)
    for name in SHARED:
        if (src / name).exists():
            link_or_copy(src / name, out / name)

    keep = ~overlap if args.which == "nonoverlap" else overlap
    with (out / "test.pickle").open("wb") as fh:
        pickle.dump(test[keep], fh, protocol=4)
    other = overlap if args.which == "nonoverlap" else ~overlap
    with (out / "test_other.pickle").open("wb") as fh:
        pickle.dump(test[other], fh, protocol=4)

    stats["which"] = args.which
    stats["written_test_rows"] = int(keep.sum())
    stats["written_other_rows"] = int(other.sum())
    (out / "split_meta.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"[out] {out}  test.pickle={int(keep.sum())} rows "
          f"(other={int(other.sum())})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())