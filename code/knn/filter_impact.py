"""Quantify what the legacy filter table does to VALID rankings.

The manuscript used to say "检索选参使用的表包含不在训练加验证过滤表中的
TEST 答案".  This script turns that sentence into numbers that can be cited:

  * how many VALID query directions see at least one extra filtered answer
    when the table also contains TEST facts;
  * how many (query, answer) pairs that extra table hides in total.

Only pickle files are read, so this runs in seconds without a GPU.

Filter schema (see code/backbone/common.py::filters):
    {"rhs": {(s, r,      t): [o, ...]},
     "lhs": {(o, r+n_rel,t): [s, ...]}}
which is exactly the key that tkg_knn.filtered_ranks() looks up.

Usage:
    python filter_impact.py --data ../../data --out filter_impact.json
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path


def load(path: Path):
    with path.open("rb") as fh:
        return pickle.load(fh)


def make_queries(facts, n_rel: int):
    """Direction-expanded queries: [rhs block] ++ [lhs block]."""
    left = facts[:, [2, 1, 0, 3]].copy()
    left[:, 1] += n_rel
    return [(int(s), int(r), int(t))
            for s, r, _o, t in facts] + \
           [(int(s), int(r), int(t))
            for s, r, _o, t in left]


def answer_counts(flt: dict, keys, n_rel: int):
    """Number of filtered answers per query direction, in query order."""
    rhs, lhs = flt["rhs"], flt["lhs"]
    out = []
    for (s, r, t) in keys:
        arr = rhs.get((s, r, t)) if r < n_rel else lhs.get((s, r, t))
        out.append(len(arr) if arr else 0)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path,
                    help="directory holding <dataset>/ sub-directories")
    ap.add_argument("--datasets", default="ICEWS14,ICEWS05-15,GDELT")
    ap.add_argument("--out", type=Path, default=Path("filter_impact.json"))
    args = ap.parse_args(argv)

    report = {}
    for ds in args.datasets.split(","):
        d = args.data / ds
        train = load(d / "train.pickle")
        n_rel = int(train[:, 1].max()) + 1
        row = {"n_rel": n_rel}
        legacy = load(d / "to_skip.pickle")
        for split, clean_name in (("valid", "validation_filter"),
                                  ("test", "test_filter")):
            facts = load(d / f"{split}.pickle")
            keys = make_queries(facts, n_rel)
            clean = load(d / f"{clean_name}.pickle")
            c_leg = answer_counts(legacy, keys, n_rel)
            c_cln = answer_counts(clean, keys, n_rel)
            extra = [a - b for a, b in zip(c_leg, c_cln)]
            bad = sum(1 for e in extra if e < 0)
            if bad:
                raise SystemExit(f"{ds}/{split}: clean hides more than legacy "
                                 f"for {bad} directions -- tables are inconsistent")
            n = len(keys)
            hit = sum(1 for e in extra if e > 0)
            row[split] = {
                "n_directions": n,
                "changed_directions": hit,
                "changed_frac": hit / max(n, 1),
                "extra_answers": sum(extra),
                "max_extra_per_query": max(extra) if extra else 0,
            }
        report[ds] = row
        v, t = row["valid"], row["test"]
        print(f"[{ds}] VALID {v['changed_directions']:,}/{v['n_directions']:,} "
              f"({100 * v['changed_frac']:.2f}%) directions, "
              f"{v['extra_answers']:,} extra answer pairs")
        if t["extra_answers"] or t["changed_directions"]:
            print(f"        TEST  {t['changed_directions']:,}/{t['n_directions']:,} "
                  f"({100 * t['changed_frac']:.2f}%), {t['extra_answers']:,} pairs")

    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    print(f"[out] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
