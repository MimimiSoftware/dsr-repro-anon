#!/usr/bin/env python3
"""Stratify a GDELT (public split) rank dump into leak / clean subsets.

The public GDELT benchmark has test facts that appear *verbatim* in TRAIN
(86,737 / 341,961 = 25.36% in our measurement).  Any claim about "gain" on
that benchmark has to be split, because the leaky subset is already near
solved by the backbone (MRR 0.875 vs 0.327 on the clean part).

Input: the rank dump written by residual_form.py --dump_ranks, which stores
  - base ranks (no retrieval)
  - fused ranks (retrieval injected)
and the query order of `make_queries`: for each fact, the forward query
(s,r,?,t) followed by the backward query (?,r,o,t).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tkg_knn import read_split  # noqa: E402


def pack(facts: np.ndarray, sizes: list[int]) -> np.ndarray:
    n_ent, n_rel, n_ts = sizes[0], sizes[1] // 2, sizes[3]
    f = facts.astype(np.int64)
    return ((f[:, 0] * n_rel + f[:, 1]) * n_ent + f[:, 2]) * n_ts + f[:, 3]


def stats(ranks: np.ndarray, mask: np.ndarray) -> dict:
    r = ranks[mask]
    return {
        "n": int(mask.sum()),
        "mrr": float(np.mean(1.0 / r)) if r.size else float("nan"),
        "h1": float(np.mean(r <= 1)) if r.size else float("nan"),
        "h10": float(np.mean(r <= 10)) if r.size else float("nan"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ranks", required=True)
    ap.add_argument("--q_stride", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    d = Path(args.data)
    test = read_split(d, "test")
    train = read_split(d, "train")
    sizes = [int(max(test[:, 0].max(), train[:, 0].max())) + 1,
             (int(max(test[:, 1].max(), train[:, 1].max())) + 1) * 2,
             int(max(test[:, 2].max(), train[:, 2].max())) + 1,
             int(max(test[:, 3].max(), train[:, 3].max())) + 1]
    n_rel = sizes[1] // 2

    dump = np.load(args.ranks)
    rb, rf = dump["base"], dump["fused"]
    n_facts = int(dump["n_facts"]) if "n_facts" in dump.files else len(rb) // 2
    facts = test if n_facts == len(test) else test[::args.q_stride][:n_facts]

    tr = set(pack(train, sizes).tolist())
    leak = np.array([p in tr for p in pack(facts, sizes).tolist()])
    # rank dumps are BLOCKED by direction: [rhs for all facts] then [lhs for all facts].
    # np.repeat(leak, 2) would interleave instead (2026-11-10 audit, R1); use concat.
    leak_q = np.concatenate([leak, leak])
    if leak_q.shape[0] != rb.shape[0]:
        raise SystemExit(f"length mismatch: ranks={rb.shape[0]} mask={leak_q.shape[0]}")

    out = {"n_facts": int(leak_q.size // 2),
           "leak_rate": float(leak.mean()),
           "all": {}, "leak": {}, "clean": {}}
    for name, ranks in (("base", rb), ("fused", rf)):
        out["all"][name] = stats(ranks, np.ones_like(leak_q))
        out["leak"][name] = stats(ranks, leak_q)
        out["clean"][name] = stats(ranks, ~leak_q)
    for part in ("all", "leak", "clean"):
        out[part]["delta"] = out[part]["fused"]["mrr"] - out[part]["base"]["mrr"]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2),
                              encoding="utf-8")
    for part in ("all", "leak", "clean"):
        b, f = out[part]["base"]["mrr"], out[part]["fused"]["mrr"]
        print(f"[{part:5s}] n={out[part]['base']['n']:>6d} "
              f"base={b:.6f} fused={f:.6f} delta={f - b:+.6f}")
    print(f"[out] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
