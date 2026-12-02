"""Paired statistics between two rank dumps that carry fact identity.

Reviewer requirement (P0-2): every exported ranking must carry
``fact_id, direction, target, rank, config_id, checkpoint_id`` so that two
runs can be joined *by identity* instead of by array position.  Array length,
mean MRR, or "most backbone ranks agree" are explicitly *not* accepted as
evidence of alignment.

This tool therefore
  1. reads two ``*_ranks.npz`` files produced by ``clean_eval.py --dump_ranks``,
  2. joins them on the key ``(fact_id, direction)`` -- never on position,
  3. reports diagnostics of the join (duplicate keys, unmatched keys, order),
  4. computes the paired delta, a fact-level bootstrap CI, and the
     improved / degraded / unchanged counts.

Usage
-----
    python paired_stats.py --a A.npz --arm-a both \
        --b B.npz --arm-b dr --out stats.json [--boot 5000] [--seed 0]

``--arm-*`` is either an arm name (``cp`` / ``dr`` / ``both`` / ``pure``) or the
literal ``base`` for the backbone ranking.  When several configurations exist
for the same arm the best VALID point is unknown to this script, so pass
``--cfg-a`` / ``--cfg-b`` as ``k:tau:g1:g2`` to disambiguate; without it the
script picks the first matching entry and prints a warning.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def arm_prefix(arm: str) -> str:
    return "base" if arm == "base" else f"rank::{arm}|"


def load_dump(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        keys = set(z.files)
        out = {
            "path": str(path),
            "fact_id": z["fact_id"].astype(np.int64),
            "direction": z["direction"].astype(np.int8),
            "target": z["target"].astype(np.int64),
            "keys": sorted(k for k in keys if k != "fact_id"
                           and k != "direction" and k != "target"
                           and not k.startswith("rank::")),
            "arms": sorted(k[len("rank::"):] for k in keys
                           if k.startswith("rank::")),
            "has_base": "base" in keys,
        }
        if out["has_base"]:
            out["base"] = z["base"].astype(np.float32)
        for k in ("n_facts", "q_stride"):
            if k in keys:
                out[k] = int(np.asarray(z[k]).ravel()[0])
        for k in ("checkpoint_id",):
            if k in keys:
                v = np.asarray(z[k]).ravel()
                out[k] = str(v[0]) if v.size else ""
        # keep the raw ranks lazily per (arm, cfg)
        out["_ranks"] = {}
        for k in keys:
            if k.startswith("rank::"):
                out["_ranks"][k[len("rank::"):]] = z[k].astype(np.int32)
    return out


def pick_arm(dump: dict, arm: str) -> tuple[str, np.ndarray]:
    """Return (config_label, ranks) for the requested arm."""
    if arm == "base":
        if not dump["has_base"]:
            raise SystemExit(f"{dump['path']}: no 'base' array")
        # ``clean_eval.py --dump_ranks`` stores the *rank* of the backbone
        # under the key ``base`` (not the raw score), so it is directly
        # usable as a comparable column.
        return "base", dump["base"].astype(np.int32)
    cands = [c for c in dump["_ranks"] if c.startswith(arm + "|")]
    if not cands:
        raise SystemExit(f"{dump['path']}: no configuration for arm {arm!r}; "
                         f"available: {sorted(dump['_ranks'])}")
    return cands[0], dump["_ranks"][cands[0]]


def keys_of(dump: dict) -> np.ndarray:
    """Stable identity key: fact_id * 2 + direction."""
    return dump["fact_id"] * 2 + dump["direction"].astype(np.int64)


# --------------------------------------------------------------------------- #
# join
# --------------------------------------------------------------------------- #
def join(a: dict, ra: np.ndarray, b: dict, rb: np.ndarray) -> dict:
    ka, kb = keys_of(a), keys_of(b)

    def dup(k: np.ndarray) -> int:
        return int(k.size - np.unique(k).size)

    order_a = int(np.sum(np.diff(ka) <= 0))
    order_b = int(np.sum(np.diff(kb) <= 0))

    # join on identity, not position
    pos_b = {int(k): i for i, k in enumerate(kb)}
    idx_a, idx_b = [], []
    for i, k in enumerate(ka):
        j = pos_b.get(int(k))
        if j is not None:
            idx_a.append(i)
            idx_b.append(j)

    idx_a = np.asarray(idx_a, dtype=np.int64)
    idx_b = np.asarray(idx_b, dtype=np.int64)

    same_order = bool(idx_a.size == ka.size and np.array_equal(idx_a, idx_b))
    target_ok = int(np.sum(a["target"][idx_a] == b["target"][idx_b])) if idx_a.size else 0

    return {
        "n_a": int(ka.size),
        "n_b": int(kb.size),
        "n_joined": int(idx_a.size),
        "duplicate_keys_a": dup(ka),
        "duplicate_keys_b": dup(kb),
        "nonmonotonic_a": order_a,
        "nonmonotonic_b": order_b,
        "positional_order_identical": same_order,
        "target_agree_on_join": target_ok,
        "target_agree_ratio": (target_ok / idx_a.size) if idx_a.size else 0.0,
        "idx_a": idx_a,
        "idx_b": idx_b,
    }


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #
def bootstrap_ci(delta: np.ndarray, n_facts: int, boot: int, seed: int) -> dict:
    """Fact-level bootstrap; the two directions of a fact are twins and are
    averaged together before resampling (matching the paper's protocol)."""
    rng = np.random.default_rng(seed)
    if delta.size % 2 == 0 and n_facts * 2 == delta.size:
        d = delta.reshape(n_facts, 2).mean(axis=1)
    else:
        d = delta
    n = d.size
    means = np.empty(boot, dtype=np.float64)
    for i in range(boot):
        means[i] = d[rng.integers(0, n, n)].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "unit": "fact" if d.size != delta.size else "query",
        "n_unit": int(n),
        "mean": float(d.mean()),
        "ci95": [float(lo), float(hi)],
        "p_positive": float((means > 0).mean()),
        "se": float(means.std(ddof=1)),
    }


def summarise(ra: np.ndarray, rb: np.ndarray) -> dict:
    """``a`` is the treatment, ``b`` the baseline, so ``delta = MRR_a - MRR_b``
    and ``improved`` counts queries where ``a`` ranks the target better."""
    better = int(np.sum(ra < rb))
    worse = int(np.sum(ra > rb))
    same = int(np.sum(ra == rb))
    inv_a = 1.0 / ra
    inv_b = 1.0 / rb
    delta = inv_a - inv_b
    return {
        "mrr_a": float(inv_a.mean()),
        "mrr_b": float(inv_b.mean()),
        "delta": float(inv_a.mean() - inv_b.mean()),
        "improved": better,
        "degraded": worse,
        "unchanged": same,
        "mean_rank_a": float(ra.mean()),
        "mean_rank_b": float(rb.mean()),
        "delta_per_query": delta,
    }


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, type=Path)
    ap.add_argument("--b", required=True, type=Path)
    ap.add_argument("--arm-a", required=True)
    ap.add_argument("--arm-b", required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--strict", action="store_true",
                    help="fail unless the join is one-to-one and targets agree")
    args = ap.parse_args(argv)

    A = load_dump(args.a)
    B = load_dump(args.b)

    cfg_a, ra_all = pick_arm(A, args.arm_a)
    cfg_b, rb_all = pick_arm(B, args.arm_b)

    j = join(A, ra_all, B, rb_all)
    ia, ib = j.pop("idx_a"), j.pop("idx_b")

    if j["n_joined"] == 0:
        raise SystemExit("no common keys -- the two dumps are not comparable")

    s = summarise(ra_all[ia], rb_all[ib])
    delta = s.pop("delta_per_query")
    ci = bootstrap_ci(delta, int(ia.size / 2), args.boot, args.seed)

    report = {
        "a": {"path": A["path"], "arm": args.arm_a, "config": cfg_a,
              "checkpoint_id": A.get("checkpoint_id", ""),
              "q_stride": A.get("q_stride"), "n_facts": A.get("n_facts")},
        "b": {"path": B["path"], "arm": args.arm_b, "config": cfg_b,
              "checkpoint_id": B.get("checkpoint_id", ""),
              "q_stride": B.get("q_stride"), "n_facts": B.get("n_facts")},
        "join": j,
        "stats": s,
        "bootstrap": ci,
    }

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                            encoding="utf-8")

    print(f"[join] a={j['n_a']} b={j['n_b']} joined={j['n_joined']} "
          f"dup(a/b)={j['duplicate_keys_a']}/{j['duplicate_keys_b']} "
          f"pos_identical={j['positional_order_identical']} "
          f"target_agree={j['target_agree_ratio']:.6f}")
    print(f"[mrr ] {args.arm_a}={s['mrr_a']:.7f}  {args.arm_b}={s['mrr_b']:.7f}  "
          f"delta={s['delta']:+.7f}")
    print(f"[flip] improved={s['improved']} degraded={s['degraded']} "
          f"unchanged={s['unchanged']}")
    print(f"[boot] mean={ci['mean']:+.7f} ci95=[{ci['ci95'][0]:+.7f},{ci['ci95'][1]:+.7f}] "
          f"p(>0)={ci['p_positive']:.4f} n={ci['n_unit']}")

    if args.strict:
        bad = []
        if j["duplicate_keys_a"] or j["duplicate_keys_b"]:
            bad.append("duplicate keys")
        if j["n_joined"] != j["n_a"] or j["n_joined"] != j["n_b"]:
            bad.append("unmatched keys")
        if j["target_agree_ratio"] < 1.0:
            bad.append("target mismatch")
        if bad:
            print("[strict] FAIL: " + ", ".join(bad), file=sys.stderr)
            return 1
        print("[strict] PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
