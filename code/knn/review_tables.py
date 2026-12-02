"""Underlying numbers for the 2026-11-14 review tables that need no GPU.

Two sub-commands, both reading only local artefacts:

  tie  -- filtered-ranking tie-rule sensitivity (optimistic / average / pessimistic)
  hk   -- MRR and H@1/H@3/H@10 of the final dual-source configuration

Usage (paths are resolved against $DSR_ROOT, i.e. the repo root):

  python code/knn/review_tables.py tie --out results/local/review/tie.json
  python code/knn/review_tables.py hk  --out results/local/review/hk.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("DSR_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / "code" / "knn"))
import tkg_knn as T  # noqa: E402
from cache_scores import build_history, raw_prior  # noqa: E402

EPS = 1e-12

# (label, data dir name, base-score npz, neighbour npz, K, tau, g_CP, g_DR, q_stride)
# base-score / neighbour paths are relative to $KG_ROOT (the workspace that owns the
# large caches); they are only needed by the "tie" sub-command.
TIE_CASES = [
    ("ICEWS14/TeRDy", "ICEWS14",
     "knn_method/results/fix_std_ICEWS14_test.base.npz",
     "knn_method/results/nb_ICEWS14_test_m512.npz", 512, 0.05, 0.005, 0.3, 1),
    ("ICEWS14/TCompoundE", "ICEWS14",
     "knn_method/work/base_TCE_ICEWS14_resid_test.base.npz",
     "knn_method/work/nb_TCE_ICEWS14_resid_test.npz", 256, 0.05, 0.02, 1.0, 1),
    ("ICEWS05-15/TeRDy", "ICEWS05-15",
     "knn_method/results/fix_05-15_test.base.npz",
     "knn_method/results/nb_05-15_test_m512.npz", 512, 0.1, 0.02, 0.3, 1),
    ("ICEWS05-15/TCompoundE", "ICEWS05-15",
     "knn_method/work/base_TCE_ICEWS05-15_resid_test.base.npz",
     "knn_method/work/nb_TCE_ICEWS05-15_resid_test.npz", 256, 0.05, 0.1, 3.0, 1),
    ("GDELT(public,stride64)/TeRDy", "GDELT_public",
     "knn_method/work/gpu_GDELT_qs64.base.npz",
     "knn_method/work/nb_gpu_GDELT_test_qs64_m512.npz", 512, 0.1, 40.0, 160.0, 64),
]


def p_rowcount(queries) -> int:
    return int(queries.shape[0])


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    x -= x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


def cp_evidence(pri: np.ndarray) -> np.ndarray:
    """std branch of the CP prior: standardise log1p(count) per query."""
    L = np.log1p(np.maximum(pri.astype(np.float64), 0.0))
    mu = L.mean(axis=1, keepdims=True)
    sd = L.std(axis=1, keepdims=True)
    return (L - mu) / (sd + 1e-6)


def vote(sim, val, n_ent, k, tau, chunk=1000):
    """Weighted top-k vote; `sim` must already be sorted descending per row."""
    n_q = sim.shape[0]
    out = np.zeros((n_q, n_ent), dtype=np.float64)
    for s in range(0, n_q, chunk):
        e = min(s + chunk, n_q)
        lg = sim[s:e, :k] / tau
        lg -= lg.max(axis=1, keepdims=True)
        w = np.exp(lg)
        w /= w.sum(axis=1, keepdims=True)
        v = val[s:e, :k]
        for i in range(e - s):
            np.add.at(out[s + i], v[i], w[i])
    return out


def ranked(score, queries, filters, n_rel, rule):
    """Filtered rank under an explicit tie rule.

    rule = "opt": all tied candidates are ranked after the target (best case)
           "avg": half of the tied mass counts as ahead        (expected rank)
           "pes": all tied candidates are ranked before it     (worst case)
    """
    n_q = score.shape[0]
    gold = queries[:, 2].astype(np.int64)
    gs = score[np.arange(n_q), gold]
    ahead = (score > gs[:, None]).sum(axis=1).astype(np.int64)
    tied = (score == gs[:, None]).sum(axis=1).astype(np.int64) - 1
    out = np.empty(n_q, dtype=np.float64)
    for i, (s, r, _o, t) in enumerate(queries):
        side = "rhs" if r < n_rel else "lhs"
        arr = filters[side].get((int(s), int(r), int(t)))
        a, e_ = int(ahead[i]), int(tied[i])
        if arr is not None and len(arr):
            kn = np.asarray(arr, dtype=np.int64)
            ks = score[i, kn]
            a -= int(np.count_nonzero(ks > gs[i]))
            e_ -= int(np.count_nonzero(ks == gs[i]))
        e_ = max(e_, 0)
        out[i] = 1 + a + (0.0 if rule == "opt" else (e_ if rule == "pes" else 0.5 * e_))
    return out


def cmd_tie(args):
    kg = Path(os.environ["KG_ROOT"])
    recs = []
    for label, ds, base_rel, nb_rel, k, tau, g1, g2, stride in TIE_CASES:
        dd = ROOT / "data" / ds
        train = T.read_split(dd, "train")
        facts = T.read_split(dd, "test")
        n_ent, n_rel, _ = T.infer_sizes(train)
        flt, fname = T.load_filter(dd, "test", "auto")
        q = T.make_queries(facts, n_rel)
        base = np.load(kg / base_rel)["scores"]
        if base.shape[0] != q.shape[0]:
            # the cached base scores were produced with a deterministic stride over
            # the FACT-LEVEL test set, and the query matrix is [rhs block][lhs block]
            nf = facts.shape[0]
            if base.shape[0] != 2 * len(range(0, nf, stride)):
                raise SystemExit(f"{label}: base {base.shape} does not match stride "
                                 f"{stride} over {nf} test facts")
            idx = np.concatenate([np.arange(0, nf, stride), nf + np.arange(0, nf, stride)])
            q = q[idx]
        nb = np.load(kg / nb_rel)
        sim, val = nb["sim"], nb["val"]
        if sim.shape[0] != p_rowcount(q):
            raise SystemExit(f"{label}: nb rows {sim.shape[0]} vs queries {q.shape[0]}")
        order = np.argsort(-sim, axis=1)
        sim = np.take_along_axis(sim, order, axis=1)
        val = np.take_along_axis(val, order, axis=1)

        p = vote(sim, val, n_ent, k, tau)
        n_votes = (p > 0).sum(axis=1)
        gold = q[:, 2].astype(np.int64)
        zero_vote = float((p[np.arange(len(q)), gold] <= 0).mean())
        sizes = n_votes[n_votes > 0]
        p_dr = np.log(np.maximum(p, EPS))

        # CP prior over the same TRAIN history, exactly as clean_eval does it
        hist_ = build_history(train)
        pri = raw_prior(q[:, 0], q[:, 1], q[:, 3], hist_, n_rel, n_ent, 30.0, 64.0)
        z_cp = cp_evidence(pri)
        fused = log_softmax(base) + g1 * z_cp + g2 * p_dr

        rec = {"label": label, "n_q": int(len(q)), "filter": fname,
               "k": k, "tau": tau, "g_CP": g1, "g_DR": g2, "q_stride": stride,
               "zero_vote_rate_gold": zero_vote,
               "tied_size_when_zero_vote": {
                   "median": float(np.median(sizes)) if sizes.size else 0.0,
                   "p90": float(np.percentile(sizes, 90)) if sizes.size else 0.0},
               "rules": {}}
        for rule in ("opt", "avg", "pes"):
            rec["rules"][rule] = {
                "pure": float(np.mean(1.0 / ranked(p_dr, q, flt, n_rel, rule))),
                "cp": float(np.mean(1.0 / ranked(z_cp, q, flt, n_rel, rule))),
                "fused": float(np.mean(1.0 / ranked(fused, q, flt, n_rel, rule))),
                "backbone": float(np.mean(1.0 / ranked(log_softmax(base), q, flt, n_rel, rule))),
            }
        # the ranking convention actually used elsewhere: strict ">" on the target
        rec["rules"]["strict_gt"] = {
            "pure": float(np.mean(1.0 / T.filtered_ranks(p_dr, q, flt, n_rel))),
            "cp": float(np.mean(1.0 / T.filtered_ranks(z_cp, q, flt, n_rel))),
            "fused": float(np.mean(1.0 / T.filtered_ranks(fused, q, flt, n_rel))),
            "backbone": float(np.mean(1.0 / T.filtered_ranks(log_softmax(base), q, flt, n_rel))),
        }
        recs.append(rec)
        print(f"[{label}] zero_vote={zero_vote:.4f} pure opt/avg/pes="
              f"{rec['rules']['opt']['pure']:.6f}/{rec['rules']['avg']['pure']:.6f}/"
              f"{rec['rules']['pes']['pure']:.6f}  fused opt/avg/pes="
              f"{rec['rules']['opt']['fused']:.6f}/{rec['rules']['avg']['fused']:.6f}/"
              f"{rec['rules']['pes']['fused']:.6f}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"cases": recs}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[out] {out}")
    return 0


def cmd_hk(args):
    clean = ROOT / "results" / "local" / "clean"
    rows = []
    for f in sorted(clean.glob("*_test_ranks.npz")):
        name = f.name.replace("_test_ranks.npz", "")
        z = np.load(f)
        for key in z.files:
            if not key.startswith("rank::"):
                continue
            arm = key[len("rank::"):].split("|")[0]
            r = z[key].astype(np.float64)
            rows.append({"run": name, "arm": arm, "n": int(r.size),
                         "mrr": float(np.mean(1.0 / r)),
                         "h1": float(np.mean(r <= 1)),
                         "h3": float(np.mean(r <= 3)),
                         "h10": float(np.mean(r <= 10))})
    # `base` is stored as a plain key by clean_eval --dump_ranks
    for f in sorted(clean.glob("*_test_ranks.npz")):
        name = f.name.replace("_test_ranks.npz", "")
        z = np.load(f)
        if "base" in z.files and not any(r["run"] == name and r["arm"] == "base" for r in rows):
            r = z["base"].astype(np.float64)
            rows.append({"run": name, "arm": "base", "n": int(r.size),
                         "mrr": float(np.mean(1.0 / r)),
                         "h1": float(np.mean(r <= 1)),
                         "h3": float(np.mean(r <= 3)),
                         "h10": float(np.mean(r <= 10))})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    for r in rows:
        print(f"{r['run']:28s} {r['arm']:5s} n={r['n']:6d} MRR={r['mrr']:.6f} "
              f"H@1={r['h1']:.4f} H@3={r['h3']:.4f} H@10={r['h10']:.4f}", flush=True)
    print(f"[out] {out}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("tie")
    a.add_argument("--out", required=True)
    b = sub.add_parser("hk")
    b.add_argument("--out", required=True)
    args = ap.parse_args()
    return cmd_tie(args) if args.cmd == "tie" else cmd_hk(args)


if __name__ == "__main__":
    raise SystemExit(main())
