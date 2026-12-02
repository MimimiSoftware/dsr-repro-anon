"""Tie-rule sensitivity (optimistic / average / pessimistic) computed *from scores*.

This is the score-level counterpart of ``code/knn/clean_eval.py``: instead of only
counting strictly-greater candidates (which is the optimistic rule), it also counts
the candidates that tie with the gold score, so the same score field can be ranked
under three conventions.

For every query we report, for a given scoring field:
    n_above  number of non-filtered candidates strictly above gold
    n_eq     number of non-filtered candidates exactly equal to gold (gold excluded)
then
    opt = 1 + n_above
    avg = 1 + n_above + 0.5 * n_eq
    pes = 1 + n_above + n_eq

Usage
-----
python scripts/tie_rules.py --data data/ICEWS14 --runtime code/backbone \
    --run runs/TeRDy_ICEWS14_seed0 --backbone TeRDy --rank 6000 \
    --nb work/tie14_TeRDy_nb.npz --configs 512:0.05,512:0.1 \
    --g1 0.005 --g2 0.3 --out results/local/review/tie_main_ICEWS14_TeRDy.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "knn"))

import tkg_knn as T  # noqa: E402
from cp_dr_lean import cp_evidence, dr_evidence, log_softmax, raw_prior, build_history  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--runtime", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--backbone", default="TeRDy", choices=["TeRDy", "TCompoundE", "TNTComplEx"])
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--split", default="test", choices=["valid", "test"])
    ap.add_argument("--filter", default="auto")
    ap.add_argument("--nb", type=Path, required=True)
    ap.add_argument("--configs", required=True, help="k:tau[,k:tau...]")
    ap.add_argument("--g1", type=float, default=0.0, help="gamma_CP of the selected joint arm")
    ap.add_argument("--g2", type=float, default=0.0, help="gamma_DR of the selected joint arm")
    ap.add_argument("--cp_tau", type=float, default=30.0)
    ap.add_argument("--cp_beta", type=float, default=64.0)
    ap.add_argument("--cp_mode", default="std", choices=["std", "logp"])
    ap.add_argument("--cp_norm", default="rowsum", choices=["rowsum", "none"])
    ap.add_argument("--q_stride", type=int, default=1,
                    help="subsample the query set; must match the stride used to "
                         "build the neighbour cache")
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--label", default=None)
    ap.add_argument("--out", type=Path, required=True)
    return ap.parse_args()


def rank_rules(scores, queries, filters, n_rel):
    """Return the three filtered ranks plus tie statistics for one score field."""
    gold = queries[:, 2].astype(np.int64)
    rows = np.arange(len(queries))
    gs = scores[rows, gold]
    n_above = (scores > gs[:, None]).sum(axis=1).astype(np.int64)
    n_eq = (scores == gs[:, None]).sum(axis=1).astype(np.int64) - 1
    for i, (s, r, _o, t) in enumerate(queries):
        side = "rhs" if r < n_rel else "lhs"
        arr = filters[side].get((int(s), int(r), int(t)))
        if arr is None or len(arr) == 0:
            continue
        known = np.asarray(arr, dtype=np.int64)
        known = known[known != gold[i]]
        if len(known) == 0:
            continue
        kv = scores[i, known]
        n_above[i] -= np.count_nonzero(kv > gs[i])
        n_eq[i] -= np.count_nonzero(kv == gs[i])
    n_above = np.maximum(n_above, 0)
    n_eq = np.maximum(n_eq, 0)
    return {
        "opt": 1 + n_above,
        "avg": 1 + n_above + 0.5 * n_eq,
        "pes": 1 + n_above + n_eq,
        "n_above": n_above,
        "n_eq": n_eq,
    }


def summarise(ranks):
    return {k: float(np.mean(1.0 / v)) for k, v in ranks.items()
            if k in ("opt", "avg", "pes")}


def main():
    args = parse_args()
    import torch

    sys.path.insert(0, str(args.runtime))
    from models import TCompoundE, TeRDy, build_backbone

    train = T.read_split(args.data, "train")
    facts = T.read_split(args.data, args.split)
    n_ent, n_rel, _ = T.infer_sizes(train)
    flt, flt_name = T.load_filter(args.data, args.split, args.filter)
    if args.q_stride > 1:
        facts = facts[:: args.q_stride]
    queries = T.make_queries(facts, n_rel)
    n_q = len(queries)

    cfg = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    sizes = tuple(int(s) for s in cfg["sizes"])
    assert sizes[1] == 2 * n_rel
    n_base = n_rel

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = build_backbone(args.backbone, sizes, args.rank)
    model.load_state_dict(torch.load(args.run / "best.pt", map_location=dev))
    model = model.to(dev).eval()
    with torch.no_grad():
        rhs_all = model.get_rhs(0, n_ent)
    hist = build_history(train)

    nb = np.load(args.nb)
    sim, val = nb["sim"], nb["val"]
    order = np.argsort(-sim, axis=1)
    sim = np.take_along_axis(sim, order, axis=1)
    val = np.take_along_axis(val, order, axis=1)
    assert len(sim) == n_q

    specs = [tuple(float(x) for x in s.split(":")) for s in args.configs.split(",")]
    print(f"[plan] {n_q} queries, filter={flt_name}, g1={args.g1}, g2={args.g2}", flush=True)

    acc = {name: {rule: [] for rule in ("opt", "avg", "pes")} for name in ("pure", "fused", "backbone")}
    per_spec = {spec: {rule: [] for rule in ("opt", "avg", "pes")} for spec in specs}
    tie_stats = {}
    t0 = time.perf_counter()

    with torch.no_grad():
        for c0 in range(0, n_q, args.chunk):
            c1 = min(c0 + args.chunk, n_q)
            qc = queries[c0:c1]
            ex = torch.from_numpy(qc.astype("int64")).to(dev)
            base = (model.get_queries(ex) @ rhs_all).float().cpu().numpy()

            rb = rank_rules(base, qc, flt, n_rel)
            for rule in ("opt", "avg", "pes"):
                acc["backbone"][rule].append(rb[rule])

            b = log_softmax(base)
            pri = raw_prior(qc[:, 0].astype(np.int64), qc[:, 1].astype(np.int64),
                            qc[:, 3].astype(np.int64), hist, n_base, n_ent,
                            args.cp_tau, args.cp_beta)
            zc = cp_evidence(pri, args.cp_mode, args.cp_norm)
            del pri, base

            for spec in specs:
                k, tau = int(spec[0]), float(spec[1])
                e = dr_evidence(sim[c0:c1], val[c0:c1], n_ent, k, tau)
                rp = rank_rules(e, qc, flt, n_rel)
                for rule in ("opt", "avg", "pes"):
                    per_spec[spec][rule].append(rp[rule])
                if spec == specs[0]:
                    rf = rank_rules(b + args.g1 * zc + args.g2 * e, qc, flt, n_rel)
                    for rule in ("opt", "avg", "pes"):
                        acc["fused"][rule].append(rf[rule])
                    tie_stats.setdefault("fused_n_eq", []).append(int(rf["n_eq"].sum()))
                    tie_stats.setdefault("fused_n_eq_max", []).append(int(rf["n_eq"].max()))
                    tie_stats.setdefault("pure_n_eq_max", []).append(int(rp["n_eq"].max()))
            if (c1 % (args.chunk * 8)) == 0 or c1 == n_q:
                print(f"  [chunk] {c1}/{n_q} ({time.perf_counter() - t0:.0f}s)", flush=True)
            del b, zc, e

    label = args.label or f"{args.data.name}/{args.backbone}/{args.split}"
    out = {
        "label": label,
        "data": str(args.data),
        "split": args.split,
        "run": str(args.run),
        "backbone": args.backbone,
        "rank": args.rank,
        "n_q": n_q,
        "q_stride": args.q_stride,
        "filter": f"{flt_name}.pickle via tkg_knn.filtered_ranks, both directions",
        "nb": str(args.nb),
        "cp": {"tau": args.cp_tau, "beta": args.cp_beta, "mode": args.cp_mode, "norm": args.cp_norm},
        "joint": {"g1": args.g1, "g2": args.g2},
        "backbone_mrr": {r: float(np.mean(1.0 / np.concatenate(acc["backbone"][r]))) for r in ("opt", "avg", "pes")},
        "fused_mrr": {r: float(np.mean(1.0 / np.concatenate(acc["fused"][r]))) for r in ("opt", "avg", "pes")},
        "pure_by_spec": {
            f"{int(s[0])}:{s[1]}": {r: float(np.mean(1.0 / np.concatenate(per_spec[s][r]))) for r in ("opt", "avg", "pes")}
            for s in specs
        },
        "tie": {
            "fused_total_ties_with_gold": int(np.sum(tie_stats["fused_n_eq"])),
            "fused_max_ties_single_query": int(np.max(tie_stats["fused_n_eq_max"])),
            "pure_max_ties_single_query": int(np.max(tie_stats["pure_n_eq_max"])),
        },
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[out] {args.out}")
    for r in ("opt", "avg", "pes"):
        print(f"  {r}: backbone={out['backbone_mrr'][r]:.6f} fused={out['fused_mrr'][r]:.6f}")
    for s in specs:
        key = f"{int(s[0])}:{s[1]}"
        row = out["pure_by_spec"][key]
        print(f"  pure {key}: opt={row['opt']:.6f} avg={row['avg']:.6f} pes={row['pes']:.6f}")
    print(f"  ties: fused total={out['tie']['fused_total_ties_with_gold']} "
          f"max/query={out['tie']['fused_max_ties_single_query']}, "
          f"pure max/query={out['tie']['pure_max_ties_single_query']}")


if __name__ == "__main__":
    main()
