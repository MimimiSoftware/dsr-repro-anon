"""Residual injection vs probability interpolation, evaluated on the *main* batch.

For one (data, backbone, checkpoint) pair and one frozen (K, tau) retrieval setting,
scan

    residual        F(o) = b(o) + g * log max(p_DR(o), eps)
    interpolation   F(o) = log( (1 - lam) * softmax(b)(o) + lam * p_DR(o) )

and report filtered MRR for every grid point, using the same filter table and query
set as the main tables.  This replaces the earlier numbers that had been computed on
the ``knn_method`` cache batch (different backbone checkpoints).

Usage
-----
python scripts/form_compare_main.py --data data/ICEWS14 --runtime code/backbone \
    --run runs/TeRDy_ICEWS14_seed0 --backbone TeRDy --rank 6000 \
    --nb work/tie14_TeRDy_nb.npz --k 512 --tau 0.05 \
    --out results/local/review/form_main_ICEWS14_TeRDy.json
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
from cp_dr_lean import dr_evidence, log_softmax  # noqa: E402

GAMMAS = "0.05,0.1,0.2,0.3,0.5,0.75,1.0,1.5,2.0,3.0"
LAMS = "0.02,0.05,0.1,0.2,0.3,0.5,0.75,1.0"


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
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--tau", type=float, required=True)
    ap.add_argument("--gammas", default=GAMMAS)
    ap.add_argument("--lams", default=LAMS)
    ap.add_argument("--q_stride", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--label", default=None)
    ap.add_argument("--out", type=Path, required=True)
    return ap.parse_args()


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

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = build_backbone(args.backbone, sizes, args.rank)
    model.load_state_dict(torch.load(args.run / "best.pt", map_location=dev))
    model = model.to(dev).eval()
    with torch.no_grad():
        rhs_all = model.get_rhs(0, n_ent)

    nb = np.load(args.nb)
    sim, val = nb["sim"], nb["val"]
    order = np.argsort(-sim, axis=1)
    sim = np.take_along_axis(sim, order, axis=1)
    val = np.take_along_axis(val, order, axis=1)
    assert len(sim) == n_q, f"nb rows {len(sim)} != n_q {n_q}"

    gammas = [float(x) for x in args.gammas.split(",")]
    lams = [float(x) for x in args.lams.split(",")]
    res = {g: 0.0 for g in gammas}
    itp = {l: 0.0 for l in lams}
    base_mrr = 0.0
    t0 = time.perf_counter()

    with torch.no_grad():
        for c0 in range(0, n_q, args.chunk):
            c1 = min(c0 + args.chunk, n_q)
            qc = queries[c0:c1]
            ex = torch.from_numpy(qc.astype("int64")).to(dev)
            base = (model.get_queries(ex) @ rhs_all).float().cpu().numpy()
            base_mrr += float(np.sum(1.0 / T.filtered_ranks(base, qc, flt, n_rel)))

            b = log_softmax(base)
            pb = np.exp(b)
            e = dr_evidence(sim[c0:c1], val[c0:c1], n_ent, args.k, args.tau)
            pdr = np.exp(e)

            for g in gammas:
                s = b + g * e
                res[g] += float(np.sum(1.0 / T.filtered_ranks(s, qc, flt, n_rel)))
            for lam in lams:
                p = np.maximum((1.0 - lam) * pb + lam * pdr, 1e-12)
                s = np.log(p)
                itp[lam] += float(np.sum(1.0 / T.filtered_ranks(s, qc, flt, n_rel)))
            del base, b, pb, e, pdr
            if (c1 % (args.chunk * 8)) == 0 or c1 == n_q:
                print(f"  [chunk] {c1}/{n_q} ({time.perf_counter() - t0:.0f}s)", flush=True)

    res = {k: v / n_q for k, v in res.items()}
    itp = {k: v / n_q for k, v in itp.items()}
    base_mrr /= n_q
    g_best = max(res, key=res.get)
    l_best = max(itp, key=itp.get)
    label = args.label or f"{args.data.name}/{args.backbone}"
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
        "k": args.k,
        "tau": args.tau,
        "base": base_mrr,
        "residual": {str(k): v for k, v in res.items()},
        "interp": {str(k): v for k, v in itp.items()},
        "best_residual": {"g": g_best, "mrr": res[g_best], "delta": res[g_best] - base_mrr},
        "best_interp": {"lam": l_best, "mrr": itp[l_best], "delta": itp[l_best] - base_mrr},
        "residual_minus_interp": res[g_best] - itp[l_best],
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[out] {args.out}")
    print(f"  base={base_mrr:.6f}  residual g={g_best} -> {res[g_best]:.6f} "
          f"({res[g_best] - base_mrr:+.6f})  interp lam={l_best} -> {itp[l_best]:.6f} "
          f"({itp[l_best] - base_mrr:+.6f})  diff={res[g_best] - itp[l_best]:+.6f}")


if __name__ == "__main__":
    main()
