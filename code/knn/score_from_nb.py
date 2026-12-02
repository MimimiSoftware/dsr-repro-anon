#!/usr/bin/env python3
"""Score (k, tau) kNN configurations from a saved top-m neighbour dump.

The dump written by `dense_knn_retune.py` is saved *before* the neighbours are
sorted, so it is sorted here on load.  Everything is chunked over queries: fusing
the full `n_q x n_ent` matrix in float64 is what blew up on ICEWS05-15
(92,550 x 10,488 -> ~7.8 GB per temporary).

Protocol: `lam` is selected on VALID-V1 only, VALID-V2 is reported.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tkg_knn as T  # noqa: E402


class Acc:
    """1/rank accumulators for the all / V1 / V2 slices."""

    def __init__(self):
        self.s = {k: 0.0 for k in ("all", "v1", "v2")}
        self.c = {k: 0 for k in ("all", "v1", "v2")}

    def add(self, rk, v1_chunk):
        r = 1.0 / rk.astype(np.float64)
        self.s["all"] += float(r.sum())
        self.c["all"] += len(r)
        for key, mask in (("v1", v1_chunk), ("v2", ~v1_chunk)):
            self.s[key] += float(r[mask].sum())
            self.c[key] += int(mask.sum())

    def result(self):
        return {k: self.s[k] / self.c[k] for k in self.s}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", default="valid", choices=["valid", "test"])
    ap.add_argument("--filter", default="auto",
                    choices=list(T.FILTER_CHOICES),
                    help="filtered-eval table; auto = leak-free per split")
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--nb", type=Path, required=True)
    ap.add_argument("--configs", default="256:0.05,256:0.1", help="k:tau pairs")
    ap.add_argument("--lams", default="0.02,0.05,0.1,0.2,0.3,0.5")
    ap.add_argument("--chunk", type=int, default=4000)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dump_ranks", default="", metavar="K:TAU:LAM",
                    help="also save per-query base/fused ranks for this cell")
    ap.add_argument("--q_stride", type=int, default=1,
                    help="must match the stride used for the scan/dump")
    ap.add_argument("--shuffle_values", action="store_true",
                    help="control: permute neighbour VALUES across queries "
                         "(keeps marginals, breaks key->value alignment)")
    args = ap.parse_args()

    train = T.read_split(args.data, "train")
    facts = T.read_split(args.data, args.split)
    n_ent, n_rel, _ = T.infer_sizes(train)
    flt, flt_name = T.load_filter(args.data, args.split, args.filter)
    if args.q_stride > 1:
        facts = facts[:: args.q_stride]
        print(f"[pilot] q_stride={args.q_stride}: {len(facts)} facts", flush=True)
    queries = T.make_queries(facts, n_rel)
    n_q = len(queries)
    n = len(facts)

    nb = np.load(args.nb)
    sim, val = nb["sim"], nb["val"]
    order = np.argsort(-sim, axis=1)
    sim = np.take_along_axis(sim, order, axis=1)
    val = np.take_along_axis(val, order, axis=1)
    print(f"[nb] {sim.shape} sorted, top1 mean={sim[:, 0].mean():.4f}", flush=True)
    if args.shuffle_values:
        vperm = np.random.default_rng(123).permutation(val.shape[0])
        val = val[vperm]
        print("[shuffle] neighbour values permuted across queries", flush=True)
    base = np.load(args.base)["scores"]

    v1f = np.zeros(n, dtype=bool)
    v1f[np.random.default_rng(0).permutation(n)[: n // 2]] = True
    v1q = np.concatenate([v1f, v1f])   # one mask entry per query (both directions)

    lams = [float(x) for x in args.lams.split(",")]
    specs = [tuple(float(x) for x in s.split(":")) for s in args.configs.split(",")]
    t0 = time.perf_counter()

    acc_b = Acc()
    acc_ev = {s: Acc() for s in specs}
    acc_f = {(s, lam): Acc() for s in specs for lam in lams}

    dump = None
    if args.dump_ranks:
        dk, dtau, dlam = (float(x) for x in args.dump_ranks.split(":"))
        dump = {"k": int(dk), "tau": dtau, "lam": dlam,
                "base": [], "fused": []}
        print(f"[dump] will save ranks for k={int(dk)} tau={dtau} lam={dlam}", flush=True)

    for c0 in range(0, n_q, args.chunk):
        c1 = min(c0 + args.chunk, n_q)
        v1c = v1q[c0:c1]
        qc = queries[c0:c1]
        rb = T.filtered_ranks(base[c0:c1], qc, flt, n_rel)
        acc_b.add(rb, v1c)
        if dump is not None:
            dump["base"].append(rb)
        for spec in specs:
            k, tau = int(spec[0]), spec[1]
            logits = sim[c0:c1, :k] / tau
            logits -= logits.max(axis=1, keepdims=True)
            w = np.exp(logits)
            w /= w.sum(axis=1, keepdims=True)
            p = np.zeros((c1 - c0, n_ent), dtype=np.float32)
            np.add.at(p, (np.arange(c1 - c0)[:, None].repeat(k, 1), val[c0:c1, :k]), w)
            acc_ev[spec].add(T.filtered_ranks(p, qc, flt, n_rel), v1c)
            for lam in lams:
                rf = T.filtered_ranks(T.fuse(base[c0:c1], p, lam), qc, flt, n_rel)
                acc_f[(spec, lam)].add(rf, v1c)
                if (dump is not None and k == dump["k"]
                        and abs(tau - dump["tau"]) < 1e-12
                        and abs(lam - dump["lam"]) < 1e-12):
                    dump["fused"].append(rf)
        print(f"  [chunk] {c1}/{n_q} ({time.perf_counter()-t0:.0f}s)", flush=True)

    if dump is not None and dump["fused"]:
        dst = args.out.with_name(args.out.stem + "_ranks.npz")
        np.savez_compressed(dst, base=np.concatenate(dump["base"]),
                            fused=np.concatenate(dump["fused"]),
                            k=dump["k"], tau=dump["tau"], lam=dump["lam"],
                            v1=v1q)
        print(f"[dump] {dst}", flush=True)

    b = acc_b.result()
    print(f"[base] all={b['all']:.6f} v1={b['v1']:.6f} v2={b['v2']:.6f}", flush=True)
    rec = {"dataset": args.data.name, "base": b, "configs": []}
    for spec in specs:
        k, tau = int(spec[0]), spec[1]
        ev = acc_ev[spec].result()
        grid = [{"lam": lam, **acc_f[(spec, lam)].result()} for lam in lams]
        sel = max(grid, key=lambda g: g["v1"])
        row = {"k": k, "tau": tau, "ev": ev, "best_lam": sel["lam"],
               "v1": sel["v1"], "v2": sel["v2"],
               "dV1": sel["v1"] - b["v1"], "dV2": sel["v2"] - b["v2"],
               "grid": grid}
        rec["configs"].append(row)
        print(f"  k={k} tau={tau} ev={ev['all']:.4f} lam*={sel['lam']} "
              f"v1={sel['v1']:.6f} v2={sel['v2']:.6f} "
              f"dV1={row['dV1']:+.6f} dV2={row['dV2']:+.6f}", flush=True)
    args.out.write_text(json.dumps(rec, ensure_ascii=False, indent=2),
                        encoding="utf-8")


if __name__ == "__main__":
    main()