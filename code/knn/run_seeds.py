#!/usr/bin/env python3
"""Multi-seed driver for the dense-key kNN fusion.

For every (dataset, seed) it runs the two stages that matter:

  1. `dense_knn_stream.py --stop_after_cache`  -> neighbour cache + backbone
     scores on VALID and on TEST (the expensive step; the scan is O(n_q * N_train)).
  2. `score_from_nb.py` -> kNN vote, fusion grid, filtered MRR.

Protocol enforced here, because getting it wrong is how the 2026-11-06 numbers
went bad:

  * lambda (and the k/tau grid) is selected on the VALID first half only
    (`--lams` on VALID, read `best_lam`), then TEST is scored at that single
    lambda — never at TEST's own argmax.
  * the scan cache is reused across stages, so re-running with another lambda
    costs seconds.
  * `dense_knn_stream` refuses to continue on VALID unless the checkpoint
    reproduces its own recorded MRR (its built-in n_rel guard).

Example
-------
python run_seeds.py --data ICEWS14 --runs-root runs --seeds 0,1,2 \
    --runtime code/backbone --configs 256:0.05
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(cmd, log: Path):
    log.parent.mkdir(parents=True, exist_ok=True)
    print("  $", " ".join(str(c) for c in cmd), flush=True)
    with log.open("a", encoding="utf-8") as fh:
        fh.write("\n$ " + " ".join(str(c) for c in cmd) + "\n")
        fh.flush()
        p = subprocess.run([str(c) for c in cmd], stdout=fh,
                           stderr=subprocess.STDOUT)
    if p.returncode != 0:
        tail = log.read_text(encoding="utf-8", errors="replace")[-1500:]
        raise SystemExit(f"command failed ({p.returncode}); tail of {log}:\n{tail}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True,
                    help="dataset name under data/, e.g. ICEWS14")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--run-prefix", default="TeRDy",
                    help="run dir = <runs-root>/<prefix>_<data>_seed<seed>")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--runtime", default="code/backbone")
    ap.add_argument("--work", default="work")
    ap.add_argument("--out-dir", default="results/local")
    ap.add_argument("--k", type=int, default=512, help="neighbours kept by scan")
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--configs", default="256:0.05",
                    help="k:tau grid for the vote, comma separated")
    ap.add_argument("--lams", default="0.02,0.05,0.1,0.2,0.3,0.5")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--cleanup", action="store_true",
                    help="delete the base-score npz after each split is scored "
                         "(it is the multi-GB one; the nb cache is kept)")
    ap.add_argument("--splits", default="valid,test")
    args = ap.parse_args()

    data = Path(args.data_root) / args.data
    work = Path(args.work)
    out_dir = Path(args.out_dir)
    work.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [s.strip() for s in args.seeds.split(",") if s.strip()]
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    rows = []
    for seed in seeds:
        run_dir = Path(args.runs_root) / f"{args.run_prefix}_{args.data}_seed{seed}"
        if not (run_dir / "best.pt").exists():
            raise SystemExit(f"missing checkpoint: {run_dir/'best.pt'}")
        tag = f"{args.data}_seed{seed}"
        log = out_dir / f"run_{tag}.log"
        rec = {"dataset": args.data, "seed": int(seed)}
        lam = None
        for split in splits:
            nb = work / f"nb_{tag}_{split}_m{args.k}.npz"
            base_out = work / f"base_{tag}_{split}"
            base_npz = base_out.with_suffix(".base.npz")
            stream_json = work / f"scan_{tag}_{split}.json"
            if not (args.skip_existing and nb.exists() and base_npz.exists()):
                cmd = [args.python, str(HERE / "dense_knn_stream.py"),
                       "--data", data, "--runtime", args.runtime,
                       "--run", run_dir, "--split", split,
                       "--k", args.k, "--tau", args.tau,
                       "--cache", nb, "--out", base_out, "--stop_after_cache"]
                run(cmd, log)
            lams = args.lams if (split == "valid" or lam is None) else f"{lam}"
            out_json = work / f"score_{tag}_{split}.json"
            cmd = [args.python, str(HERE / "score_from_nb.py"),
                   "--data", data, "--split", split, "--base", base_npz,
                   "--nb", nb, "--configs", args.configs, "--lams", lams,
                   "--out", out_json]
            if split == "test" and lam is not None:
                # score_from_nb writes <out>_ranks.npz next to the json
                cfg_parts = args.configs.split(",")[0].split(":")
                cmd += ["--dump_ranks",
                        f"{cfg_parts[0]}:{cfg_parts[1]}:{lam}"]
            run(cmd, log)
            if args.cleanup and base_npz.exists():
                base_npz.unlink()
            d = json.loads(out_json.read_text(encoding="utf-8"))
            cfg = d["configs"][0]
            if split == "valid":
                lam = float(cfg["best_lam"])
                rec.update({"valid_base": d["base"]["all"],
                            "valid_lam": lam,
                            "valid_v1_delta": cfg["dV1"],
                            "valid_v2_delta": cfg["dV2"]})
                print(f"[{tag}] VALID base={d['base']['all']:.6f} "
                      f"lam*={lam:g} dV1={cfg['dV1']:+.6f} "
                      f"dV2={cfg['dV2']:+.6f}", flush=True)
            else:
                row = next(g for g in cfg["grid"]
                           if abs(g["lam"] - lam) < 1e-12)
                rec.update({"test_base": d["base"]["all"],
                            "test_fused": row["all"],
                            "test_delta": row["all"] - d["base"]["all"]})
                print(f"[{tag}] TEST  base={d['base']['all']:.6f} "
                      f"fused={row['all']:.6f} "
                      f"Δ={row['all'] - d['base']['all']:+.6f} "
                      f"(lam={lam:g})", flush=True)
        rows.append(rec)

    summary = {"dataset": args.data, "k": args.k, "tau": args.tau,
               "configs": args.configs, "lams": args.lams, "rows": rows}
    if rows and all("test_delta" in r for r in rows):
        ds = [r["test_delta"] for r in rows]
        base = [r["test_base"] for r in rows]
        fused = [r["test_fused"] for r in rows]
        mean = sum(ds) / len(ds)
        var = sum((x - mean) ** 2 for x in ds) / max(len(ds) - 1, 1)
        summary["mean"] = {
            "n_seeds": len(ds),
            "base": sum(base) / len(base),
            "fused": sum(fused) / len(fused),
            "delta": mean,
            "delta_std": var ** 0.5,
            "all_positive": all(x > 0 for x in ds),
        }
        print(f"\n[{args.data}] {len(ds)} seeds: base={summary['mean']['base']:.6f} "
              f"fused={summary['mean']['fused']:.6f} "
              f"Δ={mean:+.6f} ± {var ** 0.5:.6f} "
              f"(all>0: {summary['mean']['all_positive']})")
    out = out_dir / f"summary_{args.data}.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"[out] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())