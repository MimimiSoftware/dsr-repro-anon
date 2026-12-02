"""Isolate the effect of the filter table on VALID selection.

`pick_compare.py` compares the legacy and clean *pipelines*, which differ in two
ways at once: the filter table AND the candidate grid.  This script removes the
second difference -- it evaluates the very same grid twice on the same neighbour
cache, changing only `--filter`, so any pick movement is attributable to the
filter alone.

Run it while the neighbour cache still exists (i.e. with `--keep-cache`, or
re-scan once and reuse the .npz for both passes).

Usage:
    python filter_ablation.py --nb../../work/nb_ICEWS14_TeRDy_valid.npz \
        --data ../../data/ICEWS14 --run ../../runs/TeRDy_ICEWS14_seed0 \
        --backbone TeRDy --rank 6000 --configs 256:0.05,512:0.05,512:0.1 \
        --out ../../results/local/filter_ablation/ICEWS14_TeRDy.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ARMS = ("cp", "dr", "both", "pure")


def run(clean_eval: Path, nb: Path, args, filt: str, out: Path) -> dict:
    cmd = [sys.executable, str(clean_eval),
           "--data", str(args.data), "--runtime", str(args.runtime),
           "--run", str(args.run), "--rank", str(args.rank),
           "--backbone", args.backbone, "--split", "valid",
           "--nb", str(nb), "--filter", filt,
           "--configs", args.configs, "--q_stride", str(args.q_stride),
           "--chunk", str(args.chunk), "--device", args.device,
           "--label", f"{args.label}_{filt}", "--out", str(out)]
    print("[run]", " ".join(cmd[1:6]), "... --filter", filt, flush=True)
    subprocess.run(cmd, check=True)
    return json.loads(out.read_text(encoding="utf-8"))


def key(p: dict) -> tuple:
    return (int(p.get("k", 0)), round(float(p.get("tau", 0.0)), 6),
            round(float(p.get("g1", 0.0)), 6), round(float(p.get("g2", 0.0)), 6))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nb", required=True, type=Path)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--runtime", type=Path, default=Path("../../code/backbone"))
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--backbone", required=True,
                    choices=["TeRDy", "TCompoundE"])
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--configs", default="256:0.05,512:0.05,512:0.1")
    ap.add_argument("--q_stride", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--label", default="filtabl")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--clean-eval", type=Path,
                    default=Path(__file__).resolve().parent / "clean_eval.py")
    args = ap.parse_args(argv)

    tmp = Path(tempfile.mkdtemp())
    a = run(args.clean_eval, args.nb, args, "to_skip", tmp / "legacy.json")
    b = run(args.clean_eval, args.nb, args, "validation_filter", tmp / "clean.json")
    # the auto table for split=valid *is* validation_filter, so b is the clean arm

    row = {"label": args.label, "nb": str(args.nb), "configs": args.configs,
           "arms": {}}
    moved = []
    for arm in ARMS:
        pa, pb = a["picks"].get(arm), b["picks"].get(arm)
        if not (pa and pb):
            continue
        same = key(pa) == key(pb)
        row["arms"][arm] = {"legacy": pa, "clean": pb, "same_cfg": same,
                            "d_v1": pb["v1"] - pa["v1"],
                            "d_all": pb["all"] - pa["all"]}
        if not same:
            moved.append(arm)
    row["moved_arms"] = moved
    # did the VALID-1 winner among the single sources change?
    def best(d):
        cand = [x for x in ("cp", "dr", "pure") if x in d["picks"]]
        return max(cand, key=lambda x: d["picks"][x]["v1"]) if cand else None
    row["best_single_legacy"] = best(a)
    row["best_single_clean"] = best(b)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(row, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    print(f"\n[{args.label}] moved arms: {moved or 'none'}; "
          f"best single {row['best_single_legacy']} -> {row['best_single_clean']}")
    for arm, v in row["arms"].items():
        print(f"  {arm:5s} cfg {'same' if v['same_cfg'] else 'MOVED'} "
              f"dV1 {v['d_v1']:+.6f} dAll {v['d_all']:+.6f}")
    print(f"[out] {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
