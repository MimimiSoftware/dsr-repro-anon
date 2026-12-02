#!/usr/bin/env python3
"""Item 3 (gamma boundary) + item 2 (GDELT three seeds), run on VALID only for
the boundary sweep and VALID+TEST for the seeds.

Queued after `ablation6c` finishes so the two chains never fight for the GPU.
Every combo re-derives its own neighbour cache when the ablation chain has already
deleted it, so this script is self-contained.

usage:  python gamma_and_seeds.py [--only TAG]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("DSR_ROOT", Path(__file__).resolve().parents[2]))
PY = sys.executable
S = ROOT / "code" / "knn"
WORK = ROOT / "work"
OUT = ROOT / "results" / "local"
LOG = WORK / "gamma_seeds.log"

# gamma grid deliberately reaches far past the old boundary (1.0 / 2.0)
GAMMAS = "0.1,0.2,0.3,0.5,0.75,1,1.5,2,3,5,8,12,20,40"

BOUNDARY = {
    "GDELT_TeRDy": ("data/GDELT", "runs/TeRDy_GDELT_seed0", "TeRDy", 6000, "512:0.1", 16),
    "GDELT_TCompoundE": ("data/GDELT", "runs/tcompounde_GDELT_seed0", "TCompoundE", 2000, "256:0.1", 16),
    "ICEWS05-15_TCompoundE": ("data/ICEWS05-15", "runs/tcompounde_ICEWS05-15_seed0", "TCompoundE", 2000, "256:0.05", 1),
    "ICEWS14_TeRDy": ("data/ICEWS14", "runs/TeRDy_ICEWS14_seed0", "TeRDy", 6000, "512:0.05", 1),
}

SEEDS = {
    ("GDELT", "TeRDy", s): (6000, "512:0.1") for s in (0, 1, 2)
}
SEEDS.update({("GDELT", "TCompoundE", s): (2000, "256:0.1") for s in (0, 1, 2)})

G1 = "0,0.5,1,2,5,12,20,40"
G2 = "0,1,3,8,20,40,80,160"


def log(msg):
    line = f"{time.strftime('%F %T')} {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def call(cmd):
    log("[cmd] " + " ".join(str(c) for c in cmd))
    rc = subprocess.call([str(c) for c in cmd])
    if rc != 0:
        log(f"[FAIL rc={rc}]")
    return rc


def ensure_nb(data, run, split, stride, tag):
    nb = WORK / f"nb_{tag}_{split}.npz"
    if nb.exists():
        return nb
    call([PY, "-u", S / "dense_knn_gpu.py", "--data", ROOT / data,
          "--runtime", ROOT / "code/backbone", "--run", ROOT / run,
          "--split", split, "--k", 512, "--q_stride", stride,
          "--cache", nb, "--out", WORK / f"nb_{tag}_{split}", "--stop_after_cache"])
    base = WORK / f"nb_{tag}_{split}.base.npz"
    if base.exists():
        base.unlink()
    return nb


def boundary():
    for tag, (data, run, bb, rank, cfg, stride) in BOUNDARY.items():
        out = OUT / f"gamma_boundary_{tag}.json"
        if out.exists():
            log(f"[skip] boundary {tag}")
            continue
        nb = ensure_nb(data, run, "valid", stride, tag)
        if not nb.exists():
            log(f"[fail] no cache for {tag}")
            continue
        call([PY, "-u", S / "residual_form.py", "--data", ROOT / data,
              "--split", "valid", "--q_stride", stride, "--nb", nb,
              "--configs", cfg, "--gammas", GAMMAS, "--out", out])


def seeds():
    for (ds, bb, seed), (rank, cfg) in sorted(SEEDS.items()):
        tag = f"GD3_{bb}_s{seed}"
        tout = OUT / f"{tag}_test.json"
        if tout.exists():
            log(f"[skip] seeds {tag}")
            continue
        run = f"runs/TeRDy_GDELT_seed{seed}" if bb == "TeRDy" else f"runs/tcompounde_GDELT_seed{seed}"
        k, tau = cfg.split(":")
        for split in ("valid", "test"):
            nb = ensure_nb("data/GDELT", run, split, 16, tag)
            if not nb.exists():
                log(f"[fail] no cache {tag} {split}")
                return
            if split == "valid":
                vout = OUT / f"{tag}_valid.json"
                call([PY, "-u", S / "cp_dr_lean.py", "--data", ROOT / "data/GDELT",
                      "--runtime", ROOT / "code/backbone", "--run", ROOT / run,
                      "--backbone", bb, "--rank", rank, "--split", "valid",
                      "--q_stride", 16, "--dr_configs", cfg,
                      "--g1", G1, "--g2", G2, "--cp_mode", "std", "--cp_norm", "rowsum",
                      "--nb", nb, "--label", f"{tag}_valid", "--out", vout])
        d = json.loads((OUT / f"{tag}_valid.json").read_text())
        p = d["picked"]
        cell = f"{p['g1']:g},{p['g2']:g};{p['g1']:g},0;0,{p['g2']:g}"
        log(f"[pick] {tag} g1={p['g1']:g} g2={p['g2']:g} v1={p['v1']:.6f}")
        nb = WORK / f"nb_{tag}_test.npz"
        call([PY, "-u", S / "cp_dr_lean.py", "--data", ROOT / "data/GDELT",
              "--runtime", ROOT / "code/backbone", "--run", ROOT / run,
              "--backbone", bb, "--rank", rank, "--split", "test",
              "--q_stride", 16, "--dr_configs", cfg, "--cells", cell,
              "--cp_mode", "std", "--cp_norm", "rowsum",
              "--nb", nb, "--label", f"{tag}_test", "--out", tout])
        call([PY, "-u", S / "knn_only.py", "--data", ROOT / "data/GDELT",
              "--split", "test", "--q_stride", 16, "--nb", nb,
              "--configs", cfg, "--out", OUT / f"{tag}_knn_only.json"])
        nb.unlink(missing_ok=True)
        (WORK / f"nb_{tag}_valid.npz").unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    log("=== gamma_boundary + gdelt seeds start ===")
    if args.only in ("", "boundary"):
        boundary()
    if args.only in ("", "seeds"):
        seeds()
    log("GAMMA_SEEDS_DONE")


if __name__ == "__main__":
    main()
