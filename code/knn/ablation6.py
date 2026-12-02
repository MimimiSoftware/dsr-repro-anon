#!/usr/bin/env python3
"""Six-combination x five-arm ablation (Backbone / CP / DR / CP+DR / pure retrieval).

Combos: {ICEWS14, ICEWS05-15, GDELT(D-clean)} x {TeRDy, TCompoundE}, seed0 first.
One frozen checkpoint per (dataset, backbone, seed) is shared by all five arms.

Difference from the first version: the CP+DR grid runs through `cp_dr_lean.py`,
which recomputes the backbone scores and the CP prior chunk-by-chunk on the GPU
instead of materialising three dense (n_q x n_ent) matrices on disk.  That keeps
peak disk at one neighbour cache per split instead of ~24 GB, which is what made
the first attempt die with ENOSPC on both ICEWS05-15 combos.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("DSR_ROOT", Path(__file__).resolve().parents[2]))
PY = sys.executable
S = ROOT / "code/knn"
WORK = ROOT / "work"
OUT = ROOT / "results/local/ablation6b"
RT = str(ROOT / "code/backbone")

DS = {
    "ICEWS14": (ROOT / "data/ICEWS14", {"TeRDy": 6000, "TCompoundE": 2000}),
    "ICEWS05-15": (ROOT / "data/ICEWS05-15", {"TeRDy": 8000, "TCompoundE": 2000}),
    "GDELT": (ROOT / "data/GDELT", {"TeRDy": 6000, "TCompoundE": 2000}),
}
RUNS = {
    ("ICEWS14", "TeRDy"): ("runs/TeRDy_ICEWS14_seed0", "512:0.05"),
    ("ICEWS14", "TCompoundE"): ("runs/tcompounde_ICEWS14_seed0", "256:0.05"),
    ("ICEWS05-15", "TeRDy"): ("runs/TeRDy_ICEWS05-15_seed0", "512:0.1"),
    ("ICEWS05-15", "TCompoundE"): ("runs/tcompounde_ICEWS05-15_seed0", "256:0.05"),
    ("GDELT", "TeRDy"): ("runs/TeRDy_GDELT_seed0", "512:0.1"),
    ("GDELT", "TCompoundE"): ("runs/tcompounde_GDELT_seed0", "256:0.1"),
}

G1 = "0,0.002,0.005,0.02,0.1,0.5,2,5"
G2 = "0,0.1,0.2,0.3,1,3,10,40"
# GDELT's CP prior is far larger (500 entities, 30-day kernel over 2.3M facts), and
# the earlier D-clean CP+DR run picked g1=12, g2=8 -- above the ICEWS grid, so the
# ICEWS grid would clamp at the boundary and understate the dual-source cell.
G1_GDELT = "0,0.5,1,2,5,12,20,40"
G2_GDELT = "0,1,3,8,20,40,80,160"

# GDELT has ~505k test directions; the published D-clean rows use a deterministic
# stride, so the scan and the scoring must use the *same* stride or the neighbour
# cache row count will not match (cp_dr_lean asserts on it).
STRIDE = {"ICEWS14": (1, 1), "ICEWS05-15": (1, 1), "GDELT": (16, 16)}


def run(cmd, log):
    line = " ".join(str(c) for c in cmd)
    print(f"[cmd] {line}", flush=True)
    with log.open("a", encoding="utf-8") as fh:
        fh.write(f"\n[cmd] {line}\n")
        fh.flush()
        rc = subprocess.call([str(c) for c in cmd], stdout=fh, stderr=subprocess.STDOUT)
    if rc != 0:
        print(f"[fail] rc={rc}: {line}", flush=True)
        with log.open("a", encoding="utf-8") as fh:
            fh.write(f"[fail] rc={rc}\n")
        return False
    return True


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else ""
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    log = WORK / "ablation6c.log"
    t00 = time.time()
    for ds, (data, ranks) in DS.items():
        for bb in ("TeRDy", "TCompoundE"):
            tag = f"{ds}_{bb}"
            if only and only not in tag:
                continue
            tjson = OUT / f"{tag}_test.json"
            kjson = OUT / f"{tag}_knn_only.json"
            if tjson.exists() and kjson.exists():
                print(f"[skip] {tag} already done", flush=True)
                continue
            run_dir, dr_cfgs = RUNS[(ds, bb)]
            rank = ranks[bb]
            print(f"\n===== {tag} {time.strftime('%F %T')} =====", flush=True)
            with log.open("a", encoding="utf-8") as fh:
                fh.write(f"\n===== {tag} {time.strftime('%F %T')} =====\n")

            nbs = {}
            vstride, tstride = STRIDE[ds]
            stride_of = {"valid": vstride, "test": tstride}
            for split in ("valid", "test"):
                nb = WORK / f"abl_{tag}_{split}.npz"
                nbs[split] = nb
                if nb.exists():
                    print(f"[skip] scan {split}", flush=True)
                    continue
                ok = run([PY, "-u", S / "dense_knn_gpu.py", "--data", data,
                          "--runtime", RT, "--run", ROOT / run_dir, "--split", split,
                          "--k", 512, "--q_stride", stride_of[split], "--cache", nb,
                          "--out", WORK / f"abl_{tag}_{split}", "--stop_after_cache"], log)
                b = WORK / f"abl_{tag}_{split}.base.npz"
                if b.exists():
                    b.unlink()
                if not ok:
                    print(f"[abort] scan failed {tag} {split}", flush=True)
                    break

            vjson = OUT / f"{tag}_valid.json"
            if not vjson.exists():
                g1s, g2s = (G1_GDELT, G2_GDELT) if ds == "GDELT" else (G1, G2)
                ok = run([PY, "-u", S / "cp_dr_lean.py", "--data", data, "--runtime", RT,
                          "--run", ROOT / run_dir, "--rank", rank, "--backbone", bb,
                          "--split", "valid", "--nb", nbs["valid"],
                          "--cp_mode", "std", "--cp_norm", "rowsum",
                          "--dr_configs", dr_cfgs, "--q_stride", vstride,
                          "--g1", g1s, "--g2", g2s, "--label", f"{tag}_valid",
                          "--out", vjson], log)
                if not ok:
                    print(f"[abort] valid grid failed {tag}", flush=True)
                    continue

            d = json.loads(vjson.read_text(encoding="utf-8"))
            best, cell, cfg = -9e9, None, None
            for c in d["configs"]:
                for g in c["grid"]:
                    if g["v1"] > best:
                        best, cell, cfg = g["v1"], (g["g1"], g["g2"]), (c["k"], c["tau"])
            g1, g2 = cell
            print(f"[pick] {tag} cfg={cfg} g1={g1} g2={g2} (VALID-1 {best:.7f})", flush=True)
            with log.open("a", encoding="utf-8") as fh:
                fh.write(f"[pick] cfg={cfg} g1={g1} g2={g2} v1={best:.7f}\n")

            cells = f"{g1},{g2};{g1},0;0,{g2}"
            run([PY, "-u", S / "cp_dr_lean.py", "--data", data, "--runtime", RT,
                 "--run", ROOT / run_dir, "--rank", rank, "--backbone", bb,
                 "--split", "test", "--nb", nbs["test"], "--q_stride", tstride,
                 "--cp_mode", "std", "--cp_norm", "rowsum",
                 "--dr_configs", f"{cfg[0]}:{cfg[1]}", "--cells", cells,
                 "--label", f"{tag}_test", "--out", tjson], log)

            run([PY, "-u", S / "knn_only.py", "--data", data, "--split", "test",
                 "--nb", nbs["test"], "--configs", f"{cfg[0]}:{cfg[1]}",
                 "--q_stride", tstride, "--out", kjson], log)

            if tjson.exists() and kjson.exists():
                for p in nbs.values():
                    if p.exists():
                        p.unlink()
                print(f"[free] {tag} neighbour cache removed", flush=True)

    print(f"\nABLATION6B_DONE {time.strftime('%F %T')} elapsed={(time.time()-t00)/60:.1f} min",
          flush=True)
    with log.open("a", encoding="utf-8") as fh:
        fh.write(f"\nABLATION6B_DONE {time.strftime('%F %T')}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
