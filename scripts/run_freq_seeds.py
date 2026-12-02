"""Run the frequency-ablation table (tab:freq) for seeds 1 and 2, locally.

The paper's tab:freq currently only has seed0.  The data for seeds 1/2 requires re-scoring
each backbone (CP evidence is built from the backbone's own scores), which is why it needs a
GPU.  The rented 3090 is busy with the D-clean full run, so this drives the local 4060.

Protocol copied from the existing seed0 artefacts (`results/local/freqbase/<ds>_<bb>_{valid,test}.json`):
  filter  : to_skip.pickle, both directions
  q_stride: 16 for GDELT, 1 for ICEWS14 / ICEWS05-15
  variants: cp_default:30:64, cp_flat:1e9:0, cp_flat_beta:1e9:64, cp_notime_bonus_off:30:0
  g1 grid : 0,0.002,0.005,0.02,0.1,0.5,2,5
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("DSR_ROOT", Path(__file__).resolve().parents[1]))

COMBOS = [
    # dataset dir, run dir template, backbone, rank, q_stride
    ("ICEWS14", "TeRDy_ICEWS14_seed{s}", "TeRDy", 6000, 1),
    ("ICEWS14", "tcompounde_ICEWS14_seed{s}", "TCompoundE", 2000, 1),
    ("ICEWS05-15", "TeRDy_ICEWS05-15_seed{s}", "TeRDy", 8000, 1),
    ("ICEWS05-15", "tcompounde_ICEWS05-15_seed{s}", "TCompoundE", 2000, 1),
    ("GDELT", "TeRDy_GDELT_seed{s}", "TeRDy", 6000, 16),
    ("GDELT", "tcompounde_GDELT_seed{s}", "TCompoundE", 2000, 16),
]

VARIANTS = "cp_default:30:64,cp_flat:1e9:0,cp_flat_beta:1e9:64,cp_notime_bonus_off:30:0"
G1 = "0,0.002,0.005,0.02,0.1,0.5,2,5"


def main() -> int:
    seeds = [int(s) for s in (sys.argv[1:] or ["1", "2"])]
    out_dir = ROOT / "results" / "local" / "freqbase"
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    for seed in seeds:
        for ds, run_t, bb, rank, stride in COMBOS:
            run = ROOT / "runs" / run_t.format(s=seed)
            if not (run / "best.pt").exists():
                print(f"[skip] {run} best.pt missing", flush=True)
                continue
            for split in ("valid", "test"):
                tag = f"{ds}_{bb}_s{seed}"
                out = out_dir / f"{tag}_{split}.json"
                if out.exists():
                    print(f"[skip] {out.name} exists", flush=True)
                    continue
                cmd = [
                    sys.executable, str(ROOT / "code" / "knn" / "cp_only.py"),
                    "--data", str(ROOT / "data" / ds),
                    "--runtime", str(ROOT / "code" / "backbone"),
                    "--run", str(run),
                    "--backbone", bb,
                    "--rank", str(rank),
                    "--split", split,
                    "--q_stride", str(stride),
                    "--variants", VARIANTS,
                    "--g1", G1,
                    "--device", "cuda:0",
                    "--label", tag,
                    "--out", str(out),
                ]
                t0 = time.time()
                print(f"=== {tag} {split} ===", flush=True)
                r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
                tail = (r.stdout or "").strip().splitlines()[-4:]
                for line in tail:
                    print("   " + line, flush=True)
                if r.returncode != 0:
                    print(f"[fail] rc={r.returncode}\n{(r.stderr or '')[-800:]}", flush=True)
                else:
                    print(f"[ok] {tag} {split} in {time.time() - t0:.0f}s", flush=True)
    print(f"FREQ_S12_DONE total {(time.time() - t_all) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())