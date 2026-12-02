"""Build every per-seed TEST neighbour cache locally and run the agreement buckets.

The agreement buckets need `val[:, 0]` (the top-1 near neighbour) per query.
Everything else -- n_cp_hist, cp_top, the four arms' ranks -- is model-free or
already dumped, so the cache is the only thing that has to be rebuilt per seed.

On a laptop 4060 the default chunking OOMs on ICEWS05-15 (7,920 / 8,188 MiB).
`--store-chunk 4000 --q-chunk 4096` brings it to ~473 s, so the whole table can
be produced here instead of uploading 2.29 GiB of checkpoints.

Caches and .base.npz files are deleted right after each combo so the disk never
holds more than one ICEWS05-15 cache at a time.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

PY = sys.executable
OUT = Path("work/agreement")
NB = Path("work/agr_nb")

# (dataset, backbone label, run dir stem, dump suffix)
COMBOS = [
    ("ICEWS14", "TeRDy", "TeRDy_ICEWS14", ""),
    ("ICEWS14", "TeRDy", "TeRDy_ICEWS14", "_s1"),
    ("ICEWS14", "TeRDy", "TeRDy_ICEWS14", "_s2"),
    ("ICEWS14", "TCompoundE", "tcompounde_ICEWS14", ""),
    ("ICEWS14", "TCompoundE", "tcompounde_ICEWS14", "_s1"),
    ("ICEWS14", "TCompoundE", "tcompounde_ICEWS14", "_s2"),
    ("ICEWS05-15", "TeRDy", "TeRDy_ICEWS05-15", ""),
    ("ICEWS05-15", "TeRDy", "TeRDy_ICEWS05-15", "_s1"),
    ("ICEWS05-15", "TeRDy", "TeRDy_ICEWS05-15", "_s2"),
    ("ICEWS05-15", "TCompoundE", "tcompounde_ICEWS05-15", ""),
    ("ICEWS05-15", "TCompoundE", "tcompounde_ICEWS05-15", "_s1"),
    ("ICEWS05-15", "TCompoundE", "tcompounde_ICEWS05-15", "_s2"),
    ("GDELT", "TeRDy", "TeRDy_GDELT", ""),
    ("GDELT", "TeRDy", "TeRDy_GDELT", "_s1"),
    ("GDELT", "TeRDy", "TeRDy_GDELT", "_s2"),
    ("GDELT", "TCompoundE", "tcompounde_GDELT", ""),
    ("GDELT", "TCompoundE", "tcompounde_GDELT", "_s1"),
    ("GDELT", "TCompoundE", "tcompounde_GDELT", "_s2"),
]

STRIDE = {"GDELT": 16}
# Backbone rank, needed only when the run's config.json is missing it.
RANK = {"ICEWS14": 6000, "ICEWS05-15": 8000, "GDELT": 6000}


def run(cmd: list[str], tag: str) -> bool:
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    dt = time.perf_counter() - t0
    if r.returncode != 0:
        print(f"[FAIL] {tag} after {dt:.0f}s\n{r.stdout[-1500:]}\n{r.stderr[-2000:]}")
        return False
    tail = [ln for ln in (r.stdout or "").splitlines() if ln.strip()][-1:]
    print(f"[ok] {tag} {dt:.0f}s | {tail[0] if tail else ''}", flush=True)
    return True


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    NB.mkdir(parents=True, exist_ok=True)
    only = sys.argv[1] if len(sys.argv) > 1 else ""
    results = {}
    for ds, bb, stem, suf in COMBOS:
        tag = f"{ds}_{bb}{suf}"
        if only and only not in tag:
            continue
        out = OUT / f"{tag}.json"
        if out.exists():
            print(f"[skip] {tag} (have {out.name})")
            results[tag] = json.loads(out.read_text(encoding="utf-8"))
            continue
        seed_no = suf.replace("_s", "") if suf else "0"
        run_dir = f"runs/{stem}_seed{seed_no}"
        nb = NB / f"{tag}_nb.npz"
        stride = STRIDE.get(ds, 1)
        ok = run([
            PY, "code/knn/dense_knn_gpu.py",
            "--data", f"data/{ds}", "--runtime", "code/backbone",
            "--run", run_dir, "--split", "test", "--k", "512",
            "--q_stride", str(stride), "--store-chunk", "4000", "--q-chunk", "4096",
            "--stop_after_cache", "--cache", str(nb),
            "--out", str(NB / f"{tag}_scan.json"),
        ], f"cache {tag}")
        if not ok:
            continue
        suffix_arg = ["--suffix", suf] if suf else []
        ok = run([
            PY, "scripts/agreement_from_nb.py",
            "--ds", ds, "--bb", bb, *suffix_arg,
            "--nb", str(nb), "--out", str(out),
        ], f"buckets {tag}")
        for p in (nb, NB / f"{tag}_scan.json", NB / f"{tag}_scan.base.npz"):
            p.unlink(missing_ok=True)
        if ok:
            results[tag] = json.loads(out.read_text(encoding="utf-8"))
    Path("work/v8_agreement.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"\n[out] work/v8_agreement.json  ({len(results)} combos)")


if __name__ == "__main__":
    main()
