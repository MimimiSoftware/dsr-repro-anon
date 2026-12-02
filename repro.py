#!/usr/bin/env python3
"""End-to-end reproduction driver for the three released protocols.

Everything is one command per stage, resolved against `DSR_ROOT` (the repo root),
so the same script works on Linux and Windows as long as `torch` + `numpy` are
installed and the assets have been unpacked with `scripts/unpack_assets.py`.

Stages
------
`check`   verify data/checkpoint checksums and file sizes, then print the row that
          should come out — no GPU work.
`quick`   ICEWS14 / TeRDy seed0 only (≈4 min on a 3090): scan → grid → TEST.
`table`   the six rows of Table 3 (six combinations x five arms), ≈75 min on a 3090.
`arts`    the extra artifacts the paper cites: γ boundary, pure retrieval, buckets,
          GDELT public-split three seeds, timing breakdown.

Examples
--------
    python repro.py check
    python repro.py quick
    python repro.py table --device cuda:0
    python repro.py arts --only gamma
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("DSR_ROOT", Path(__file__).resolve().parent))
S = ROOT / "code" / "knn"
RT = ROOT / "code" / "backbone"
DATA = ROOT / "data"
RESULTS = ROOT / "results" / "local"

# (dataset, backbone) -> (run dir, TeRDy/TCompoundE rank, DR k:tau chosen on VALID-1)
COMBOS = {
    ("ICEWS14", "TeRDy"): ("TeRDy_ICEWS14_seed0", 6000, "512:0.05"),
    ("ICEWS14", "TCompoundE"): ("tcompounde_ICEWS14_seed0", 2000, "256:0.05"),
    ("ICEWS05-15", "TeRDy"): ("TeRDy_ICEWS05-15_seed0", 8000, "512:0.1"),
    ("ICEWS05-15", "TCompoundE"): ("tcompounde_ICEWS05-15_seed0", 2000, "256:0.05"),
    ("GDELT", "TeRDy"): ("TeRDy_GDELT_seed0", 6000, "512:0.1"),
    ("GDELT", "TCompoundE"): ("tcompounde_GDELT_seed0", 2000, "256:0.1"),
}

# Reference numbers the pipeline must reproduce (TEST filtered MRR, seed0).
EXPECT = {
    ("ICEWS14", "TeRDy"): 0.6465536,
    ("ICEWS14", "TCompoundE"): 0.6282465,
    ("ICEWS05-15", "TeRDy"): 0.6979204,
    ("ICEWS05-15", "TCompoundE"): 0.6585952,
    ("GDELT", "TeRDy"): 0.3276016,
    ("GDELT", "TCompoundE"): 0.2167645,
}

G1 = "0,0.002,0.005,0.02,0.1,0.5,2,5"
G2 = "0,0.1,0.2,0.3,1,3,10,40"
G1_GDELT = "0,0.5,1,2,5,12,20,40"
G2_GDELT = "0,1,3,8,20,40,80,160"
STRIDE = {"ICEWS14": 1, "ICEWS05-15": 1, "GDELT": 16}


def log(msg: str) -> None:
    print(f"[repro] {msg}", flush=True)


def run(cmd: list, logpath: Path | None = None) -> int:
    py = [sys.executable, "-u"] + [str(c) for c in cmd]
    log(" ".join(py))
    if logpath is None:
        return subprocess.call(py)
    logpath.parent.mkdir(parents=True, exist_ok=True)
    with logpath.open("a", encoding="utf-8") as fh:
        fh.write("\n$ " + " ".join(py) + "\n")
        fh.flush()
        return subprocess.call(py, stdout=fh, stderr=subprocess.STDOUT)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- check
def cmd_check(_args) -> int:
    ok = True
    for ds in ("ICEWS14", "ICEWS05-15", "GDELT"):
        d = DATA / ds
        meta_p = d / "metadata_clean.json"
        if not meta_p.exists():
            log(f"missing {meta_p.relative_to(ROOT)} — run scripts/unpack_assets.py")
            ok = False
            continue
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        for split, want in meta["sha256"].items():
            f = d / f"{split}.pickle"
            if not f.exists():
                log(f"MISSING {f.relative_to(ROOT)}")
                ok = False
                continue
            got = sha256(f)
            flag = "ok" if got == want else "MISMATCH"
            ok &= got == want
            log(f"{flag:8s} {ds}/{split}.pickle  {got[:12]}")

    for (ds, bb), (run_name, _rank, _cfg) in COMBOS.items():
        pt = ROOT / "runs" / run_name / "best.pt"
        cf = ROOT / "runs" / run_name / "config.json"
        if not pt.exists() or not cf.exists():
            log(f"MISSING checkpoint runs/{run_name} — unpack the ckpt asset")
            ok = False

    log("reference TEST MRR (seed0) to expect from `quick`/`table`:")
    for (ds, bb), v in EXPECT.items():
        log(f"    {ds:11s} / {bb:10s} {v:.7f}")
    log("check " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


# --------------------------------------------------------------------- one combo
def score_combo(ds: str, bb: str, args) -> dict | None:
    run_name, rank, dr_cfg = COMBOS[(ds, bb)]
    data = DATA / ds
    run_dir = ROOT / "runs" / run_name
    stride = args.q_stride if args.q_stride else STRIDE[ds]
    work = ROOT / "work"
    work.mkdir(parents=True, exist_ok=True)
    tag = f"{ds}_{bb}"
    nb = work / f"repro_{tag}.npz"
    logpath = work / "repro.log"

    if not nb.exists():
        rc = run([S / "dense_knn_gpu.py", "--data", data, "--runtime", RT,
                  "--run", run_dir, "--split", "test", "--k", 512,
                  "--q_stride", stride, "--cache", nb, "--device", args.device,
                  "--out", work / f"repro_{tag}", "--stop_after_cache"], logpath)
        base_npz = work / f"repro_{tag}.base.npz"
        if base_npz.exists():
            base_npz.unlink()
        if rc != 0:
            log(f"[fail] scan {tag} (rc={rc}); see {logpath}")
            return None

    out = RESULTS / f"repro_{tag}_test.json"
    rc = run([S / "cp_dr_lean.py", "--data", data, "--runtime", RT,
              "--run", run_dir, "--rank", rank, "--backbone", bb,
              "--split", "test", "--nb", nb, "--q_stride", stride,
              "--cp_mode", "std", "--cp_norm", "rowsum",
              "--dr_configs", dr_cfg, "--cells", f"{args.g1},{args.g2}",
              "--device", args.device, "--label", f"repro_{tag}", "--out", out], logpath)
    if rc != 0 or not out.exists():
        log(f"[fail] score {tag} (rc={rc}); see {logpath}")
        return None

    d = json.loads(out.read_text(encoding="utf-8"))
    base = d["base"]["all"]
    both = d["picked"]["all"]
    exp = EXPECT.get((ds, bb))
    log(f"{tag:22s} base {base:.7f}  fused {both:.7f}  delta {both - base:+.7f}"
        + (f"   (reference base {exp:.7f}, |diff| {abs(base - exp):.2e})" if exp else ""))
    if nb.exists() and not args.keep_cache:
        nb.unlink()
    return {"tag": tag, "ds": ds, "backbone": bb, "base": base, "both": both,
            "delta": both - base, "json": str(out.relative_to(ROOT))}


# ------------------------------------------------------------------------ stages
def cmd_quick(args) -> int:
    args.g1, args.g2 = "0.005", "0.2"
    return 0 if score_combo("ICEWS14", "TeRDy", args) else 1


TABLE_G = {
    ("ICEWS14", "TeRDy"): ("0.005", "0.2"),
    ("ICEWS14", "TCompoundE"): ("0.02", "2.0"),
    ("ICEWS05-15", "TeRDy"): ("0.02", "0.75"),
    ("ICEWS05-15", "TCompoundE"): ("0.02", "3.0"),
    ("GDELT", "TeRDy"): ("0.5", "20"),
    ("GDELT", "TCompoundE"): ("2", "12"),
}


def cmd_table(args) -> int:
    rows, t0 = [], time.time()
    for ds, bb in COMBOS:
        args.g1, args.g2 = TABLE_G[(ds, bb)]
        r = score_combo(ds, bb, args)
        if r:
            rows.append(r)
    out = RESULTS / "repro_table.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    log(f"wrote {out.relative_to(ROOT)}  ({len(rows)}/6 rows, "
        f"{(time.time() - t0) / 60:.1f} min)")
    return 0 if len(rows) == 6 else 1


def cmd_arts(args) -> int:
    """Auxiliary artifacts. Each step is independent; `--only` selects one."""
    only = args.only
    work = ROOT / "work"
    work.mkdir(parents=True, exist_ok=True)
    logpath = work / "repro.log"
    rc_all = 0

    if only in ("", "gamma"):
        for ds, bb in (("ICEWS14", "TeRDy"), ("ICEWS05-15", "TeRDy")):
            run_name, rank, dr_cfg = COMBOS[(ds, bb)]
            nb = work / f"repro_{ds}_{bb}.npz"
            if not nb.exists():
                run([S / "dense_knn_gpu.py", "--data", DATA / ds, "--runtime", RT,
                     "--run", ROOT / "runs" / run_name, "--split", "test", "--k", 512,
                     "--q_stride", STRIDE[ds], "--cache", nb, "--device", args.device,
                     "--out", work / "repro_gamma", "--stop_after_cache"], logpath)
            rc_all |= run([S / "dr_only.py", "--data", DATA / ds, "--runtime", RT,
                           "--run", ROOT / "runs" / run_name, "--backbone", bb,
                           "--rank", rank, "--split", "test", "--nb", nb,
                           "--device", args.device, "--k", int(dr_cfg.split(":")[0]),
                           "--tau", float(dr_cfg.split(":")[1]),
                           "--gammas", "0.05,0.1,0.2,0.3,0.5,0.75,1,1.5,2",
                           "--label", f"gamma_{ds}_{bb}",
                           "--out", RESULTS / f"repro_gamma_{ds}_{bb}.json"], logpath)

    if only in ("", "pure"):
        for ds, bb in COMBOS:
            run_name, _rank, dr_cfg = COMBOS[(ds, bb)]
            nb = work / f"repro_{ds}_{bb}.npz"
            if not nb.exists():
                log(f"[skip pure] {ds}/{bb}: neighbour cache absent (run `table` first)")
                continue
            rc_all |= run([S / "knn_only.py", "--data", DATA / ds, "--split", "test",
                           "--nb", nb, "--configs", dr_cfg,
                           "--q_stride", STRIDE[ds],
                           "--out", RESULTS / f"repro_pure_{ds}_{bb}.json"], logpath)

    if only in ("", "buckets"):
        for ds, bb in COMBOS:
            run_name, _rank, dr_cfg = COMBOS[(ds, bb)]
            nb = work / f"repro_{ds}_{bb}.npz"
            if not nb.exists():
                log(f"[skip buckets] {ds}/{bb}: neighbour cache absent")
                continue
            g1, g2 = TABLE_G[(ds, bb)]
            rc_all |= run([S / "bucket_ranks.py", "--data", DATA / ds, "--runtime", RT,
                           "--run", ROOT / "runs" / run_name, "--backbone", bb,
                           "--rank", _rank, "--split", "test", "--nb", nb,
                           "--k", int(dr_cfg.split(":")[0]),
                           "--tau", float(dr_cfg.split(":")[1]),
                           "--g1", g1, "--g2", g2,
                           "--q_stride", STRIDE[ds], "--tag", f"repro_{ds}_{bb}",
                           "--device", args.device,
                           "--out", RESULTS / f"repro_buckets_{ds}_{bb}.json"], logpath)

    if only in ("", "timing"):
        for ds, bb in (("ICEWS14", "TeRDy"), ("ICEWS14", "TCompoundE")):
            run_name, _rank, dr_cfg = COMBOS[(ds, bb)]
            rc_all |= run([S / "timing_breakdown.py", "--data", DATA / ds, "--runtime", RT,
                           "--run", ROOT / "runs" / run_name, "--split", "test",
                           "--k", int(dr_cfg.split(":")[0]),
                           "--tau", float(dr_cfg.split(":")[1]),
                           "--g1", TABLE_G[(ds, bb)][0], "--g2", TABLE_G[(ds, bb)][1],
                           "--device", args.device, "--label", f"timing_{ds}_{bb}",
                           "--out", RESULTS / "timing" / f"{ds}_{bb}.json"], logpath)

    log(f"arts done (rc={rc_all}); logs in {logpath.relative_to(ROOT)}")
    return 0 if rc_all == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["check", "quick", "table", "arts"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--q-stride", type=int, default=0,
                    help="override the per-dataset query stride (GDELT defaults to 16)")
    ap.add_argument("--g1", default="0.005")
    ap.add_argument("--g2", default="0.2")
    ap.add_argument("--keep-cache", action="store_true")
    ap.add_argument("--only", default="", choices=["", "gamma", "pure", "buckets", "timing"])
    args = ap.parse_args()
    return {"check": cmd_check, "quick": cmd_quick,
            "table": cmd_table, "arts": cmd_arts}[args.stage](args)


if __name__ == "__main__":
    raise SystemExit(main())
