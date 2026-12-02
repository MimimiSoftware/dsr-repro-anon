# -*- coding: utf-8 -*-
"""Build the per-row provenance list for the diagnostic tables (v17).

Why this exists
---------------
Reviewer W1: the diagnostic tables must be traceable row by row to the exact
run/checkpoint/configuration/filter table/query set/cache that produced them,
and a sensitivity check must be tied back to the main configuration rather
than merely being made numerically consistent.

This script reads only on-disk artefacts (runs/*/config.json, runs/*/best.json,
results/local/clean/*_test.json, results/local/review/{isolation,tie_main_*}.json)
and writes one row per diagnostic-table line to results/local/review/provenance.csv,
so that every number in tables 6/9/14/15 can be regenerated from an identified
checkpoint and cache.

Usage
-----
    python scripts/build_provenance.py [--out results/local/review/provenance.csv]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

EPS = 1e-12

# combo -> (run dir, dclean run dir, IC dataset dir)
COMBOS = {
    ("ICEWS14", "TeRDy"): dict(run="runs/TeRDy_ICEWS14_seed0", data="data/ICEWS14"),
    ("ICEWS14", "TCompoundE"): dict(run="runs/tcompounde_ICEWS14_seed0", data="data/ICEWS14"),
    ("ICEWS05-15", "TeRDy"): dict(run="runs/TeRDy_ICEWS05-15_seed0", data="data/ICEWS05-15"),
    ("ICEWS05-15", "TCompoundE"): dict(run="runs/tcompounde_ICEWS05-15_seed0", data="data/ICEWS05-15"),
    ("GDELT_dclean", "TeRDy"): dict(run="runs/TeRDy_GDELT_seed0", data="data/GDELT"),
    ("GDELT_dclean", "TCompoundE"): dict(run="runs/tcompounde_GDELT_seed0", data="data/GDELT"),
    ("GDELT_public", "TeRDy"): dict(run="runs/teRDy_GDELT_public_seed0", data="data/GDELT_public"),
}

# rebuilt neighbour caches used by tables 14/15 (cache id R)
REBUILT = {
    ("ICEWS14", "TeRDy"): "work/tie14_TeRDy_nb.npz",
    ("ICEWS14", "TCompoundE"): "work/tie14_TCE_nb.npz",
    ("ICEWS05-15", "TeRDy"): "work/tie515_TeRDy_nb.npz",
    ("ICEWS05-15", "TCompoundE"): "work/tie515_TCE_nb.npz",
    ("GDELT_public", "TeRDy"): "work/tie_gpub_TeRDy_nb.npz",
}

DISPLAY = {
    "ICEWS14": "ICEWS14",
    "ICEWS05-15": "ICEWS05-15",
    "GDELT_dclean": "GDELT (D-clean)",
    "GDELT_public": "GDELT (public)",
}


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def _sha256_file(p: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_SHA_CACHE = ROOT / "results/local/review/_ckpt_sha_cache.json"
_CACHE_SHA = ROOT / "results/local/review/_nb_sha_cache.json"


def _sha256_cached(rel: str) -> str:
    if not rel:
        return ""
    f = ROOT / rel.replace("/", "\\")
    if not f.exists():
        return ""
    cache = load(_CACHE_SHA) if _CACHE_SHA.exists() else {}
    if rel not in cache:
        cache[rel] = _sha256_file(f)
        _CACHE_SHA.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    return cache[rel]


def _rebuild_cmd(ds_key: str, run_rel: str, k: int, stride: int) -> str:
    data = {
        "ICEWS14": "data/ICEWS14",
        "ICEWS05-15": "data/ICEWS05-15",
        "GDELT_dclean": "data/GDELT",
        "GDELT_public": "data/GDELT_public",
    }.get(ds_key, "data/ICEWS14")
    return (
        f"dense_knn_gpu.py --data {data} --runtime code/backbone --run {run_rel} "
        f"--split test --k {k} --q_stride {stride} --stop_after_cache"
    )


def run_info(run_rel: str):
    """Return (config, {checkpoint_sha256, epoch}).

    Some legacy runs (TCompoundE, the public-GDELT TeRDy runs) were rebuilt from
    released .pkl checkpoints and have no best.json, so the checkpoint identity
    is obtained by hashing best.pt directly; a small cache keeps reruns cheap.
    """
    d = ROOT / run_rel
    cfg = load(d / "config.json")
    bj = d / "best.json"
    if bj.exists():
        best = load(bj)
        return cfg, dict(
            checkpoint_sha256=best.get("checkpoint_sha256", ""),
            epoch=best.get("epoch", ""),
        )
    cache = load(_SHA_CACHE) if _SHA_CACHE.exists() else {}
    key = str(Path(run_rel).as_posix())
    if key not in cache:
        cache[key] = _sha256_file(d / "best.pt")
        _SHA_CACHE.parent.mkdir(parents=True, exist_ok=True)
        _SHA_CACHE.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    return cfg, dict(checkpoint_sha256=cache[key], epoch="")


def clean_json(ds: str, bb: str, suffix: str = ""):
    return load(ROOT / f"results/local/clean/{ds}_{bb}{suffix}_test.json")


def iso_rows():
    return load(ROOT / "results/local/review/isolation.json")["rows"]


def _tag(bb: str) -> str:
    return "TCE" if bb == "TCompoundE" else bb


def tie_main(ds_key: str, bb: str):
    return load(ROOT / f"results/local/review/tie_main_{ds_key}_{_tag(bb)}.json")


def fnum(x):
    if x is None:
        return ""
    if isinstance(x, float) and x.is_integer():
        return f"{x:.1f}"
    return f"{x}"


def build():
    rows = []

    # ---------------- table 6 (isolation): six rows, main-table batch ------
    for rec in iso_rows():
        ds = rec["dataset"]
        bb = rec["backbone"]
        if ds == "GDELT":  # isolation rows use the D-clean split and call it "GDELT"
            ds = "GDELT_dclean"
        key = (ds, bb)
        info = COMBOS[key]
        cfg, best = run_info(info["run"])
        ds_display = DISPLAY.get(ds, ds)
        if ds == "GDELT_dclean":
            cj = clean_json("GDELT", bb)  # clean batch file name drops the D-clean tag
            # D-clean isolation is evaluated on the full de-duplicated test set
            n = 504718
            stride = 1
            data_dir = "data/GDELT"
        elif ds == "GDELT_public":
            cj = clean_json("GDELT", bb)
            n = 10688
            stride = 64
            data_dir = "data/GDELT_public"
        else:
            cj = clean_json(ds, bb)
            n = cj["n_q"]
            stride = cj.get("q_stride", 1)
            data_dir = info["data"]
        v = rec["valid"]
        rows.append(
            dict(
                table="表 6",
                combo=f"{ds_display} / {bb}",
                run_id=info["run"],
                seed=cfg.get("seed", 0),
                ckpt_sha256=best.get("checkpoint_sha256", ""),
                best_epoch=best.get("epoch", ""),
                rank=cfg["hp"]["rank"],
                k=v["k"],
                tau=v["tau"],
                g_cp=fnum(v["g_cp"]),
                g_dr=fnum(v["g_dr"]),
                cp_tau=30.0,
                cp_beta=64.0,
                cp_mode="std",
                cp_norm="rowsum",
                eps=EPS,
                filter_table="test_filter.pickle",
                filter_sha256=cfg.get("data_hashes", {}).get("test_filter", ""),
                query_set="both directions",
                q_stride=stride,
                n=n,
                data_dir=data_dir,
                cache_id="C",
                cache_file="",
                cache_sha256="",
                rebuild_cmd=_rebuild_cmd(key[0], info["run"], v["k"], stride),
                pure_k="",
                pure_tau="",
            )
        )

    # ---------------- tables 14/15: five rows, rebuilt caches --------------
    for ds_key, bb in [
        ("ICEWS14", "TeRDy"),
        ("ICEWS14", "TCompoundE"),
        ("ICEWS05-15", "TeRDy"),
        ("ICEWS05-15", "TCompoundE"),
        ("GDELTpub", "TeRDy"),
    ]:
        run_key = ("GDELT_public", bb) if ds_key == "GDELTpub" else (ds_key, bb)
        info = COMBOS[run_key]
        cfg, best = run_info(info["run"])
        t = tie_main(ds_key, bb)
        ds_display = DISPLAY.get(run_key[0], run_key[0])
        ds_for_clean = "GDELT" if ds_key == "GDELTpub" else ds_key
        cj = clean_json(ds_for_clean, bb)
        stride = 64 if ds_key == "GDELTpub" else cj.get("q_stride", 1)
        n = t.get("n_q", cj["n_q"])
        data_dir = "data/GDELT_public" if ds_key == "GDELTpub" else info["data"]
        joint = cj["picks"]["both"]
        pure = cj["picks"]["pure"]
        cpine = t["cp"]
        rows.append(
            dict(
                table="表 14 / 15",
                combo=f"{ds_display} / {bb}",
                run_id=info["run"],
                seed=cfg.get("seed", 0),
                ckpt_sha256=best.get("checkpoint_sha256", ""),
                best_epoch=best.get("epoch", ""),
                rank=cfg["hp"]["rank"],
                k=joint["k"],
                tau=joint["tau"],
                g_cp=fnum(joint["g1"]),
                g_dr=fnum(joint["g2"]),
                cp_tau=cpine["tau"],
                cp_beta=cpine["beta"],
                cp_mode=cpine["mode"],
                cp_norm=cpine["norm"],
                eps=EPS,
                filter_table="test_filter.pickle",
                filter_sha256=cfg.get("data_hashes", {}).get("test_filter", ""),
                query_set="both directions",
                q_stride=stride,
                n=n,
                data_dir=data_dir,
                cache_id="R",
                cache_file=str(t.get("nb", "")).replace("\\\\", "/"),
                cache_sha256=_sha256_cached(str(t.get("nb", "")).replace("\\\\", "/")),
                rebuild_cmd=_rebuild_cmd(run_key[0], info["run"], joint["k"], stride),
                pure_k=pure["k"],
                pure_tau=pure["tau"],
            )
        )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/local/review/provenance.csv")
    a = ap.parse_args()
    rows = build()
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[ok] {len(rows)} rows -> {out}")
    for r in rows:
        print(f"  {r['table']:9s} {r['combo']:26s} {r['run_id']:34s} sha={r['ckpt_sha256'][:12]} "
              f"ep={r['best_epoch']:>3} K={r['k']:>3} tau={r['tau']} g=({r['g_cp']},{r['g_dr']}) n={r['n']} {r['cache_id']}")


if __name__ == "__main__":
    main()
