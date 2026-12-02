"""Assemble the leak-free re-selection results into the numbers the paper needs.

Reads ``results/local/clean/<combo>_{valid,test}.json`` plus the paired rank
dumps ``<combo>_test_ranks.npz`` and emits

* ``clean_table.md``  -- the six-row five-column main table (TEST), with the
  frozen VALID picks printed alongside so the reader can see what changed
  against the legacy (leaky) picks;
* ``clean_paired.md`` -- paired TEST comparisons for every arm against the
  backbone and against the best single source, joined by fact identity;
* ``clean_report.json`` -- everything above in machine form.

Usage:
    python clean_report.py --root results/local/clean --out results/local/clean_report
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import paired_stats as PS  # noqa: E402

COMBOS = [
    ("ICEWS14", "TeRDy"),
    ("ICEWS14", "TCompoundE"),
    ("ICEWS05-15", "TeRDy"),
    ("ICEWS05-15", "TCompoundE"),
    ("GDELT", "TeRDy"),
    ("GDELT", "TCompoundE"),
]
ARMS = ["cp", "dr", "both", "pure"]
HDR = ["Backbone", "+CP", "+DR", "DSR (CP+DR)", "Pure retrieval"]


def cfg_str(p: dict) -> str:
    return f"{p['k']}:{p['tau']}:{p['g1']}:{p['g2']}"


def load_pair(root: Path, ds: str, bb: str, overlay: Path | None = None):
    base = root / f"{ds}_{bb}"
    if overlay is not None:
        # E2 (widened gamma grid) writes to its own directory; when it exists it
        # supersedes the narrow-grid run for that combo, so the main table and
        # the config table are both generated from the same frozen picks.
        ov = overlay / base.name
        if ov.with_name(ov.name + "_valid.json").exists() and \
                ov.with_name(ov.name + "_test.json").exists():
            base = ov
    return load_pair_named(base.parent, base.name)


def load_pair_named(root: Path, name: str):
    base = root / name
    jv, jt = base.with_name(base.name + "_valid.json"), base.with_name(base.name + "_test.json")
    if not (jv.exists() and jt.exists()):
        return None
    v = json.loads(jv.read_text(encoding="utf-8"))
    t = json.loads(jt.read_text(encoding="utf-8"))
    nz = None
    npz = base.with_name(base.name + "_test_ranks.npz")
    if npz.exists():
        with np.load(npz) as z:
            nz = {k: z[k] for k in z.files}
    return v, t, nz


def seed_jobs(root: Path, datasets, overlay: Path | None = None) -> list[tuple[str, str, str, int]]:
    """Stage D: ``<DS>_<BB>_s<seed>_{valid,test}.json`` written by clean_eval.

    ``overlay`` holds rerun rows (e.g. GDELT re-selected on the widened grid);
    it only wins for a name that exists there, so the two directories can be
    mixed without re-listing every file twice.
    """
    out = []
    roots = [root] + ([overlay] if overlay is not None else [])
    for ds in datasets:
        for bb in ("TeRDy", "TCompoundE"):
            for s in (0, 1, 2):
                name = f"{ds}_{bb}_s{s}"
                where = next((r for r in roots
                              if (r / f"{name}_valid.json").exists()
                              and (r / f"{name}_test.json").exists()), None)
                if where is not None:
                    out.append((ds, bb, name, s))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("results/local/clean"))
    ap.add_argument("--overlay", type=Path, default=None,
                    help="second run directory that supersedes --root for the "
                         "combos it contains (used for the widened E2 grid)")
    ap.add_argument("--out", type=Path, default=Path("results/local/clean_report"))
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261111)
    ap.add_argument("--skip-boot", action="store_true")
    args = ap.parse_args(argv)

    rows, paired, missing = [], [], []

    for ds, bb in COMBOS:
        got = load_pair(args.root, ds, bb, args.overlay)
        if got is None:
            missing.append(f"{ds}/{bb}")
            continue
        v, t, nz = got

        row = {
            "dataset": ds, "backbone": bb, "seed": 0, "stage": "main",
            "n_q": t["n_q"],
            "filter_valid": v["protocol"]["filter"].split(".")[0],
            "filter_test": t["protocol"]["filter"].split(".")[0],
            "base": t["base"]["all"],
            "arms": {},
            "picks_valid": {a: v["picks"][a] for a in ARMS if a in v["picks"]},
            "picks_test": {a: t["picks"][a] for a in ARMS if a in t["picks"]},
        }
        for a in ARMS:
            if a in t["picks"]:
                row["arms"][a] = t["picks"][a]["all"]
        # Which single source counts as "the strongest" must be decided on
        # VALID-1, never on TEST: picking it by TEST MRR would be the same
        # information leak the reviewer flagged (P0-1) and would also change
        # the meaning of the last table column.
        singles = [a for a in ("cp", "dr", "pure") if a in v["picks"]]
        row["best_single_valid"] = (
            max(singles, key=lambda a: v["picks"][a]["v1"]) if singles else None)
        row["delta_single"] = (
            row["arms"]["both"] - row["arms"][row["best_single_valid"]]
            if row["best_single_valid"] else None)
        rows.append(row)

        if nz is None:
            continue

        # rebuild a dump dict compatible with paired_stats
        dump = {
            "path": str(args.root / f"{ds}_{bb}_test_ranks.npz"),
            "fact_id": nz["fact_id"].astype(np.int64),
            "direction": nz["direction"].astype(np.int8),
            "target": nz["target"].astype(np.int64),
            "has_base": "base" in nz,
            "base": nz.get("base", np.zeros(0, np.int32)).astype(np.int32),
            "checkpoint_id": str(np.asarray(nz["checkpoint_id"]).ravel()[0]),
            "_ranks": {k[len("rank::"):]: v2.astype(np.int32)
                       for k, v2 in nz.items() if k.startswith("rank::")},
        }

        def compare(arm_a: str, arm_b: str) -> dict | None:
            try:
                ca, ra = PS.pick_arm(dump, arm_a)
                cb, rb = PS.pick_arm(dump, arm_b)
            except SystemExit:
                return None
            j = PS.join(dump, ra, dump, rb)
            ia, ib = j.pop("idx_a"), j.pop("idx_b")
            if ia.size == 0:
                return None
            s = PS.summarise(ra[ia], rb[ib])
            d = s.pop("delta_per_query")
            out = {"a": arm_a, "cfg_a": ca, "b": arm_b, "cfg_b": cb,
                   "join": j, **s}
            if not args.skip_boot:
                out["bootstrap"] = PS.bootstrap_ci(d, int(ia.size / 2),
                                                   args.boot, args.seed)
            return out

        for a in ("cp", "dr", "both", "pure"):
            r = compare(a, "base")
            if r:
                r.update(dataset=ds, backbone=bb)
                paired.append(r)

        best = row["best_single_valid"]
        if best:
            r = compare("both", best)
            if r:
                r.update(dataset=ds, backbone=bb, note="both vs best single")
                paired.append(r)

        # keep the fused-vs-single comparison on the row itself, so the
        # rank-change table can be emitted without re-reading the dumps
        row["paired_by_arm"] = {}
        for a in ("cp", "dr", "pure"):
            r = compare("both", a)
            if r:
                row["paired_by_arm"][f"both_vs_{a}"] = {
                    k: r[k] for k in ("delta", "improved", "degraded", "unchanged")}

    # COMBOS lists every (dataset, backbone) pair, so the dataset order has
    # duplicates; dedupe it or Stage D rows are emitted twice.
    datasets = sorted({d for d, _ in COMBOS})
    for ds, bb, name, seed in seed_jobs(args.root, datasets, args.overlay):
        src = args.root
        if seed == 0 and args.overlay is not None:
            # The seed-0 row is the same checkpoint as the main row above, so it
            # has to come from the same directory; otherwise a widened-grid run
            # would change the main table while its own (s0) row stayed narrow.
            ov = args.overlay / f"{ds}_{bb}"
            if ov.with_name(ov.name + "_valid.json").exists() and \
                    ov.with_name(ov.name + "_test.json").exists():
                src, name = args.overlay, f"{ds}_{bb}"
        elif args.overlay is not None and \
                (args.overlay / f"{name}_valid.json").exists() and \
                (args.overlay / f"{name}_test.json").exists():
            # Widened-grid reruns of seeds 1/2 supersede the narrow-grid rows.
            src = args.overlay
        got = load_pair_named(src, name)
        if got is None:
            continue
        v, t, _nz = got
        row = {
            "dataset": ds, "backbone": bb, "seed": seed, "stage": "seed",
            "n_q": t["n_q"],
            "filter_valid": v["protocol"]["filter"].split(".")[0],
            "filter_test": t["protocol"]["filter"].split(".")[0],
            "base": t["base"]["all"],
            "arms": {a: t["picks"][a]["all"] for a in ARMS if a in t["picks"]},
            "picks_valid": {a: v["picks"][a] for a in ARMS if a in v["picks"]},
            "picks_test": {a: t["picks"][a] for a in ARMS if a in t["picks"]},
        }
        singles = [a for a in ("cp", "dr", "pure") if a in v["picks"]]
        row["best_single_valid"] = (
            max(singles, key=lambda a: v["picks"][a]["v1"]) if singles else None)
        row["delta_single"] = (
            row["arms"]["both"] - row["arms"][row["best_single_valid"]]
            if row["best_single_valid"] else None)
        rows.append(row)

        # Per-seed paired evidence: the reviewer asked for the double-source vs
        # VALID-selected single source to be paired seed by seed, not just the
        # seed0 main row.  Same identity join as the main combos.
        if _nz is None:
            continue
        dump = {
            "path": str(src / f"{name}_test_ranks.npz"),
            "fact_id": _nz["fact_id"].astype(np.int64),
            "direction": _nz["direction"].astype(np.int8),
            "target": _nz["target"].astype(np.int64),
            "has_base": "base" in _nz,
            "base": _nz.get("base", np.zeros(0, np.int32)).astype(np.int32),
            "checkpoint_id": str(np.asarray(_nz["checkpoint_id"]).ravel()[0]),
            "_ranks": {k[len("rank::"):]: v3.astype(np.int32)
                       for k, v3 in _nz.items() if k.startswith("rank::")},
        }

        def compare_seed(arm_a: str, arm_b: str) -> dict | None:
            try:
                ca, ra = PS.pick_arm(dump, arm_a)
                cb, rb = PS.pick_arm(dump, arm_b)
            except SystemExit:
                return None
            j = PS.join(dump, ra, dump, rb)
            ia, ib = j.pop("idx_a"), j.pop("idx_b")
            if ia.size == 0:
                return None
            s2 = PS.summarise(ra[ia], rb[ib])
            d2 = s2.pop("delta_per_query")
            out = {"a": arm_a, "cfg_a": ca, "b": arm_b, "cfg_b": cb,
                   "join": j, **s2}
            if not args.skip_boot:
                out["bootstrap"] = PS.bootstrap_ci(d2, int(ia.size / 2),
                                                   args.boot, args.seed)
            return out

        for a, b in (("both", "base"),
                     ("both", row["best_single_valid"])):
            if not b:
                continue
            r2 = compare_seed(a, b)
            if r2:
                r2.update(dataset=ds, backbone=bb, seed=seed, stage="seed",
                          note="seed both vs base" if b == "base"
                          else "seed both vs best single")
                paired.append(r2)

    # ---------------- markdown ----------------
    out_md = args.out.with_name(args.out.name + "_table.md")
    lines = ["| 组合 | n | " + " | ".join(HDR) + " |", "|---|---|" + "---|" * len(HDR)]
    for r in rows:
        # Stage D re-evaluates the same dataset/backbone pair per seed, so the
        # label must carry the seed; otherwise seed0 rows look like duplicates
        # of the seed0 main row (they are the same numbers, not a second run).
        label = f"{r['dataset']} / {r['backbone']}"
        if r.get("stage") == "seed":
            label += f" (s{r['seed']})"
        cells = [f"{r['base']:.4f}"]
        for a in ("cp", "dr", "both", "pure"):
            cells.append(f"{r['arms'][a]:.4f}" if a in r["arms"] else "--")
        lines.append(f"| {label} | {r['n_q']} | " + " | ".join(cells) + " |")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    out_p = args.out.with_name(args.out.name + "_paired.md")
    pl = ["| 组合 | 比较 | Δ MRR | 95% CI | improved/degraded/unchanged |",
          "|---|---|---|---|---|"]
    for r in paired:
        ci = r.get("bootstrap", {}).get("ci95")
        cis = f"[{ci[0]:+.6f}, {ci[1]:+.6f}]" if ci else "--"
        label = f"{r['dataset']} / {r['backbone']}"
        if r.get("stage") == "seed":
            label += f" (s{r['seed']})"
        pl.append(f"| {label} | {r['a']} vs {r['b']} | "
                  f"{r['delta']:+.6f} | {cis} | "
                  f"{r['improved']}/{r['degraded']}/{r['unchanged']} |")
    out_p.write_text("\n".join(pl) + "\n", encoding="utf-8")

    out_j = args.out.with_name(args.out.name + ".json")
    out_j.write_text(json.dumps({"rows": rows, "paired": paired,
                                 "missing": missing}, indent=1, ensure_ascii=False),
                     encoding="utf-8")

    print("\n".join(lines))
    print()
    print("\n".join(pl))
    if missing:
        print(f"\n[missing] {', '.join(missing)}")
    print(f"\n[out] {out_md}\n[out] {out_p}\n[out] {out_j}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
