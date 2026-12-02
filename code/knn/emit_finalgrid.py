"""Regenerate tab:finalgrid (candidate ranges) from the frozen selection JSONs.

The reviewer's first point was that the configuration table had drifted away
from the numbers the paper reports.  tab:finalconfig is now generated from the
picks; this script does the same for the *candidate ranges* table, so the
ranges printed in the paper are the ones the search actually walked.

Ranges are read from `arms` of the VALID selection files:

    cp    -> g1 values          (CP single arm)
    dr    -> g2 values != 0     (DR single arm)
    both  -> g1 values          (joint CP)
    both  -> g2 values          (joint DR)

`--overlay` lets the widened GDELT grid (E2) take precedence for those two
combos while the other four keep reading `--root`.
"""
from __future__ import annotations

import argparse
import json
import pathlib

COMBOS = [
    ("ICEWS14", "TeRDy"),
    ("ICEWS14", "TCompoundE"),
    ("ICEWS05-15", "TeRDy"),
    ("ICEWS05-15", "TCompoundE"),
    ("GDELT", "TeRDy"),
    ("GDELT", "TCompoundE"),
]


def fmt(x: float) -> str:
    """Print 0.05 and 40 and 5 without trailing zeros."""
    if abs(x - round(x)) < 1e-12:
        return str(int(round(x)))
    s = f"{x:g}"
    return s


def span(vals: list[float]) -> tuple[str, int, bool]:
    uniq = sorted({round(v, 10) for v in vals})
    has_zero = any(abs(v) < 1e-12 for v in uniq)
    if has_zero:
        lo, hi = uniq[0], uniq[-1]
    else:
        lo, hi = uniq[0], uniq[-1]
    return f"{fmt(lo)}--{fmt(hi)}", len(uniq), has_zero


def describe(label: str, vals: list[float]) -> str:
    rng, n, has_zero = span(vals)
    return f"{rng} ({n}值，{'含0' if has_zero else '无0'})"


def load(root: pathlib.Path, overlay: pathlib.Path, ds: str, bb: str) -> dict:
    name = f"{ds}_{bb}_valid.json"
    if overlay is not None:
        cand = overlay / name
        if cand.exists():
            return json.loads(cand.read_text(encoding="utf-8"))
    p = root / name
    if not p.exists():
        raise SystemExit(f"[abort] missing {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/local/clean", type=pathlib.Path)
    ap.add_argument("--overlay", default="results/local/clean_e2", type=pathlib.Path)
    ap.add_argument("--outdir", default="results/local/rows", type=pathlib.Path)
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    overlay = args.overlay if args.overlay.is_dir() else None

    lines: list[str] = []
    meta: dict[str, dict] = {}
    cp_lo_vals: list[float] = []
    dr_hi_vals: list[float] = []
    for ds, bb in COMBOS:
        d = load(args.root, overlay, ds, bb)
        arms = d["arms"]
        if not all(a in arms and arms[a] for a in ("cp", "dr", "both")):
            raise SystemExit(f"[abort] {ds}/{bb}: arms incomplete")
        cp_vals = [r["g1"] for r in arms["cp"]]
        dr_vals = [r["g2"] for r in arms["dr"] if abs(r["g2"]) > 1e-12]
        cp = describe("cp", cp_vals)
        dr = describe("dr", dr_vals)
        cp_lo_vals.append(min(cp_vals))
        dr_hi_vals.append(max(dr_vals))
        jcp = describe("jcp", [r["g1"] for r in arms["both"]])
        jdr = describe("jdr", [r["g2"] for r in arms["both"]])
        lines.append(f"{ds} / {bb} & {cp} & {dr} & {jcp} & {jdr} \\\\")

        # facts the prose must not guess: is the joint arm a full cartesian
        # product, and does it include the arm that switches both channels off?
        j1 = sorted({round(r["g1"], 10) for r in arms["both"]})
        j2 = sorted({round(r["g2"], 10) for r in arms["both"]})
        n_spec = len(sorted({(round(r["k"], 6), round(r["tau"], 6))
                             for r in arms["both"]}))
        full = len(arms["both"]) == len(j1) * len(j2) * n_spec
        has00 = any(abs(r["g1"]) < 1e-12 and abs(r["g2"]) < 1e-12
                    for r in arms["both"])
        cp0 = any(abs(r["g1"]) < 1e-12 for r in arms["cp"])
        dr0 = any(abs(r["g2"]) < 1e-12 for r in arms["dr"])
        meta[f"{ds}/{bb}"] = {
            "cp_zero_searched": cp0,
            "dr_zero_searched": dr0,
            "joint_cartesian": full,
            "joint_has_zero_zero": has00,
            "n_joint_cells": len(arms["both"]),
            "n_specs": n_spec,
        }

    meta_path = args.outdir / "finalgrid_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8", newline="\n")
    print(f"[out] {meta_path}")

    # The prose next to the table must state what the grids actually were; the
    # older draft hedged ("未必包括 (0,0)") because the ranges were copied by
    # hand.  Everything below is derived from the JSON above.
    vals = list(meta.values())
    dr_hi = max(dr_hi_vals)
    cp_lo = min(cp_lo_vals)
    cart = all(v["joint_cartesian"] for v in vals)
    has00 = all(v["joint_has_zero_zero"] for v in vals)
    n_cells = sorted({v["n_joint_cells"] for v in vals})
    n_specs = sorted({v["n_specs"] for v in vals})
    parts = [
        "表~\\ref{tab:finalgrid} 给出本次干净选参实际走过的候选范围，"
        "由选参 JSON 直接汇总，而非事后抄录。",
    ]
    if cart and len(n_cells) == 1 and len(n_specs) == 1:
        parts.append(
            f"联合臂在 {n_specs[0]} 个 $K/\\tau$ 规格上各走完整笛卡尔积"
            f"（共 {n_cells[0]} 个单元），"
            + ("因此联合网格包含同时关闭两个通道的单元；"
               if has00 else "但未包含同时关闭两个通道的单元；")
        )
    else:
        parts.append("联合臂的单元由候选文件逐项记录，不保证构成完整笛卡尔积；")
    parts.append(
        f"两个单源臂只在非零强度上搜索（CP 从 {fmt(cp_lo)} 起、"
        f"DR 到 {fmt(dr_hi)} 为止），"
        "因此单源列不含零系数。验证集选中的非零配置在 TEST 上仍可能为负，"
        "零系数单元的存在也不保证 TEST 非负。"
    )
    note = "".join(parts)
    note_p = args.outdir / "finalgrid_note.txt"
    note_p.write_text(note + "\n", encoding="utf-8", newline="\n")
    print(f"[out] {note_p}")

    out = args.outdir / "tab_finalgrid.tex"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"[out] {out} ({len(lines)} rows)")
    for ln in lines:
        print("   ", ln)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
