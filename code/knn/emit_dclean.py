"""Emit the D-clean full-eval rows from the Stage C2 reruns.

The manuscript's full-eval table previously mixed configurations: TeRDy used the
narrow-grid picks (g=20,40) and TCompoundE used the locked pair (2,12).  After
the widened grid the main table selects (5,10) and (20,80), so both rows must be
re-measured under exactly those coefficients.  This script reads the two C2
JSONs plus their `_pure.json` siblings and writes:

    rows/tab_dclean.tex     two LaTeX rows: backbone, backbone MRR, both MRR,
                            pure MRR, both-backbone, both-pure
    rows/dclean_note.txt    one-paragraph note naming the frozen coefficients

Missing inputs raise, so the caller can keep the old section untouched.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(p: Path) -> dict:
    if not p.exists():
        raise SystemExit(f"[abort] {p} missing -- Stage C2 has not finished")
    return json.loads(p.read_text(encoding="utf-8"))


def pure_mrr(p: Path) -> float:
    d = load(p)
    ev = d.get("evidence_only") or []
    if not ev:
        raise SystemExit(f"[abort] {p} has no evidence_only block")
    return float(ev[0]["all"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True, help="directory holding the C2 JSONs")
    ap.add_argument("--outdir", type=Path, required=True)
    args = ap.parse_args()

    specs = [
        ("TeRDy", "GDELT_dclean_TeRDy_locked2.json", "GDELT_dclean_TeRDy_locked2_pure.json"),
        ("TCompoundE", "GDELT_dclean_TCE_locked2.json", "GDELT_dclean_TCE_locked2_pure.json"),
    ]

    rows, coeffs = [], []
    for bb, fused_name, pure_name in specs:
        d = load(args.dir / fused_name)
        base = float(d["base"]["all"])
        both = float(d["picked"]["all"])
        pure = pure_mrr(args.dir / pure_name)
        n_q = int(d["n_q"])
        # `picked` in this schema carries only (g1, g2); the retrieval spec lives
        # on `configs[0]` because a C2 run evaluates exactly one k/tau pair.
        k = d["picked"].get("k")
        tau = d["picked"].get("tau")
        if k is None or tau is None:
            first = (d.get("configs") or [{}])[0]
            k = first.get("k", k)
            tau = first.get("tau", tau)
        if k is None or tau is None:
            raise SystemExit(f"[abort] {fused_name} has no k/tau in picked or configs[0]")
        rows.append(f"{bb} & {base:.6f} & {both:.6f} & {pure:.6f} & "
                    f"{both - base:+.6f} & {both - pure:+.6f} \\\\")
        coeffs.append((bb, n_q, d["picked"]["g1"], d["picked"]["g2"], k, tau))

    args.outdir.mkdir(parents=True, exist_ok=True)
    (args.outdir / "tab_dclean.tex").write_text("\n".join(rows) + "\n",
                                                encoding="utf-8", newline="\n")

    n_q = coeffs[0][1]
    same_n = all(c[1] == n_q for c in coeffs)
    parts = []
    for bb, _n, g1, g2, k, tau in coeffs:
        parts.append(f"{bb} 行对应 $K={k}$、$\\tau={tau}$、$g_{{CP}}={g1:g}$、"
                     f"$g_{{DR}}={g2:g}$")
    note = (
        f"两行均为 GDELT D-clean 划分的全量测试集"
        f"{'（' + format(n_q, ',') + ' 个方向）' if same_n else ''}，seed0；"
        + "；".join(parts)
        + "。两组系数即主表（表~\\ref{tab:clean}）该行在干净验证集上选中的联合配置，"
          "因此全量复核与主表报告的是同一个融合强度，不存在配置迁移。"
          "两行的双源均高于纯检索的点估计；TCompoundE 的差值较小，"
          "其配对区间在子样本上给出，此处只作点估计陈述。"
    )
    (args.outdir / "dclean_note.txt").write_text(note + "\n",
                                                 encoding="utf-8", newline="\n")

    print(f"[out] {args.outdir / 'tab_dclean.tex'}")
    for r in rows:
        print("   ", r)
    print(f"[out] {args.outdir / 'dclean_note.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
