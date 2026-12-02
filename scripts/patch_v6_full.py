"""Fold the full-test GDELT dual-source rerun (3 seeds, q_stride=1) into v6.

Input : docs/v5_src/.../main_v6.tex, supplement.tex, assets/literature_original_full.csv
Output: main_v7.tex, supplement_v7.tex, assets/literature_original_full_v7.csv

Old row (1.56% subsample)      ->  new row (full TEST, 683,922 directions)
  0.5629 / 0.4864 / 0.5988 / 0.7023  ->  0.5585 / 0.4800 / 0.5958 / 0.7021
ICEWS14 and ICEWS05-15 columns are untouched.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

ROOT = Path(os.environ["V5_SRC"])

OLD_MRR, OLD_H1, OLD_H3, OLD_H10 = "0.5629", "0.4864", "0.5988", "0.7023"
NEW_MRR, NEW_H1, NEW_H3, NEW_H10 = "0.5585", "0.4800", "0.5958", "0.7021"


def expect_one(text: str, needle: str, tag: str) -> None:
    n = text.count(needle)
    if n != 1:
        sys.exit(f"[abort] {tag}: expected 1 occurrence, found {n}\n  {needle[:120]}")


def patch_main(text: str) -> str:
    # ---- 1. the data row -------------------------------------------------
    marker = "\\textbf{DSR（本文，双源）} &"
    lines = text.split("\n")
    hits = [i for i, ln in enumerate(lines) if marker in ln]
    if len(hits) != 1:
        sys.exit(f"[abort] dual row appears {len(hits)} times")
    i = hits[0]
    row = lines[i]
    for old in (OLD_MRR, OLD_H1, OLD_H3, OLD_H10):
        if old not in row:
            sys.exit(f"[abort] row missing {old}: {row[:160]}")
    row = row.replace(OLD_MRR, NEW_MRR).replace(OLD_H1, NEW_H1)
    row = row.replace(OLD_H3, NEW_H3).replace(OLD_H10, NEW_H10)
    row = row.replace("$^\\dagger$", "")  # full TEST now, no subsample dagger
    if "$^\\dagger$" in row:
        sys.exit("[abort] dagger left on the dual row")
    lines[i] = row
    text = "\n".join(lines)

    # ---- 2. table note ---------------------------------------------------
    old_note = (
        "$^\\dagger$ GDELT 为 1.56\\% 子采样，其余为全量；"
        "本文行为 CP 与 DR 双源三 seed 均值（公开划分）。"
        "不同规模不作直接优劣推断；来源与种子口径见附录~\\ref{sec:publicnotes}。"
    )
    expect_one(text, old_note, "tab:public note")
    new_note = (
        "本文行为 CP 与 DR 双源的三 seed 均值，三个数据集均为公开划分全量 TEST"
        "（GDELT 为 683,922 个评测方向）；GDELT 文献行沿用原报告值，复现骨干为同口径全量。"
        "底色仅标示表内不同数值的前三位，不表示跨规模显著性。"
        "来源与种子口径见附录~\\ref{sec:publicnotes}。"
    )
    text = text.replace(old_note, new_note)

    # ---- 3. section 5.3 prose -------------------------------------------
    old53 = (
        "公开 GDELT 的样本覆盖其测试方向的 1.56\\%，该公开划分批次选中 $\\gamma$ "
        "位于所用网格上界；该网格与 D-clean 的扩展网格不同。"
        "双源三 seed 均值 0.5629 高于纯检索 0.5544，但两者差距仅 0.0085，"
        "仍应把纯检索视为该数据集上的强对照。"
    )
    expect_one(text, old53, "5.3 prose")
    new53 = (
        "公开 GDELT 的该行是全量 TEST（683,922 个评测方向）上的三 seed 均值，"
        "三个 seed 独立选出相同配置（$K=256$、$\\tau=0.05$、$\\gamma_{CP}=20$、$\\gamma_{DR}=20$）；"
        "该网格与 D-clean 的扩展网格不同。"
        "双源三 seed 均值 0.5585 高于全量纯检索 0.5484，但两者差距仅 0.0101，"
        "仍应把纯检索视为该数据集上的强对照。"
    )
    text = text.replace(old53, new53)

    # ---- 4. paragraph introducing tab:full ------------------------------
    old_full = (
        "GDELT 的 1.56\\% 子采样用于把三种子、选参和打乱对照的成本控制在可运行范围，"
        "但它不应成为唯一证据。我们以 seed0 和完全相同的 $K=256,\\tau=0.05,\\gamma=1.0$ "
        "在全量 TEST 的 683,922 个方向上复核，结果见表~\\ref{tab:full}。"
    )
    expect_one(text, old_full, "tab:full lead-in")
    new_full = (
        "早先的 DR 残差三种子批次使用 1.56\\% 子采样以控制选参与打乱对照的成本；"
        "主表末行的双源已在全量上重算（表~\\ref{tab:public}）。"
        "为与旧批次逐项对齐，本节仍以 seed0 和完全相同的 $K=256,\\tau=0.05,\\gamma=1.0$ "
        "在全量 TEST 的 683,922 个方向上复核 DR 单源，结果见表~\\ref{tab:full}。"
    )
    text = text.replace(old_full, new_full)

    # ---- 5. appendix note under tab:public ------------------------------
    old_app = (
        "GDELT 双源使用三个 seed 的 1.56\\% 确定性子采样，文献及复现骨干为全量参考；"
        "净效应须在同一子样本内配对，其相对骨干的三种子增益见附录表~\\ref{tab:seedarms}。"
    )
    expect_one(text, old_app, "appendix note")
    new_app = (
        "GDELT 双源使用三个 seed 的全量 TEST（683,922 个评测方向），与文献行同为全量参考；"
        "其相对骨干的三种子配对增益为 $+0.0923\\pm0.0001$（$0.4661\\to0.5585$），"
        "相对 DR 单源为 $+0.0110\\pm0.0001$，即 CP 通道的边际贡献。"
    )
    text = text.replace(old_app, new_app)

    # ---- 6. protocol note about which table uses which batch ------------
    old_proto = (
        "表~\\ref{tab:seed} 为公开划分 DR 残差批次；"
    )
    expect_one(text, old_proto, "protocol note")
    text = text.replace(
        old_proto,
        "表~\\ref{tab:seed} 为公开划分 DR 残差批次（GDELT 用 1.56\\% 确定性子采样），"
        "表~\\ref{tab:public} 末行为公开划分全量双源；",
    )

    return text


def patch_supplement(text: str) -> str:
    for old, new in (
        (OLD_MRR, NEW_MRR),
        (OLD_H1, NEW_H1),
        (OLD_H3, NEW_H3),
        (OLD_H10, NEW_H10),
    ):
        expect_one(text, old, f"supplement {old}")
        text = text.replace(old, new)
    old_line = (
        "以下“DR 残差”为 DR 单源批次（对应 v5 之前主表旧末行的口径），"
        "“双源”为 CP 与 DR 同时注入的三 seed 均值，即本版主表末行。"
    )
    if old_line in text:
        text = text.replace(
            old_line,
            old_line + "三个数据集的双源列均在公开划分全量 TEST 上评估（GDELT 为 683,922 个方向）。",
        )
    return text


def patch_csv(text: str) -> str:
    lines = text.split("\n")
    hits = [i for i, ln in enumerate(lines) if ln.startswith("DSR（本文，双源）")]
    if len(hits) != 1:
        sys.exit(f"[abort] csv dual row appears {len(hits)} times")
    i = hits[0]
    cells = lines[i].split(",")
    # 1 label + 12 numbers
    if len(cells) != 13:
        sys.exit(f"[abort] csv row has {len(cells)} cells")
    for j, (old, new) in enumerate(
        ((OLD_MRR, NEW_MRR), (OLD_H1, NEW_H1), (OLD_H3, NEW_H3), (OLD_H10, NEW_H10)), start=1
    ):
        if cells[j] != old:
            sys.exit(f"[abort] csv cell {j} is {cells[j]}, expected {old}")
        cells[j] = new
    lines[i] = ",".join(cells)
    return "\n".join(lines)


def main() -> None:
    main_tex = ROOT / "main_v6.tex"
    supp_tex = ROOT / "supplement.tex"
    csv = ROOT / "assets" / "literature_original_full.csv"

    t = main_tex.read_text(encoding="utf-8")
    out = patch_main(t)
    if "$^\\dagger$" in out:
        sys.exit("[abort] $^\\dagger$ still used somewhere in main_v7")
    (ROOT / "main_v7.tex").write_text(out, encoding="utf-8", newline="\n")
    print(f"[ok] main_v7.tex {len(out)} chars")

    s = supp_tex.read_text(encoding="utf-8")
    s2 = patch_supplement(s)
    (ROOT / "supplement_v7.tex").write_text(s2, encoding="utf-8", newline="\n")
    print(f"[ok] supplement_v7.tex {len(s2)} chars")

    c = csv.read_text(encoding="utf-8-sig")
    c2 = patch_csv(c)
    (ROOT / "assets" / "literature_original_full_v7.csv").write_text(
        c2, encoding="utf-8-sig", newline="\n"
    )
    print("[ok] assets/literature_original_full_v7.csv")


if __name__ == "__main__":
    main()
