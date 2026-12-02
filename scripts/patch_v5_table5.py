"""Swap the last row of tab:public from the DR-only batch to the full dual-source one.

User instruction (m23974): "表五DSR融合的换成DR和CP一起的那个，最后一行换掉就行，
换成双源的，不是D-clean的那个。"  Three columns all switch to dual source
(confirmed via m23976), public split, 3-seed means:

    GDELT       0.5629 / 0.4864 / 0.5988 / 0.7023
    ICEWS14     0.6506 / 0.5689 / 0.7007 / 0.8013
    ICEWS05-15  0.7035 / 0.6225 / 0.7561 / 0.8495

Everything else in the table stays.  Because the row now competes for the
per-column top-three shading, the shading is recomputed for all 14 data rows
with the same rule as verify_v5.py (top three *distinct* values per column).

Usage:  python patch_v5_table5.py [--tex PATH] [--out PATH] [--dry-run]
"""
from __future__ import annotations

import argparse
import re
import sys
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "docs" / "v5_src" / "DSR_源码图表与核验材料_20261113_v5" / "main.tex"

OLD_LABEL = r"\textbf{DSR（本文，融合）}"
NEW_LABEL = r"\textbf{DSR（本文，双源）}"

# column order: GDELT M/H1/H3/H10, ICEWS14 M/H1/H3/H10, ICEWS05-15 M/H1/H3/H10
NEW_VALUES = [
    "0.5629", "0.4864", "0.5988", "0.7023",
    "0.6506", "0.5689", "0.7007", "0.8013",
    "0.7035", "0.6225", "0.7561", "0.8495",
]
# superscripts that ride on individual cells
NEW_SUFFIX = ["$^\\dagger$", "$^\\dagger$", "$^\\dagger$", "$^\\dagger$"] + [""] * 8

COLORS = ["rankone", "ranktwo", "rankthree"]


def table_block(text: str, label: str) -> tuple[int, int]:
    """Return (start, end) offsets of the tabular environment after ``label``."""
    pos = text.index("\\label{" + label + "}")
    m = re.search(r"\\begin\{tabular\*?\}.*?\\end\{tabular\*?\}", text[pos:], re.S)
    if not m:
        raise SystemExit(f"[abort] no tabular after {label}")
    return pos + m.start(), pos + m.end()


def split_row(line: str) -> list[str]:
    """Split a LaTeX row on unescaped &."""
    parts, buf, depth = [], [], 0
    i = 0
    while i < len(line):
        ch = line[i]
        if ch == "\\" and i + 1 < len(line):
            buf.append(line[i:i + 2])
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        if ch == "&" and depth == 0:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
        i += 1
    parts.append("".join(buf))
    return parts


def style_of(cell: str) -> tuple[str | None, str, str]:
    """Return (color, numeric text, trailing decorations)."""
    color = None
    m = re.search(r"\\cellcolor\{([^}]+)\}", cell)
    if m:
        color = m.group(1)
    body = re.sub(r"\\cellcolor\{[^}]+\}", "", cell)
    body = re.sub(r"\\textbf\{([^{}]*)\}", r"\1", body).strip()
    num = re.search(r"\d+\.\d+|—", body)
    if not num:
        return color, "", body
    return color, num.group(0), body[num.end():]


def rebuild(cell_color: str | None, num: str, tail: str, bold: bool) -> str:
    out = ""
    if cell_color:
        out += "\\cellcolor{%s}" % cell_color
    if bold:
        out += "\\textbf{%s}" % num
    else:
        out += num
    return out + tail


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex", default=str(SRC))
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    path = Path(args.tex)
    text = path.read_text(encoding="utf-8")
    if OLD_LABEL not in text:
        sys.exit(f"[abort] label {OLD_LABEL} not found (already patched?)")

    start, end = table_block(text, "tab:public")
    block = text[start:end]
    lines = block.splitlines(keepends=True)

    rows = []  # (line index, cells) — row terminator already stripped
    for i, line in enumerate(lines):
        if line.count("&") == 12 and re.search(r"0\.\d+", line):
            body = line.rstrip("\n")
            body = re.sub(r"\s*\\\\\s*$", "", body)
            rows.append((i, split_row(body)))
    if len(rows) != 14:
        sys.exit(f"[abort] expected 14 data rows, found {len(rows)}")

    last_i, last_cells = rows[-1]
    if OLD_LABEL not in last_cells[0]:
        sys.exit(f"[abort] last row is not {OLD_LABEL}: {last_cells[0]!r}")

    # Replace the numeric cells of the last row.
    new_cells = [NEW_LABEL.replace("\\textbf{", "").replace("}", "") + " "]
    for v, suf in zip(NEW_VALUES, NEW_SUFFIX):
        new_cells.append(v + suf)
    # keep a trailing space so the row terminator lines up with the others
    new_cells[-1] = new_cells[-1] + " "

    # Recompute shading over the new value grid.
    grid: list[list[Decimal | None]] = []
    for idx, (li, cells) in enumerate(rows):
        vals = []
        for c in cells[1:]:
            _, num, _ = style_of(c)
            vals.append(Decimal(num) if num and num != "—" else None)
            if idx == len(rows) - 1 and num and False:
                pass
        if idx == len(rows) - 1:
            vals = [Decimal(v) for v in NEW_VALUES]
        grid.append(vals)

    colors: list[list[str | None]] = []
    for r in grid:
        colors.append([None] * 12)
    for col in range(12):
        colvals = [r[col] for r in grid if r[col] is not None]
        tops = sorted(set(colvals), reverse=True)[:3]
        for ri, r in enumerate(grid):
            v = r[col]
            if v is not None and v in tops:
                colors[ri][col] = COLORS[tops.index(v)]

    # Rewrite every data row with the recomputed colours.
    for ri, (li, cells) in enumerate(rows):
        is_last = ri == len(rows) - 1
        newparts = []
        for ci, cell in enumerate(cells):
            if ci == 0:
                newparts.append(NEW_LABEL + " " if is_last else cell.rstrip(" "))
                continue
            _, num, tail = style_of(cell)
            if is_last:
                num = NEW_VALUES[ci - 1]
                tail = NEW_SUFFIX[ci - 1] + " "
            newparts.append(rebuild(colors[ri][ci - 1], num, tail, bold=is_last))
        rebuilt = " & ".join(p.rstrip() for p in newparts) + " \\\\\n"
        lines[li] = rebuilt

    new_block = "".join(lines)
    text = text[:start] + new_block + text[end:]

    # --- prose / notes that described the old row -------------------------
    old_note = (r"\par $^\dagger$ GDELT 融合为 1.56\% 子采样，其余为全量；"
                r"本文融合行对应 DR 残差，双源见表~\ref{tab:clean}。"
                r"不同规模不作直接优劣推断；来源与种子口径见附录~\ref{sec:publicnotes}。")
    new_note = (r"\par $^\dagger$ GDELT 为 1.56\% 子采样，其余为全量；"
                r"本文行为 CP 与 DR 双源三 seed 均值（公开划分）。"
                r"不同规模不作直接优劣推断；来源与种子口径见附录~\ref{sec:publicnotes}。")
    if old_note not in text:
        sys.exit("[abort] table note anchor not found")
    text = text.replace(old_note, new_note)

    old_sent = ("纯检索 0.5544 高于融合均值 0.5381，故不能把融合值当成该数据集上方法的性能上界。")
    new_sent = ("双源三 seed 均值 0.5629 高于纯检索 0.5544，但两者差距仅 0.0085，"
                "仍应把纯检索视为该数据集上的强对照。")
    if old_sent not in text:
        sys.exit("[abort] pure-retrieval sentence anchor not found")
    text = text.replace(old_sent, new_sent)

    old_apx = "主表融合行为 DR 残差批次，与双源五臂实验分别报告。"
    new_apx = "主表末行为双源（CP+DR）三 seed 均值，与五臂消融中的双源列同源。"
    if old_apx in text:
        text = text.replace(old_apx, new_apx)

    old_apx2 = (r"GDELT 融合使用三个 seed 的 1.56\% 确定性子采样，文献及复现骨干为全量参考；"
                r"净效应须在同一子样本内配对，其三种子增益为 $+0.070973\pm0.005966$。")
    new_apx2 = (r"GDELT 双源使用三个 seed 的 1.56\% 确定性子采样，文献及复现骨干为全量参考；"
                r"净效应须在同一子样本内配对，其相对骨干的三种子增益见附录表~\ref{tab:seedarms}。")
    if old_apx2 in text:
        text = text.replace(old_apx2, new_apx2)

    # The old row carried a ddagger marking that ICEWS05-15 H@10 tied with
    # TeRDy's 0.847.  The new H@10 is 0.8495, so that note must go with it.
    old_dd = r"$^\ddagger$ ICEWS05-15 H@10 的 0.8470 与 TeRDy 的 0.847 为并列值。"
    if old_dd in text:
        text = text.replace(old_dd, "")
    if "$^\\ddagger$" in text:
        sys.exit("[abort] leftover $^\\ddagger$ marker")

    out = Path(args.out) if args.out else path
    if args.dry_run:
        print(f"[dry] would write {out} ({len(text)} chars)")
        print(new_block)
        return 0
    out.write_text(text, encoding="utf-8", newline="")
    print(f"[write] {out} ({len(text)} chars)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
