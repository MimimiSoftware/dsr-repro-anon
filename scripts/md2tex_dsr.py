"""Convert draft_v11/GCP_v11_模型稿_初稿.md -> two-column ctexart LaTeX (xelatex).

Fixes over the first attempt:
  * title / subtitle are emitted BEFORE \\begin{document} (they must precede \\maketitle)
  * the status note, abstract paragraph and keywords go inside the full-width title block
  * bare Unicode math/Greek characters that the Latin text font lacks are wrapped in math
    mode (≈ ± × − → ≤ ≥ ⟨ ⟩ ∈ Δ ⇒) or replaced (①..⑩ -> (1)..(10), ² -> ^2)
  * wide tables are wrapped in \\resizebox so nothing runs into the margin
"""
import pathlib
import re
import sys

# Repo root: this file lives in <root>/scripts/, so go up two levels.
ROOT = pathlib.Path(__file__).resolve().parents[1]
_legacy = ROOT / "draft_v11"
if _legacy.is_dir():
    SRC = _legacy / "GCP_v11_模型稿_初稿.md"
    DST = _legacy / "latex" / "dsr_v11.tex"
else:
    SRC = ROOT / "docs" / "paper_v11.md"
    DST = ROOT / "docs" / "latex" / "dsr_v11.tex"

# bare unicode -> (latex, is_math)
SYM = {
    "≈": (r"\approx", True),
    "≤": (r"\leq", True),
    "≥": (r"\geq", True),
    "±": (r"\pm", True),
    "×": (r"\times", True),
    "−": ("-", True),
    "→": (r"\rightarrow", True),
    "⇒": (r"\Rightarrow", True),
    "⟨": (r"\langle", True),
    "⟩": (r"\rangle", True),
    "∈": (r"\in", True),
    "Δ": (r"\Delta", True),
    "θ": (r"\theta", True),
    "τ": (r"\tau", True),
    "γ": (r"\gamma", True),
    "λ": (r"\lambda", True),
    "α": (r"\alpha", True),
    "ε": (r"\varepsilon", True),
    "μ": (r"\mu", True),
    "σ": (r"\sigma", True),
    "²": ("^2", True),
    "³": ("^3", True),
    "†": (r"^\dagger", True),
    "‡": (r"^\ddagger", True),
}
CIRCLED = {chr(0x2460 + i): f"({i + 1})" for i in range(10)}   # ①..⑩


def esc(s: str) -> str:
    """Escape LaTeX specials, then map bare unicode symbols into math mode."""
    out = []
    for ch in s:
        if ch in GLYPH_DROP:
            continue
        if ch in CIRCLED:
            out.append(CIRCLED[ch])
        elif ch in SYM:
            tex, is_math = SYM[ch]
            out.append(f"${tex}$" if is_math else tex)
        elif ch == "\\":
            out.append(r"\textbackslash{}")
        elif ch in "&%#_$":
            out.append("\\" + ch)
        elif ch in "{}":
            out.append("\\" + ch)
        elif ch == "~":
            out.append(r"\textasciitilde{}")
        elif ch == "^":
            out.append(r"\textasciicircum{}")
        else:
            out.append(ch)
    return "".join(out)


def inline(s: str) -> str:
    """Protect $math$ and `code` spans, escape the rest, then apply bold/italic."""
    out, i, n = [], 0, len(s)
    while i < n:
        c = s[i]
        if c == "$":
            j = s.find("$", i + 1)
            if j == -1:
                out.append(esc(s[i:]))
                break
            out.append(s[i:j + 1])
            i = j + 1
        elif c == "`":
            j = s.find("`", i + 1)
            if j == -1:
                out.append(esc(s[i:]))
                break
            code = s[i + 1:j]
            for a, b in ((chr(0x2020), '+'), (chr(0x2021), '++'), (chr(0x2248), '~='),
                         (chr(0x00b1), '+-'), (chr(0x00d7), 'x'), (chr(0x2212), '-'),
                         (chr(0x00b2), '^2'), (chr(0x00b3), '^3')):
                code = code.replace(a, b)
            out.append(r"\texttt{" + esc(code) + "}")
            i = j + 1
        else:
            j = i + 1
            while j < n and s[j] not in "$`":
                j += 1
            out.append(esc(s[i:j]))
            i = j
    t = "".join(out)
    # bold/italic must not touch math: $\gamma^{*}$ would otherwise become
    # $\gamma^{\emph{}}$ and break the compile. Park math spans, then restore.
    parked = []

    def _park(m):
        parked.append(m.group(0))
        return f"\x00{len(parked) - 1}\x00"

    t = re.sub(r"\$[^$]*\$", _park, t)
    t = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", t)
    t = re.sub(r"(?<!\*)\*([^*\s][^*]*?)\*(?!\*)", r"\\emph{\1}", t)
    t = re.sub(r"\x00(\d+)\x00", lambda m: parked[int(m.group(1))], t)
    return t


def strip_num(title: str):
    m = re.match(r"^(\d+(?:\.\d+)*)\s+(.*)$", title)
    return (m.group(1), m.group(2)) if m else (None, title)


PIPE_SENTINEL = "\u0001"


def _split_cells(line: str):
    """Split a markdown table row on '|', keeping pipes that sit inside $...$."""
    out, buf, in_math = [], [], False
    for ch in line.strip().strip("|"):
        if ch == "$":
            in_math = not in_math
            buf.append(ch)
        elif ch == "|" and in_math:
            buf.append(PIPE_SENTINEL)
        elif ch == "|":
            out.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    out.append("".join(buf))
    return [c.strip().replace(PIPE_SENTINEL, "|") for c in out]


def parse_table(block):
    rows = [_split_cells(ln) for ln in block]
    if len(rows) >= 2 and re.match(r"^:?-{2,}", rows[1][0].replace(" ", "")):
        align = []
        for c in rows[1]:
            c = c.strip()
            l, r = c.startswith(":"), c.endswith(":")
            align.append("c" if l and r else ("l" if l else "r"))
        body = [rows[0]] + rows[2:]
    else:
        align, body = ["l"] * len(rows[0]), rows
    ncol = max(len(r) for r in body)
    return "".join((align + ["l"] * ncol)[:ncol]), body, ncol


GLYPH_DROP = {"\u2705": "", "\u274c": "", "\u2b50": ""}


def main() -> int:
    md = SRC.read_text(encoding="utf-8").splitlines()
    DST.parent.mkdir(parents=True, exist_ok=True)

    title = subtitle = ""
    body = []
    i, nlines = 0, len(md)
    in_refs = False
    fig_no = tab_no = 0
    pending_fig = []          # (path, caption, consumed_upto)
    pending_tab = None        # (number, caption, note) waiting for its table
    last_tab_end = None       # index of \end{table*} of the last float

    while i < nlines:
        ln = md[i]
        s = ln.strip()

        if not s:
            body.append("")
            i += 1
            continue

        if s.startswith("# "):
            title = inline(s[2:].strip())
            i += 1
            continue
        if s.startswith("## "):
            pending_tab = None
            name = strip_num(s[3:].strip())[1]
            if name.startswith("——"):
                subtitle = inline(name.lstrip("—").strip())
            elif name == "参考文献":
                body += [r"\section*{参考文献}",
                         r"\addcontentsline{toc}{section}{参考文献}",
                         r"\markboth{参考文献}{参考文献}", r"\small"]
                in_refs = True
            elif name.startswith("附录"):
                body += [r"\section*{" + inline(name) + "}",
                         r"\addcontentsline{toc}{section}{" + inline(name) + "}",
                         r"\markboth{" + inline(name) + "}{" + inline(name) + "}"]
                in_refs = False
            else:
                body.append(r"\section{" + inline(name) + "}")
                in_refs = False
            i += 1
            continue
        if s.startswith("### "):
            nm = strip_num(s[4:].strip())[1]
            if re.match(r"^[A-Z]\d*\.\d+", nm):
                body += [r"\subsection*{" + inline(nm) + "}",
                         r"\addcontentsline{toc}{subsection}{" + inline(nm) + "}"]
            else:
                body.append(r"\subsection{" + inline(nm) + "}")
            i += 1
            continue

        if s.startswith("|"):
            block = []
            while i < nlines and md[i].strip().startswith("|"):
                block.append(md[i])
                i += 1
            spec, rows, ncol = parse_table(block)
            tab_no += 1
            maxlen = [max(len(r[c]) if c < len(r) else 0 for r in rows)
                      for c in range(ncol)]
            wide = max(maxlen) > 30 and ncol < 7
            body.append(r"\begin{table*}[!t]")
            body.append(r"\centering")
            body.append(r"\footnotesize")
            note = ""
            if pending_tab is not None:
                num, cap, note = pending_tab
                body.append(r"\caption*{表 " + num + "：" + cap + "}")
                pending_tab = None
            if wide:
                w = [max(maxlen[c], 7) ** 0.85 for c in range(ncol)]
                tot = sum(w) or 1.0
                tx = "".join(
                    ">{\\hsize=" + f"{w[c] / tot * ncol:.3f}" + "\\hsize}X"
                    for c in range(ncol))
                body.append(r"\setlength{\tabcolsep}{4pt}")
                body.append(r"\begin{tabularx}{\textwidth}{@{}" + tx + "@{}}")
                close = r"\end{tabularx}"
            else:
                body.append(r"\resizebox{\textwidth}{!}{%")
                body.append(r"\begin{tabular}{" + spec + "}")
                close = r"\end{tabular}}"
            body.append(r"\toprule")
            for r_i, row in enumerate(rows):
                cells = [inline(c) for c in row] + [""] * (ncol - len(row))
                body.append(" & ".join(cells) + r" \\")
                if r_i == 0:
                    body.append(r"\midrule")
            body += [r"\bottomrule", close]
            if note:
                body.append(r"\par\vspace{2pt}{\footnotesize " + note + "}")
            last_tab_end = len(body)
            body += [r"\end{table*}"]
            continue

        m = re.match(r"^!\[[^\]]*\]\(([^)]+)\)\s*$", s)
        if m:
            path = m.group(1)
            local = ROOT / path
            if not local.exists():
                local = ROOT / "figs" / pathlib.Path(path).name
            if not local.exists():
                local = ROOT / "draft_v11" / "figs" / pathlib.Path(path).name
            fig_no += 1
            caption = ""
            j = i + 1
            while j < nlines and not md[j].strip():
                j += 1
            if j < nlines:
                mm = re.match(r"^\*\*图\s*\d+[：:]\s*(.+?)\*\*$", md[j].strip())
                if mm:
                    caption = inline(mm.group(1))
            # Emit a path relative to the .tex file so the document is portable
            # (xelatex resolves \includegraphics against the main file's dir).
            try:
                import os as _os
                fig_ref = _os.path.relpath(str(local), str(DST.parent))
            except ValueError:  # different drives on Windows
                fig_ref = str(local)
            body += [r"\begin{figure*}[htbp]", r"\centering",
                     r"\includegraphics[width=0.88\textwidth]{" +
                     fig_ref.replace("\\", "/") + "}",
                     r"\caption{" + caption + "}", r"\label{fig:" + str(fig_no) + "}",
                     r"\end{figure*}"]
            i = (j + 1) if caption else (i + 1)
            continue

        mm = re.match(r"^\*\*表\s*([A-Za-z]?-?\d+(?:-\d+)?)[：:]\s*(.+?)\*\*(.*)$", s)
        if mm:
            pending_tab = (mm.group(1), inline(mm.group(2)),
                           inline(mm.group(3).strip()))
            i += 1
            continue

        mm = re.match(r"^（(\d+)）\s*\$(.+)\$\s*$", s)
        if mm:
            eq = mm.group(2)
            # two-column pages are narrow: scale any long display equation down
            if len(eq) > 70:
                body += [r"\begin{equation*}\tag{" + mm.group(1) + "}",
                         r"\resizebox{\columnwidth}{!}{$\displaystyle " + eq + r"$}",
                         r"\end{equation*}"]
            else:
                body += [r"\begin{equation*}\tag{" + mm.group(1) + "}",
                         eq, r"\end{equation*}"]
            i += 1
            continue

        if s.startswith(">"):
            body.append(r"\begin{quote}\footnotesize")
            while i < nlines and md[i].strip().startswith(">"):
                body.append(inline(md[i].strip()[1:].strip()))
                i += 1
            body.append(r"\end{quote}")
            continue

        if re.match(r"^[-*]\s+", s):
            body.append(r"\begin{itemize}[leftmargin=1.2em,itemsep=1pt,topsep=2pt]")
            while i < nlines and re.match(r"^[-*]\s+", md[i].strip()):
                body.append(r"\item " + inline(re.sub(r"^[-*]\s+", "", md[i].strip())))
                i += 1
            body.append(r"\end{itemize}")
            continue

        if s.startswith("表注") and last_tab_end is not None:
            last_tab_end += 1          # keep pointing at \end{table*}
            body.insert(last_tab_end - 1,
                        r"\par\vspace{2pt}{\footnotesize " + inline(s) + "}")
            last_tab_end += 1
            i += 1
            continue

        if in_refs and re.match(r"^\[\d+\]", s):
            body.append(r"\begin{itemize}[leftmargin=1.4em,itemsep=0.5pt,topsep=1pt]\footnotesize")
            while i < nlines and re.match(r"^\[\d+\]", md[i].strip()):
                body.append(r"\item " + inline(md[i].strip()))
                i += 1
            body.append(r"\end{itemize}")
            continue

        body.append(inline(s))
        i += 1

    # ---- split the front matter (status note / abstract / keywords) out of the body ----
    text = "\n".join(body)
    front = []
    rest = []
    lines = text.split("\n")
    for k, ln in enumerate(lines):
        if k < 12 and (ln.startswith(r"\begin{quote}") or ln.startswith(r"\textbf{摘要}")
                       or ln.startswith(r"\textbf{关键词}")):
            front.append((k, ln))
    # simplest: take the first quote block + the abstract paragraph + keywords paragraph
    abs_lines, rest_lines = [], []
    k = 0
    while k < len(lines):
        ln = lines[k]
        if ln.startswith(r"\begin{quote}") and not abs_lines:
            while k < len(lines) and not lines[k].startswith(r"\end{quote}"):
                abs_lines.append(lines[k])
                k += 1
            abs_lines.append(lines[k])
            k += 1
            continue
        if ln.startswith(r"\textbf{摘要}") and not any("摘要" in x for x in abs_lines):
            abs_lines += ["", ln]
            k += 1
            while k < len(lines) and lines[k].strip():
                abs_lines.append(lines[k])
                k += 1
            continue
        if ln.startswith(r"\textbf{关键词}") and not any("关键词" in x for x in abs_lines):
            abs_lines += ["", ln, ""]
            k += 1
            while k < len(lines) and lines[k].strip():
                abs_lines.append(lines[k])
                k += 1
            continue
        rest_lines.append(ln)
        k += 1

    front_tex = "\n".join(abs_lines)
    head = r"""\documentclass[10pt,a4paper,twocolumn,fontset=windows]{ctexart}
\usepackage[margin=1.9cm,columnsep=0.85cm]{geometry}
\usepackage{amsmath,amssymb,bm}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{array}
\usepackage{multirow}
\usepackage{tabularx}
\usepackage{enumitem}
\usepackage{caption}
\usepackage{placeins}
\usepackage{xcolor}
\usepackage{fontspec}
\setmainfont{Times New Roman}
\setCJKmonofont{SimSun}
\setCJKsansfont{SimHei}
\usepackage[hidelinks]{hyperref}
\usepackage{microtype}
\setcounter{topnumber}{3}
\setcounter{bottomnumber}{2}
\setcounter{totalnumber}{5}
\renewcommand{\topfraction}{0.9}
\renewcommand{\bottomfraction}{0.5}
\renewcommand{\textfraction}{0.07}
\renewcommand{\floatpagefraction}{0.7}
\captionsetup{font=small,labelfont=bf}
\setcounter{topnumber}{4}
\setcounter{dbltopnumber}{4}
\renewcommand{\topfraction}{0.95}
\renewcommand{\dbltopfraction}{0.95}
\renewcommand{\textfraction}{0.05}
\renewcommand{\floatpagefraction}{0.75}
\renewcommand{\dblfloatpagefraction}{0.75}
\setlength{\dbltextfloatsep}{8pt plus 2pt minus 2pt}
\setlength{\parskip}{0.2em}
\renewcommand{\arraystretch}{1.12}
\ctexset{section/format=\large\bfseries, subsection/format=\normalsize\bfseries}
\providecommand{\subtitle}[1]{\begin{center}\large #1\end{center}}
\title{\vspace{-1.2em}""" + title + r"""}
\author{}
\date{}
\begin{document}
\twocolumn[
\begin{@twocolumnfalse}
\maketitle
\vspace{-1.2em}
""" + front_tex + r"""
\end{@twocolumnfalse}
]
"""
    out = head + "\n".join(rest_lines) + "\n\n\\end{document}\n"
    DST.write_text(out, encoding="utf-8")
    print(f"[tex] {DST.name}: {len(out)} chars, {out.count(chr(10))} lines, "
          f"figures={fig_no}, tables={tab_no}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
