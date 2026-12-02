#!/usr/bin/env python3
"""Framework figure for the dense-key kNN fusion used in this round.

Two variants are written (`--lang zh|en`), both PDF + PNG at 300 dpi.
Top row: offline key/value store built from TRAIN facts only.
Bottom row: per-query inference path and evaluation.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

C_BG = "#ffffff"
C_EDGE = "#2f3b52"
C_STORE = "#e8f0fb"
C_MODEL = "#fdeede"
C_SEARCH = "#e9f6ec"
C_FUSE = "#f3ecf9"
C_EVAL = "#f5f5f5"
C_ACC = "#c1553a"
C_MUTED = "#6b7a90"

TXT = {
    "zh": {
        "fig": "稠密键 kNN 与冻结时序嵌入模型的概率级融合",
        "model_t": "① 冻结的时序嵌入骨干（TeRDy）",
        "model_b": "只在 TRAIN 上训练，本轮不再更新\n"
                   "给出查询投影 $q(s,r,t)$ 与全实体打分 $f(q,\\cdot)$",
        "store_t": "② 键值库（离线，仅用 TRAIN 事实）",
        "store_b": "事实 $(s_i,r_i,o_i,t_i)$ 及其逆事实\n"
                   "键 $k_i=\\mathrm{norm}(q(s_i,r_i,t_i)[:d])$\n"
                   "值 $v_i=$ 尾实体 $o_i$",
        "scale": "ICEWS14: $N=145{,}652$   ICEWS05-15: $N=737{,}924$",
        "key_t": "③ 查询键",
        "key_b": "$k_q=\\mathrm{norm}(q(s,r,t)[:d])$",
        "search_t": "④ 余弦检索 top-$k$",
        "search_b": "$\\mathrm{sim}_j=k_q^{\\top}k_j$\n取相似度最高的 $k$ 个邻居",
        "vote_t": "⑤ 加权投票",
        "vote_b": "$w_j=\\mathrm{softmax}(\\mathrm{sim}_j/\\tau)$\n"
                  "$p_{\\mathrm{knn}}(o)=\\sum_{v_j=o}w_j$",
        "fuse_t": "⑥ 概率级融合",
        "fuse_b": "$p_{\\mathrm{base}}=\\mathrm{softmax}(f(q,\\cdot))$\n"
                  "$p=(1-\\lambda)\\,p_{\\mathrm{base}}+\\lambda\\,p_{\\mathrm{knn}}$",
        "rank_t": "⑦ 全实体排序与评测",
        "rank_b": "按 $p$ 排序全部候选\n双向、filtered MRR",
        "proto_t": "超参选择协议",
        "proto_b": "$k,\\ \\tau,\\ \\lambda$ 只在 VALID-1 上选\n"
                   "VALID-2 与 TEST 只做报告",
        "ctrl_t": "打乱对照",
        "ctrl_b": "“值”在查询间整体打乱：邻居权重不变，\n"
                  "对应关系被破坏 $\\rightarrow$ 证据 MRR $0.663\\to0.052$",
        "train_tag": "TRAIN（离线建库）",
        "infer_tag": "推理（VALID / TEST）",
    },
    "en": {
        "fig": "Probability-level fusion of a dense-key kNN store with a "
               "frozen temporal KGE model",
        "model_t": "(1) Frozen backbone (TeRDy)",
        "model_b": "trained on TRAIN only, frozen here\n"
                   "query projection $q(s,r,t)$, scores $f(q,\\cdot)$",
        "store_t": "(2) Key/value store",
        "store_b": "fact $(s_i,r_i,o_i,t_i)$ and its inverse\n"
                   "key $k_i=\\mathrm{norm}(q(s_i,r_i,t_i)[:d])$\n"
                   "value $v_i=$ tail entity $o_i$",
        "scale": "ICEWS14: $N=145{,}652$   ICEWS05-15: $N=737{,}924$",
        "key_t": "(3) Query key",
        "key_b": "$k_q=\\mathrm{norm}(q(s,r,t)[:d])$",
        "search_t": "(4) Cosine top-$k$",
        "search_b": "$\\mathrm{sim}_j=k_q^{\\top}k_j$\nkeep the $k$ nearest keys",
        "vote_t": "(5) Weighted vote",
        "vote_b": "$w_j=\\mathrm{softmax}(\\mathrm{sim}_j/\\tau)$\n"
                  "$p_{\\mathrm{knn}}(o)=\\sum_{v_j=o}w_j$",
        "fuse_t": "(6) Probability fusion",
        "fuse_b": "$p_{\\mathrm{base}}=\\mathrm{softmax}(f(q,\\cdot))$\n"
                  "$p=(1-\\lambda)\\,p_{\\mathrm{base}}+\\lambda\\,p_{\\mathrm{knn}}$",
        "rank_t": "(7) Ranking and eval.",
        "rank_b": "rank every entity by $p$\nboth directions, filtered MRR",
        "proto_t": "Hyper-parameter protocol",
        "proto_b": "$k,\\ \\tau,\\ \\lambda$ selected on VALID-1 only\n"
                   "VALID-2 and TEST used for reporting",
        "ctrl_t": "Shuffled-value control",
        "ctrl_b": "values permuted across queries: same neighbour weights,\n"
                  "key$\\rightarrow$value pairing destroyed $\\Rightarrow$ "
                  "evidence-only MRR $0.663\\to0.052$",
        "train_tag": "TRAIN (offline store)",
        "infer_tag": "inference (VALID / TEST)",
    },
}


def box(ax, x, y, w, h, title, body, fc, fs_t=10.5, fs_b=8.8, lw=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.010,rounding_size=0.018",
                                linewidth=lw, edgecolor=C_EDGE, facecolor=fc,
                                zorder=2))
    ax.text(x + w / 2, y + h - 0.032, title, ha="center", va="top",
            fontsize=fs_t, fontweight="bold", color=C_EDGE, zorder=3)
    if body:
        ax.text(x + w / 2, y + h - 0.098, body, ha="center", va="top",
                fontsize=fs_b, color="#1d2433", linespacing=1.6, zorder=3)


def arrow(ax, p0, p1, ls="-", color=C_EDGE, lw=1.4):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=13,
                                 linewidth=lw, color=color, linestyle=ls,
                                 zorder=1, shrinkA=1, shrinkB=1))


def elbow(ax, pts, ls="-", color=C_EDGE, lw=1.4):
    """Polyline connector, arrow head on the last segment."""
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=ls, zorder=1,
                solid_capstyle="round")
    arrow(ax, pts[-2], pts[-1], ls=ls, color=color, lw=lw)


def build(lang: str, outdir: Path):
    t = TXT[lang]
    plt.rcParams["font.sans-serif"] = (["Microsoft YaHei", "SimHei"]
                                       if lang == "zh" else ["DejaVu Sans"])
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(13.4, 7.0))
    FT, FB = (10.5, 8.8) if lang == "zh" else (10.0, 8.2)
    FS_CTRL = 8.2 if lang == "zh" else 7.9
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.012, 0.958, t["train_tag"], fontsize=9.5, color=C_MUTED,
            fontweight="bold")
    ax.text(0.012, 0.492, t["infer_tag"], fontsize=9.5, color=C_MUTED,
            fontweight="bold")

    # ---------------- top row ----------------
    ty, th = 0.660, 0.250
    box(ax, 0.015, ty, 0.230, th, t["model_t"], t["model_b"], C_MODEL, fs_t=FT, fs_b=FB)
    box(ax, 0.315, ty, 0.225, th, t["store_t"], t["store_b"], C_STORE, fs_t=FT, fs_b=FB)
    arrow(ax, (0.245, ty + th / 2), (0.315, ty + th / 2))
    ax.text(0.280, ty + th / 2 + 0.022, "$q$", fontsize=9, ha="center",
            color=C_ACC)

    # key/value table
    tx, tw = 0.572, 0.125
    ax.add_patch(FancyBboxPatch((tx, ty - 0.010), tw, 0.185,
                                boxstyle="round,pad=0.008,rounding_size=0.012",
                                linewidth=1.0, edgecolor=C_EDGE,
                                facecolor="#fbfcfe", zorder=2))
    ax.text(tx + tw / 2, ty + 0.160, "$k_i\\ \\rightarrow\\ v_i$", fontsize=8.6,
            ha="center", color=C_MUTED)
    for i, (kk, vv) in enumerate([("k_1", "o_1"), ("k_2", "o_2"),
                                  (None, None), ("k_N", "o_N")]):
        yy = ty + 0.118 - i * 0.036
        if kk is None:
            ax.text(tx + tw / 2, yy, "$\\vdots$", fontsize=8.5, ha="center")
            continue
        ax.text(tx + 0.035, yy, f"${kk}$", fontsize=8.4, ha="center")
        ax.text(tx + 0.060, yy, "$\\rightarrow$", fontsize=7.5, ha="center")
        ax.text(tx + 0.090, yy, f"${vv}$", fontsize=8.4, ha="center")
    arrow(ax, (0.540, ty + th / 2), (tx, ty + th / 2))
    ax.text((0.540 + tx) / 2, ty + th / 2 + 0.030, "$N$", fontsize=9,
            ha="center", color=C_ACC)
    ax.text(0.712, ty - 0.038, t["scale"], fontsize=8.2, ha="center",
            color=C_MUTED)

    # ---------------- bottom row ----------------
    y0, h0 = 0.200, 0.245
    mid = y0 + h0 / 2
    box(ax, 0.015, y0, 0.155, h0, t["key_t"], t["key_b"], C_MODEL, fs_t=FT, fs_b=FB)
    box(ax, 0.198, y0, 0.168, h0, t["search_t"], t["search_b"], C_SEARCH, fs_t=FT, fs_b=FB)
    box(ax, 0.392, y0, 0.175, h0, t["vote_t"], t["vote_b"], C_SEARCH, fs_t=FT, fs_b=FB)
    box(ax, 0.592, y0, 0.180, h0, t["fuse_t"], t["fuse_b"], C_FUSE, fs_t=FT, fs_b=FB)
    box(ax, 0.797, y0, 0.188, h0, t["rank_t"], t["rank_b"], C_EVAL, fs_t=FT, fs_b=FB)

    arrow(ax, (0.170, mid), (0.198, mid))
    arrow(ax, (0.366, mid), (0.392, mid))
    arrow(ax, (0.567, mid), (0.592, mid))
    arrow(ax, (0.772, mid), (0.797, mid))

    # backbone -> query key (solid, vertical on the far left)
    arrow(ax, (0.092, ty), (0.092, y0 + h0))
    ax.text(0.100, 0.560, "$q(s,r,t)$", fontsize=8.6, color=C_ACC)

    # backbone -> fusion: elbow on the left-bottom, below the store connector
    elbow(ax, [(0.185, ty), (0.185, 0.520), (0.682, 0.520), (0.682, y0 + h0)],
          ls=(0, (5, 2)), color=C_ACC)
    ax.text(0.400, 0.545, "$p_{\\mathrm{base}}=\\mathrm{softmax}(f(q,\\cdot))$",
            fontsize=8.4, color=C_ACC)

    # store -> retrieval: elbow on the right-bottom, above the backbone elbow
    elbow(ax, [(0.430, ty), (0.430, 0.588), (0.282, 0.588), (0.282, y0 + h0)],
          ls=(0, (5, 2)))

    # ---------------- protocol strips ----------------
    ax.add_patch(FancyBboxPatch((0.015, 0.008), 0.545, 0.146,
                                boxstyle="round,pad=0.010,rounding_size=0.018",
                                linewidth=1.1, edgecolor=C_EDGE,
                                facecolor="#fffaf2", zorder=2))
    ax.text(0.032, 0.132, t["proto_t"], fontsize=9.5, fontweight="bold",
            color=C_EDGE, va="top")
    ax.text(0.032, 0.092, t["proto_b"], fontsize=8.6, va="top",
            linespacing=1.6)

    ax.add_patch(FancyBboxPatch((0.578, 0.008), 0.407, 0.146,
                                boxstyle="round,pad=0.010,rounding_size=0.018",
                                linewidth=1.1, edgecolor=C_ACC,
                                facecolor="#fdf2ee", zorder=2))
    ax.text(0.594, 0.132, t["ctrl_t"], fontsize=9.2, fontweight="bold",
            color=C_ACC, va="top")
    ax.text(0.594, 0.102, t["ctrl_b"], fontsize=FS_CTRL, va="top",
            linespacing=1.55)

    ax.set_title(t["fig"], fontsize=13.2, color=C_EDGE, pad=10)

    outdir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        p = outdir / f"knn_method_{lang}.{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight", facecolor=C_BG)
        print(f"[out] {p}")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="both", choices=["zh", "en", "both"])
    ap.add_argument("--outdir", type=Path, default=Path("../figs"))
    args = ap.parse_args()
    langs = ["zh", "en"] if args.lang == "both" else [args.lang]
    for lg in langs:
        build(lg, args.outdir)