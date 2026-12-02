"""Figure for the DSR paper: retrieval gain and selected injection strength vs backbone strength.

Panel (a): delta TEST MRR (points x 1e-2) vs frozen-backbone TEST MRR.
Panel (b): gamma* selected on VALID-1 vs the same backbone MRR.

Numbers are final (residual form F = b + gamma*log p_knn; gamma chosen on VALID-1):
  GDELT public / TeRDy r6000 seed0      0.465469 -> +0.077861  gamma* 1.00 (grid edge)
  ICEWS14 / TCompoundE r2000 seed0      0.627220 -> +0.016522  gamma* 1.00 (grid edge)
  ICEWS14 / TeRDy r6000 (3 seeds mean)  0.646547 -> +0.003590  gamma* 0.20 (seed0)
  ICEWS14 / TeRDy r14000 seed0          0.649800 -> +0.000728  gamma* 0.20
  ICEWS05-15 / TCompoundE r2000 seed0   0.657693 -> +0.008350  gamma* 0.30
  ICEWS05-15 / TeRDy r8000 (3 seeds)    0.698033 -> +0.004462  gamma* 0.75 (seed0)
"""

import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "axes.edgecolor": "#2f3b52",
    "axes.labelcolor": "#2f3b52",
    "text.color": "#2f3b52",
    "xtick.color": "#2f3b52",
    "ytick.color": "#2f3b52",
    "axes.linewidth": 0.9,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

# tag, backbone MRR, delta, gamma*, family, is_edge
DATA = [
    ("GDELT $\\cdot$ TeRDy r6000", 0.465469, +0.077861, 1.00, "GDELT", True),
    ("ICEWS14 $\\cdot$ TCompoundE", 0.627220, +0.016522, 1.00, "ICEWS14", True),
    ("ICEWS14 $\\cdot$ TeRDy r6000", 0.646547, +0.003590, 0.30, "ICEWS14", False),
    ("ICEWS14 $\\cdot$ TeRDy r14000", 0.649800, +0.000728, 0.20, "ICEWS14", False),
    ("ICEWS05-15 $\\cdot$ TCompoundE", 0.657693, +0.008350, 0.30, "ICEWS05-15", False),
    ("ICEWS05-15 $\\cdot$ TeRDy r8000", 0.698033, +0.004462, 0.58, "ICEWS05-15", False),
]
COLOR = {"GDELT": "#c1553a", "ICEWS14": "#2f6f9f", "ICEWS05-15": "#3f7d5a"}
# label anchor in data coords (x, y) and alignment, hand-tuned to avoid overlap
LAB = {
    "GDELT $\\cdot$ TeRDy r6000": ((0.4760, 8.30), "left", "center"),
    "ICEWS14 $\\cdot$ TCompoundE": ((0.6235, 3.30), "right", "center"),
    "ICEWS14 $\\cdot$ TeRDy r6000": ((0.6245, 1.15), "right", "center"),
    "ICEWS14 $\\cdot$ TeRDy r14000": ((0.6245, 0.28), "right", "center"),
    "ICEWS05-15 $\\cdot$ TCompoundE": ((0.6660, 2.65), "left", "center"),
    "ICEWS05-15 $\\cdot$ TeRDy r8000": ((0.6915, 1.45), "left", "center"),
}
LB = {
    "GDELT $\\cdot$ TeRDy r6000": ((0.4760, 0.94), "left", "center"),
    "ICEWS14 $\\cdot$ TCompoundE": ((0.6330, 1.075), "left", "center"),
    "ICEWS14 $\\cdot$ TeRDy r6000": ((0.6415, 0.335), "right", "center"),
    "ICEWS14 $\\cdot$ TeRDy r14000": ((0.6415, 0.125), "right", "center"),
    "ICEWS05-15 $\\cdot$ TCompoundE": ((0.6640, 0.395), "left", "center"),
    "ICEWS05-15 $\\cdot$ TeRDy r8000": ((0.7290, 0.640), "right", "center"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=".")
    a = ap.parse_args()
    out = pathlib.Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7), dpi=300,
                                   gridspec_kw={"wspace": 0.30})

    for name, bb, d, g, fam, edge in DATA:
        c = COLOR[fam]
        ax1.scatter([bb], [d * 100.0], s=130, facecolor="white" if edge else c,
                    edgecolor=c, linewidth=1.9, zorder=3)
        ax2.scatter([bb], [g], s=130, facecolor="white" if edge else c,
                    edgecolor=c, linewidth=1.9, zorder=3)

    # capacity ladder guide (ICEWS14 TeRDy r6000 -> r14000)
    ax1.plot([0.646547, 0.649800], [0.3590, 0.0728], "--", color="#b8bfcc",
             linewidth=1.0, zorder=2)

    for name, bb, d, g, fam, edge in DATA:
        (lx, ly), ha, va = LAB[name]
        ax1.annotate(name, xy=(bb, d * 100.0), xytext=(lx, ly), fontsize=7.2,
                     color=COLOR[fam], ha=ha, va=va, zorder=4,
                     arrowprops=dict(arrowstyle="-", color=COLOR[fam], lw=0.6,
                                     shrinkA=1, shrinkB=4))
        (lx2, ly2), ha2, va2 = LB[name]
        ax2.annotate(name, xy=(bb, g), xytext=(lx2, ly2), fontsize=6.4,
                     color=COLOR[fam], ha=ha2, va=va2, zorder=4,
                     arrowprops=dict(arrowstyle="-", color=COLOR[fam], lw=0.5,
                                     shrinkA=1, shrinkB=4))

    ax1.axhline(0.0, color="#c9ced8", linewidth=0.9, zorder=1)
    ax1.set_ylabel(r"retrieval gain $\Delta$ TEST MRR  (points $\times 10^{-2}$)",
                   labelpad=6)
    ax1.set_ylim(-1.4, 9.4)
    ax1.set_yticks(np.arange(0, 9, 1))
    ax1.text(0.4455, -1.12, "capacity ladder\nr6000 $\\rightarrow$ r14000", fontsize=6.0,
             color="#8a93a3", ha="left", va="center")

    ax2.axhline(1.0, color="#c9ced8", linewidth=0.9, ls="--", zorder=1)
    ax2.set_ylabel(r"selected injection strength $\gamma^{*}$", labelpad=6)
    ax2.set_ylim(0.0, 1.20)
    ax2.set_yticks(np.arange(0, 1.01, 0.2))
    ax2.text(0.4475, 1.045, "grid edge $\\gamma^{*}=1$", fontsize=6.6,
             color="#8a93a3", va="bottom")

    for ax in (ax1, ax2):
        ax.set_xlabel("frozen-backbone TEST MRR")
        ax.set_xlim(0.440, 0.735)
        ax.grid(axis="y", color="#e6e9ef", linewidth=0.7, zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    ax1.set_title("(a)  the stronger the frozen backbone,\n"
                  "      the smaller the retrieval gain", fontsize=8.8, loc="left")
    ax2.set_title("(b)  weaker backbones select\n"
                  "      stronger injection", fontsize=8.8, loc="left")

    handles = [Line2D([0], [0], marker="o", linestyle="", markersize=7.5,
                      markerfacecolor=COLOR[k], markeredgecolor=COLOR[k], label=k)
               for k in ("GDELT", "ICEWS14", "ICEWS05-15")]
    handles.append(Line2D([0], [0], marker="o", linestyle="", markersize=7.5,
                          markerfacecolor="white", markeredgecolor="#2f3b52",
                          label="$\\gamma^{*}$ at grid edge"))
    ax1.legend(handles=handles, loc="upper right", frameon=False, fontsize=6.8,
               handletextpad=0.35, borderaxespad=0.2)

    fig.subplots_adjust(left=0.078, right=0.985, top=0.855, bottom=0.135)
    for ext in ("png", "pdf"):
        p = out / f"fig_gain_vs_backbone_dsr.{ext}"
        fig.savefig(p, dpi=300)
        print("[out]", p)


if __name__ == "__main__":
    main()
