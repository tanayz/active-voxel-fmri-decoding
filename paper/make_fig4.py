"""Figure 4: closed-form prediction of selection-before-split accuracy on pure noise (two classes, chance = 1/2),
for independent features (A, B) and for spatially correlated 3D random fields and real fMRI null data using the
unlabeled split-half effective cluster multiplicity k_eff = k / b_S(k) (C).

Usage: python make_fig4.py selection_bias_theory.json [correlated_selection_bias.json localizer_94subj_results.json]
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
NULL_GRAY = "#9a9891"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e4df", "#ffffff"
P_SHOWN = 5000


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=7.2, length=3, width=0.8)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def predicted(n, p, k, folds):
    q = k / (2.0 * p)
    c = norm.isf(q)
    m = 1.0 + c * norm.pdf(c) / q
    n_t, n_v = n * (folds - 1) / folds, n / folds
    return norm.cdf(np.sqrt(k) * (m / n - 1.0 / n_t) / np.sqrt(m / n + n_v / n_t ** 2))


def main():
    sim = json.load(open(sys.argv[1]))
    corr = json.load(open(sys.argv[2])) if len(sys.argv) > 2 and os.path.isfile(sys.argv[2]) else None
    loc = json.load(open(sys.argv[3])) if len(sys.argv) > 3 and os.path.isfile(sys.argv[3]) else None
    out_dir = sys.argv[4] if len(sys.argv) > 4 else os.path.dirname(os.path.abspath(__file__))

    rows, folds = sim["rows"], sim["J"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.8, "text.color": INK, "axes.labelcolor": INK2})

    if corr is not None:
        fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(7.2, 2.85),
                                            gridspec_kw={"width_ratios": [1.35, 0.95, 1.05]})
    else:
        fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw={"width_ratios": [1.5, 1.0]})
        axC = None

    style(axA)
    axA.axhline(0.5, color=INK2, lw=0.8, ls=(0, (3, 3)))
    grid = np.geomspace(36, 360, 80)
    for k, col in ((10, BLUE), (100, ORANGE), (500, AQUA)):
        sel = sorted((r for r in rows if r["p"] == P_SHOWN and r["k"] == k), key=lambda r: r["n"])
        axA.plot(grid, [predicted(n, P_SHOWN, k, folds) for n in grid], color=col, lw=1.5)
        ns = [r["n"] for r in sel]
        axA.plot(ns, [r["leak_centroid"] for r in sel], ls="none", marker="o", ms=4.5, color=col, mec=SURFACE,
                 mew=0.7)
        axA.plot(ns, [r["leak_logreg"] for r in sel], ls="none", marker="s", ms=4.0, mfc=SURFACE, mec=col,
                 mew=1.0)
        axA.text(grid[-1] * 1.05, predicted(grid[-1], P_SHOWN, k, folds), f"k={k}", color=INK2, fontsize=6.5,
                 va="center")
    nest = sorted((r for r in rows if r["p"] == P_SHOWN and r["k"] == 100), key=lambda r: r["n"])
    axA.plot([r["n"] for r in nest], [r["nested_centroid"] for r in nest], ls="none", marker="D", ms=3.8,
             color=INK2, mec=SURFACE, mew=0.7)
    axA.set_xscale("log")
    axA.set_xticks([40, 80, 160, 320]); axA.set_xticklabels(["40", "80", "160", "320"])
    axA.minorticks_off()
    axA.set_xlim(34, 495); axA.set_ylim(0.4, 1.03)
    axA.set_xlabel(f"examples n ({P_SHOWN:,} i.i.d. features)")
    axA.set_ylabel("reported accuracy")
    axA.set_title("A  i.i.d. noise by sample size", loc="left", fontsize=8.2, fontweight="bold")
    handles = [
        plt.Line2D([], [], color=INK2, lw=1.5, label="closed-form Eq. (5)"),
        plt.Line2D([], [], ls="none", marker="o", ms=4.5, color=INK2, mec=SURFACE, label="sim., nearest centroid"),
        plt.Line2D([], [], ls="none", marker="s", ms=4.0, mfc=SURFACE, mec=INK2, mew=1.0, label="sim., logistic reg."),
        plt.Line2D([], [], ls="none", marker="D", ms=3.8, color=INK2, mec=SURFACE, label="nested split (k=100)"),
    ]
    axA.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.48, -0.24), ncol=2, frameon=False,
               fontsize=6.1, columnspacing=0.7, handletextpad=0.3)

    style(axB)
    axB.plot([0.6, 1.0], [0.6, 1.0], color=INK2, lw=0.8, ls=(0, (3, 3)))
    axB.plot([r["predicted"] for r in rows], [r["leak_centroid"] for r in rows], ls="none", marker="o", ms=4.5,
             color=BLUE, mec=SURFACE, mew=0.7, label="nearest centroid")
    axB.plot([r["predicted"] for r in rows], [r["leak_logreg"] for r in rows], ls="none", marker="s", ms=4.0,
             mfc=SURFACE, mec=ORANGE, mew=1.0, label="logistic regression")
    axB.set_xlim(0.62, 1.02); axB.set_ylim(0.62, 1.02)
    axB.set_xlabel("Eq. (5) predicted")
    axB.set_ylabel("simulated accuracy")
    axB.set_title(f"B  i.i.d. ({len(rows)} configs)", loc="left", fontsize=8.2, fontweight="bold")
    axB.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1, frameon=False, fontsize=6.2)

    if axC is not None:
        style(axC)
        axC.plot([0.6, 1.02], [0.6, 1.02], color=INK2, lw=0.8, ls=(0, (3, 3)))
        srows = [r for r in corr["sim_rows"] if r["sigma_vox"] > 0]
        # Naive i.i.d. predictions vs observed centroid
        axC.plot([r["pred_iid"] for r in srows], [r["sim_leak_centroid"] for r in srows], ls="none",
                 marker="x", ms=4.2, color=NULL_GRAY, mew=0.9, label="i.i.d. Eq. (5) (unadjusted)")
        # k_eff predictions on 3D smoothed fields
        axC.plot([r["pred_corr"] for r in srows], [r["sim_leak_centroid"] for r in srows], ls="none",
                 marker="o", ms=4.6, color=BLUE, mec=SURFACE, mew=0.7, label="3D smoothed fields (k_eff)")
        # Real StarPlus null permutations (3 subjects x k in {50, 100, 250})
        sp_pred_c, sp_obs_c, sp_pred_i = [], [], []
        for sdata in corr["starplus_null"].values():
            for entry in sdata["by_k"].values():
                sp_pred_c.append(entry["pred_corr"])
                sp_obs_c.append(entry["obs_null_leak_centroid"])
                sp_pred_i.append(entry["pred_iid"])
        axC.plot(sp_pred_i, sp_obs_c, ls="none", marker="x", ms=4.2, color=NULL_GRAY, mew=0.9)
        axC.plot(sp_pred_c, sp_obs_c, ls="none", marker="^", ms=5.0, color=ORANGE, mec=SURFACE, mew=0.7,
                 label="StarPlus fMRI null")
        if loc is not None and "binary_closed_form_check" in loc:
            bc = loc["binary_closed_form_check"]
            axC.plot([bc["pred_iid"]], [bc["obs_null_leak_centroid"]], ls="none", marker="x", ms=4.5,
                     color=NULL_GRAY, mew=1.0)
            axC.plot([bc["pred_corr"]], [bc["obs_null_leak_centroid"]], ls="none", marker="D", ms=5.2,
                     color=AQUA, mec=SURFACE, mew=0.8, label="Localizer MNI null (N=94)")
        axC.set_xlim(0.62, 1.02); axC.set_ylim(0.62, 1.02)
        axC.set_xlabel("predicted accuracy")
        axC.set_ylabel("observed null accuracy")
        axC.set_title("C  Correlated fields & fMRI", loc="left", fontsize=8.2, fontweight="bold")
        axC.legend(loc="upper center", bbox_to_anchor=(0.48, -0.24), ncol=1, frameon=False, fontsize=6.0,
                   handletextpad=0.3)

    fig.subplots_adjust(left=0.075, right=0.988, top=0.89, bottom=0.36, wspace=0.31)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"fig4_theory.{ext}"), dpi=300, facecolor=SURFACE)
    print("fig4_theory.{pdf,png} written to", out_dir)


if __name__ == "__main__":
    main()
