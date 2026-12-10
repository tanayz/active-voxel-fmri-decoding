"""Generate Graphical_Abstract.{pdf,png} for Elsevier Magnetic Resonance Imaging submission.

Elsevier minimum size: 531 x 1328 px (h x w) at 300 dpi. This script renders a 3360 x 1350 px (11.2 x 4.5 in)
3-panel visual summary directly from localizer_94subj_results.json, correlated_selection_bias.json, and
localizer_mni_selection_freq.nii.gz.

Usage: python make_graphical_abstract.py MAPS_DIR EXTRAS_DIR OUT_DIR
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
import nibabel as nib
from nilearn import datasets, image
import numpy as np

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
RED = "#c93b2b"
NULL_GRAY = "#8e8c85"
INK, INK2, GRID, SURFACE = "#111111", "#4a4946", "#e5e3de", "#ffffff"
BANNER_BG = "#f4f6f9"
SEQ = LinearSegmentedColormap.from_list("seq_orange", ["#fbd3bf", "#eb6834", "#8a2c0b"])
SLAB = 2


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#cfcdc7")
    ax.tick_params(colors=INK2, labelsize=8.0, length=3, width=0.8)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def show_axial(ax, bg, fq, pr, zooms, idx, title):
    lo, hi = max(idx - SLAB, 0), min(idx + SLAB + 1, bg.shape[2])
    b = np.mean(bg[:, :, lo:hi], axis=2).T[:, ::-1]
    f = np.max(fq[:, :, lo:hi], axis=2).T[:, ::-1]
    v = np.max(pr[:, :, lo:hi], axis=2).T[:, ::-1] > 0
    w, h = abs(zooms[0]), abs(zooms[1])
    ext = [0, b.shape[1] * w, 0, b.shape[0] * h]
    pos_bg = bg[bg > 0]
    ax.imshow(b, cmap="gray", origin="lower", extent=ext,
              vmin=np.percentile(pos_bg, 5), vmax=np.percentile(pos_bg, 99), interpolation="bilinear")
    ax.imshow(np.ma.masked_where(f <= 0, f), cmap=SEQ, vmin=0, vmax=1, origin="lower", extent=ext,
              interpolation="nearest")
    if v.any():
        ax.contour(v.astype(float), levels=[0.5], colors="#38b6ff", linewidths=0.95, origin="lower", extent=ext)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=8.0, color=INK2, pad=3)


def main():
    maps_dir, loc_json, corr_json, out_dir = sys.argv[1:5]
    os.makedirs(out_dir, exist_ok=True)
    loc = json.load(open(loc_json))
    corr = json.load(open(corr_json))

    fq_img = nib.load(os.path.join(maps_dir, "localizer_mni_selection_freq.nii.gz"))
    pr_img = nib.load(os.path.join(maps_dir, "localizer_mni_prior_mask.nii.gz"))
    mni_t1 = datasets.load_mni152_template(resolution=2)
    t1_res = image.resample_to_img(mni_t1, fq_img, interpolation="continuous", force_resample=True, copy_header=True)
    fq, pr, bg = fq_img.get_fdata(), pr_img.get_fdata() > 0, t1_res.get_fdata()
    zooms = fq_img.header.get_zooms()[:3]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.4, "text.color": INK,
                         "axes.labelcolor": INK2, "axes.titlecolor": INK})
    fig = plt.figure(figsize=(11.2, 4.6))
    fig.patch.set_facecolor(SURFACE)

    # Top title banner
    banner = FancyBboxPatch((0.015, 0.885), 0.97, 0.095, boxstyle="round,pad=0.01,rounding_size=0.015",
                            transform=fig.transFigure, facecolor=BANNER_BG, edgecolor="#d6dde8", linewidth=0.9)
    fig.patches.append(banner)
    fig.text(0.5, 0.946,
             "Anatomical Priors and Voxel Selection as Interchangeable Dimensionality Controls in fMRI Decoding",
             fontsize=11.0, fontweight="bold", color=INK, ha="center", va="center")
    fig.text(0.5, 0.908,
             "Leakage-free nested cross-validation & full-procedure permutation tests across 103 subjects "
             "(Haxby N = 6, StarPlus N = 3, MNI152 Brainomics Localizer N = 94)",
             fontsize=8.3, color=INK2, ha="center", va="center")

    # Panel 1: Sample-size scaling & Interchangeability
    ax1 = fig.add_axes([0.06, 0.25, 0.255, 0.54])
    style(ax1)
    ns = [12, 24, 48, 94]
    sc = loc["scaling_curve"]
    wb_sel = [sc[str(n)]["wb_sel"] for n in ns]
    wb_no = [sc[str(n)]["wb_nosel"] for n in ns]
    pr_no = [sc[str(n)]["prior_nosel"] for n in ns]
    pr_sel = [sc[str(n)]["prior_sel"] for n in ns]

    ax1.plot(ns, wb_sel, "-o", color=AQUA, lw=1.9, ms=5.5, mec=SURFACE, mew=0.8, label="Whole brain + selection")
    ax1.plot(ns, wb_no, "--o", color=NULL_GRAY, lw=1.5, ms=5.0, mec=SURFACE, mew=0.8, label="Whole brain, no selection")
    ax1.plot(ns, pr_no, "-s", color=BLUE, lw=1.6, ms=4.8, mec=SURFACE, mew=0.8, label="Anatomical prior, no sel.")
    ax1.plot(ns, pr_sel, ":s", color=ORANGE, lw=1.5, ms=4.6, mfc=SURFACE, mec=ORANGE, mew=1.1, label="Anatomical prior + sel.")

    for n_val, y_hi, y_lo in zip(ns, wb_sel, wb_no):
        gap = 100 * (y_hi - y_lo)
        dx = 6 if n_val == 12 else 0
        ax1.annotate(f"+{gap:.1f} pts", xy=(n_val, y_hi), xytext=(dx, 5),
                     textcoords="offset points", fontsize=6.9, color=AQUA, fontweight="bold", ha="center")

    ax1.set_xscale("log")
    ax1.set_xticks(ns)
    ax1.set_xticklabels([str(n) for n in ns])
    ax1.minorticks_off()
    ax1.set_xlim(10, 118)
    ax1.set_ylim(0.73, 1.02)
    ax1.set_xlabel("Cohort size N (MNI152 6-way task)")
    ax1.set_ylabel("Nested CV accuracy")
    ax1.set_title("1. Selection gain scales inversely with N", loc="left", fontsize=9.2, fontweight="bold", pad=7)
    ax1.legend(loc="lower right", frameon=True, facecolor=SURFACE, edgecolor=GRID, fontsize=6.7)

    # Panel 2: Group MNI152 Convergence (2 axial slices + enrichment callout)
    fig.text(0.355, 0.808, "2. Anatomy-blind selection rediscovers the prior",
             fontsize=9.2, fontweight="bold", color=INK, ha="left")
    z1 = int(np.argmax((fq * pr).sum(axis=(0, 1))))
    lower_z = [int(z) for z in range(3, max(4, z1 - 3))]
    z2 = max(lower_z, key=lambda z: float(fq[:, :, z].sum())) if lower_z else max(2, z1 - 4)
    z_lo, z_hi = min(z1, z2), max(z1, z2)
    _, _, mz1 = nib.affines.apply_affine(fq_img.affine, [0, 0, z_lo])
    _, _, mz2 = nib.affines.apply_affine(fq_img.affine, [0, 0, z_hi])

    ax2a = fig.add_axes([0.355, 0.33, 0.135, 0.44])
    ax2b = fig.add_axes([0.498, 0.33, 0.135, 0.44])
    show_axial(ax2a, bg, fq, pr, zooms, z_lo, f"MNI z = {mz1:+.0f} mm")
    show_axial(ax2b, bg, fq, pr, zooms, z_hi, f"MNI z = {mz2:+.0f} mm")

    cax = fig.add_axes([0.38, 0.298, 0.23, 0.018])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=SEQ, norm=plt.Normalize(0, 1)), cax=cax, orientation="horizontal")
    cb.set_ticks([0, 0.5, 1])
    cb.set_ticklabels(["0", "0.5", "1.0"])
    cb.ax.tick_params(labelsize=6.8, colors=INK2, length=2)
    cb.outline.set_visible(False)
    cax.set_xlabel("Training-fold selection frequency (cyan = Harvard–Oxford prior)", fontsize=6.8, color=INK2, labelpad=2)
    fig.text(0.495, 0.182,
             "• Haxby native space: 9–35× VT enrichment (sparse L1/Elastic-Net: 3–11×)\n"
             "• MNI152 (N = 94): 48.8% in prior (3.2×, p < 10⁻¹³¹); beats Schaefer-400 (+5.8 pts)",
             fontsize=6.9, color=INK2, ha="center", va="center", linespacing=1.35)

    # Panel 3: Correlated-fMRI Closed-Form Leakage Formula
    ax3 = fig.add_axes([0.70, 0.25, 0.265, 0.54])
    style(ax3)
    ax3.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax3.plot([0.5, 1.02], [0.5, 1.02], "--", color="#b8b6af", lw=1.1, zorder=1)

    sm = [r for r in corr["sim_rows"] if r["sigma_vox"] > 0]
    ax3.scatter([r["obs_null_leak_centroid"] if "obs_null_leak_centroid" in r else r["sim_leak_centroid"] for r in sm],
                [r["pred_iid"] for r in sm], s=26, facecolor="none", edgecolor=NULL_GRAY, lw=1.1,
                label="i.i.d. Eq. (5) (18.1 pts MAE)", zorder=2)
    ax3.scatter([r["sim_leak_centroid"] for r in sm],
                [r["pred_corr"] for r in sm], s=32, color=AQUA, edgecolor=SURFACE, lw=0.7,
                label="Correlated Eq. (6): 3D fields (0.9 pts)", zorder=3)

    sp_obs, sp_cor, sp_iid = [], [], []
    for subj in ("04799", "04820", "04847"):
        for e in corr["starplus_null"][subj]["by_k"].values():
            sp_obs.append(e["obs_null_leak_centroid"])
            sp_cor.append(e["pred_corr"])
            sp_iid.append(e["pred_iid"])
    ax3.scatter(sp_obs, sp_iid, s=26, marker="s", facecolor="none", edgecolor=NULL_GRAY, lw=1.0, zorder=2)
    ax3.scatter(sp_obs, sp_cor, s=34, marker="s", color=ORANGE, edgecolor=SURFACE, lw=0.7,
                label="Correlated Eq. (6): StarPlus (3.2 pts)", zorder=4)

    lbc = loc["binary_closed_form_check"]
    ax3.scatter([lbc["obs_null_leak_centroid"]], [lbc["pred_iid"]], s=46, marker="D",
                facecolor="none", edgecolor=NULL_GRAY, lw=1.2, zorder=2)
    ax3.scatter([lbc["obs_null_leak_centroid"]], [lbc["pred_corr"]], s=54, marker="D",
                color=RED, edgecolor=SURFACE, lw=0.8,
                label="Correlated Eq. (6): MNI 40.8k (0.3 pts)", zorder=5)

    ax3.set_xlim(0.62, 1.02)
    ax3.set_ylim(0.62, 1.02)
    ax3.set_xlabel("Observed pre-split leaky accuracy on null data")
    ax3.set_ylabel("Closed-form predicted null accuracy")
    ax3.set_title("3. Correlated-fMRI null-leakage diagnostic", loc="left", fontsize=9.2, fontweight="bold", pad=7)
    ax3.legend(loc="lower right", frameon=True, facecolor=SURFACE, edgecolor=GRID, fontsize=6.4)

    # Bottom takeaway bar
    foot = FancyBboxPatch((0.015, 0.02), 0.97, 0.10, boxstyle="round,pad=0.01,rounding_size=0.015",
                          transform=fig.transFigure, facecolor="#eef7f3", edgecolor="#bce3d3", linewidth=0.9)
    fig.patches.append(foot)
    fig.text(0.5, 0.07,
             "Practical Rule: Inside a matched anatomical prior, univariate selection and Elastic-Net match using all prior voxels (±3 pts; L1 within ±5 pts).\n"
             "Without a prior, cluster-preserving selection is essential at small-to-moderate N, outperforms fixed parcellations, and must be nested inside group-respecting folds.",
             fontsize=7.8, fontweight="bold", color="#104f38", ha="center", va="center", linespacing=1.35)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"Graphical_Abstract.{ext}"), dpi=300, facecolor=SURFACE)
    print("Graphical_Abstract.{pdf,png} written to", out_dir)


if __name__ == "__main__":
    main()
