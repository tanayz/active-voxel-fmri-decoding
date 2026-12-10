"""Figure 5: Cross-subject MNI152 evaluation on the 94-subject Brainomics Functional Localizer dataset.

(A) Group-level MNI152 axial, coronal, and sagittal slices showing the fraction of outer subject-grouped
    training folds in which each voxel was among the top 1,000 of 40,786 whole-brain MNI voxels, overlaid
    on the MNI152 structural template with the 16-region Harvard-Oxford cortical prior outline (blue).
(B) Sample-size scaling curve across N in {12, 24, 48, 94} subjects (6-way fine-grained cognitive and
    retinotopic decoding; chance = 1/6), showing the whole-brain selection gain narrowing from +12.8 points
    at N = 12 to +2.2 points at N = 94 while selection inside the anatomical prior remains flat.
(C) 94-subject nested 10-fold accuracy across dimensionality controls (Harvard-Oxford prior, Schaefer-400
    parcellation, whole-brain controls, embedded l1, and whole brain minus prior) with 100-permutation null.

Usage: python make_fig5.py MAPS_DIR LOCALIZER_JSON OUT_DIR
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import nibabel as nib
from nilearn import datasets, image
import numpy as np

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
NULL_GRAY = "#9a9891"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e4df", "#ffffff"
SEQ = LinearSegmentedColormap.from_list("seq_orange", ["#fbd3bf", "#eb6834", "#8a2c0b"])
SLAB = 2


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=7.2, length=3, width=0.8)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def show_mni_slice(ax, bg, fq, pr, zooms, plane, idx, title):
    lo, hi = max(idx - SLAB, 0), min(idx + SLAB + 1, bg.shape[{"sagittal": 0, "coronal": 1, "axial": 2}[plane]])
    # Note: Localizer affine has x-axis [-3, 0, 0] (RAS/LAS: index 0 runs R->L when diag[0]=-3)
    if plane == "axial":
        b = np.mean(bg[:, :, lo:hi], axis=2).T[:, ::-1]
        f = np.max(fq[:, :, lo:hi], axis=2).T[:, ::-1]
        v = np.max(pr[:, :, lo:hi], axis=2).T[:, ::-1] > 0
        w, h = abs(zooms[0]), abs(zooms[1])
    elif plane == "coronal":
        b = np.mean(bg[:, lo:hi, :], axis=1).T[:, ::-1]
        f = np.max(fq[:, lo:hi, :], axis=1).T[:, ::-1]
        v = np.max(pr[:, lo:hi, :], axis=1).T[:, ::-1] > 0
        w, h = abs(zooms[0]), abs(zooms[2])
    else:
        b = np.mean(bg[lo:hi, :, :], axis=0).T
        f = np.max(fq[lo:hi, :, :], axis=0).T
        v = np.max(pr[lo:hi, :, :], axis=0).T > 0
        w, h = abs(zooms[1]), abs(zooms[2])
    ext = [0, b.shape[1] * w, 0, b.shape[0] * h]
    pos_bg = bg[bg > 0]
    ax.imshow(b, cmap="gray", origin="lower", extent=ext,
              vmin=np.percentile(pos_bg, 5), vmax=np.percentile(pos_bg, 99), interpolation="bilinear")
    ax.imshow(np.ma.masked_where(f <= 0, f), cmap=SEQ, vmin=0, vmax=1, origin="lower", extent=ext,
              interpolation="nearest")
    if v.any():
        ax.contour(v.astype(float), levels=[0.5], colors=BLUE, linewidths=0.85, origin="lower", extent=ext)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=7.3, color=INK2, pad=2)


def main():
    maps_dir, loc_json, out_dir = sys.argv[1:4]
    loc = json.load(open(loc_json))
    fq_img = nib.load(os.path.join(maps_dir, "localizer_mni_selection_freq.nii.gz"))
    pr_img = nib.load(os.path.join(maps_dir, "localizer_mni_prior_mask.nii.gz"))
    mni_t1 = datasets.load_mni152_template(resolution=2)
    t1_res = image.resample_to_img(mni_t1, fq_img, interpolation="continuous", force_resample=True, copy_header=True)

    fq = fq_img.get_fdata()
    pr = pr_img.get_fdata() > 0
    bg = t1_res.get_fdata()
    zooms = fq_img.header.get_zooms()[:3]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.8, "text.color": INK,
                         "axes.labelcolor": INK2, "axes.titlecolor": INK})
    fig = plt.figure(figsize=(7.2, 5.5))
    fig.patch.set_facecolor(SURFACE)

    gs_top = fig.add_gridspec(1, 4, top=0.90, bottom=0.58, wspace=0.05, left=0.04, right=0.98)
    gs_bot = fig.add_gridspec(1, 2, top=0.43, bottom=0.14, wspace=0.54, left=0.075, right=0.98,
                              width_ratios=[1.0, 1.18])

    # Choose informative slices: calcarine/temporal axial, dorsal parietal axial, coronal, left perisylvian sagittal
    z1 = int(np.argmax((fq * pr).sum(axis=(0, 1))))
    lower_z = [int(z) for z in range(3, max(4, z1 - 3))]
    z2 = max(lower_z, key=lambda z: float(fq[:, :, z].sum())) if lower_z else max(2, z1 - 4)
    z_lo, z_hi = min(z1, z2), max(z1, z2)
    y_cor = int(np.argmax(fq.sum(axis=(0, 2))))
    # Pick left-hemisphere sagittal peak (x_mm < -30) to show left reading/language cortex
    left_xs = [i for i in range(fq.shape[0]) if nib.affines.apply_affine(fq_img.affine, [i, 0, 0])[0] < -35]
    x_sag = max(left_xs, key=lambda i: float(fq[i, :, :].sum())) if left_xs else int(np.argmax(fq.sum(axis=(1, 2))))

    mni_coords = lambda i, j, k: nib.affines.apply_affine(fq_img.affine, [i, j, k])
    _, _, mz1 = mni_coords(0, 0, z_lo)
    _, _, mz2 = mni_coords(0, 0, z_hi)
    _, my_c, _ = mni_coords(0, y_cor, 0)
    mx_s, _, _ = mni_coords(x_sag, 0, 0)

    show_mni_slice(fig.add_subplot(gs_top[0, 0]), bg, fq, pr, zooms, "axial", z_lo, f"axial z = {mz1:+.0f} mm")
    show_mni_slice(fig.add_subplot(gs_top[0, 1]), bg, fq, pr, zooms, "axial", z_hi, f"axial z = {mz2:+.0f} mm")
    show_mni_slice(fig.add_subplot(gs_top[0, 2]), bg, fq, pr, zooms, "coronal", y_cor, f"coronal y = {my_c:+.0f} mm")
    show_mni_slice(fig.add_subplot(gs_top[0, 3]), bg, fq, pr, zooms, "sagittal", x_sag, f"sagittal x = {mx_s:+.0f} mm")

    fig.text(0.04, 0.955,
             "A  Group MNI152 selection stability across 94 subjects (top 1,000 of 40,786 voxels, training folds only)",
             fontsize=8.6, fontweight="bold", color=INK, ha="left")
    cax = fig.add_axes([0.28, 0.535, 0.24, 0.012])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=SEQ, norm=plt.Normalize(0, 1)), cax=cax, orientation="horizontal")
    cb.set_ticks([0, 0.5, 1]); cb.set_ticklabels(["0", "0.5", "1"])
    cb.ax.tick_params(labelsize=6.2, colors=INK2, length=2); cb.outline.set_visible(False)
    cax.set_xlabel("fraction of folds selected (48.8% in prior, 3.2×, p < 10⁻¹³¹)", fontsize=6.3, color=INK2, labelpad=2)
    fig.text(0.57, 0.538, "— Harvard-Oxford 16-ROI prior outline", color=BLUE, fontsize=6.5, ha="left", va="center")

    # (B) Sample-size scaling curve N = 12, 24, 48, 94
    axB = fig.add_subplot(gs_bot[0, 0])
    style(axB)
    ns = [12, 24, 48, 94]
    sc = loc["scaling_curve"]
    wb_sel = [sc[str(n)]["wb_sel"] for n in ns]
    wb_no = [sc[str(n)]["wb_nosel"] for n in ns]
    pr_no = [sc[str(n)]["prior_nosel"] for n in ns]
    pr_sel = [sc[str(n)]["prior_sel"] for n in ns]

    axB.plot(ns, wb_sel, "-o", color=AQUA, lw=1.6, ms=4.8, mec=SURFACE, mew=0.7, label="whole brain, + selection")
    axB.plot(ns, wb_no, "--o", color=NULL_GRAY, lw=1.4, ms=4.5, mec=SURFACE, mew=0.7, label="whole brain, no selection")
    axB.plot(ns, pr_no, "-s", color=BLUE, lw=1.5, ms=4.4, mec=SURFACE, mew=0.7, label="prior (Harvard-Oxford), no sel.")
    axB.plot(ns, pr_sel, ":s", color=ORANGE, lw=1.4, ms=4.2, mfc=SURFACE, mec=ORANGE, mew=1.0, label="prior, + selection")

    for n_val, y_hi, y_lo in zip(ns, wb_sel, wb_no):
        gap = 100 * (y_hi - y_lo)
        axB.annotate(f"+{gap:.1f}", xy=(n_val, y_hi), xytext=(0, 5),
                     textcoords="offset points", fontsize=6.2, color=AQUA, fontweight="bold", ha="center", va="bottom")

    axB.set_xscale("log")
    axB.set_xticks(ns); axB.set_xticklabels([str(n) for n in ns])
    axB.minorticks_off()
    axB.set_xlim(10, 112); axB.set_ylim(0.73, 1.015)
    axB.set_xlabel("number of subjects N (6 maps/subject)")
    axB.set_ylabel("nested 10-fold accuracy")
    axB.set_title("B  Sample-size scaling (MNI, 6-way)", loc="left", fontsize=8.5, fontweight="bold")
    axB.legend(loc="upper center", bbox_to_anchor=(0.48, -0.24), ncol=1, frameon=False, fontsize=6.1,
               handletextpad=0.4)

    # (C) 94-subject dimensionality-control comparison
    axC = fig.add_subplot(gs_bot[0, 1])
    style(axC)
    arms = loc["arms"]
    items = [
        ("WB + active-voxel", arms["wb/active_voxel"]["mean"], arms["wb/active_voxel"]["sd"], AQUA),
        ("WB, no selection", arms["wb/no_selection"]["mean"], arms["wb/no_selection"]["sd"], NULL_GRAY),
        ("WB, embedded L1", arms["wb/l1_logreg"]["mean"], arms["wb/l1_logreg"]["sd"], ORANGE),
        ("WB minus prior + sel.", arms["minus_prior/active_voxel"]["mean"], arms["minus_prior/active_voxel"]["sd"], ORANGE),
        ("WB, PCA", arms["wb/pca_c1"]["mean"], arms["wb/pca_c1"]["sd"], NULL_GRAY),
        ("Schaefer-400 parcels", arms["wb/schaefer400"]["mean"], arms["wb/schaefer400"]["sd"], BLUE),
        ("Prior + active-voxel", arms["prior/active_voxel"]["mean"], arms["prior/active_voxel"]["sd"], ORANGE),
        ("Prior, no selection", arms["prior/no_selection"]["mean"], arms["prior/no_selection"]["sd"], BLUE),
    ]
    y_pos = np.arange(len(items))[::-1]
    axC.xaxis.grid(True, color=GRID, linewidth=0.6)
    axC.yaxis.grid(False)
    for yp, (lab, mean, sd, col) in zip(y_pos, items):
        axC.hlines(yp, mean - sd, mean + sd, color=col, lw=1.4, zorder=3)
        axC.scatter([mean], [yp], s=34, color=col, edgecolor=SURFACE, linewidth=0.9, zorder=4)
        axC.text(min(mean + sd + 0.008, 0.995), yp, f"{mean:.3f}", fontsize=6.3, color=INK2, va="center")

    axC.set_yticks(y_pos)
    axC.set_yticklabels([it[0] for it in items], fontsize=6.8)
    axC.set_xlim(0.84, 1.025)
    axC.set_xlabel("nested 10-fold accuracy (mean ± SD; chance = 0.167, null = 0.165)")
    axC.set_title("C  Controls at N = 94 subjects", loc="left", fontsize=8.5, fontweight="bold")

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"fig5_localizer.{ext}"), dpi=300, facecolor=SURFACE, bbox_inches="tight")
    print("fig5_localizer.{pdf,png} written to", out_dir)


if __name__ == "__main__":
    main()
