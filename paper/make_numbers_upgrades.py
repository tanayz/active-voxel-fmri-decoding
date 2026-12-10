"""Generate paper/numbers_upgrades.tex -- LaTeX macros for the three upgrades:
  1. Correlated-feature closed-form selection-bias validation (correlated_selection_bias.json)
  2. Cross-subject MNI152 94-subject Brainomics Localizer benchmark (localizer_94subj_results.json)
  3. Embedded multivariate sparsity (l1, elastic-net) and 3D Ward parcellation on Haxby (haxby_modern_controls.json)

Usage: python make_numbers_upgrades.py <extras_dir> [out_tex_path]
"""
import glob
import json
import math
import os
import sys

import numpy as np
from scipy import stats

EXTRAS = sys.argv[1]
OUT_TEX = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(__file__), "numbers_upgrades.tex")
macros = {}


def pts(x):
    return f"{100 * x:.1f}"


def spts(x):
    return f"${100 * x:+.1f}$"


def f3(x):
    return f"{x:.3f}"


def tost_subj(d_pts, margin_pts):
    d_pts = np.asarray(d_pts, dtype=float)
    n = len(d_pts)
    se = d_pts.std(ddof=1) / np.sqrt(n)
    return float(max(stats.t.sf((d_pts.mean() + margin_pts) / se, n - 1),
                     stats.t.cdf((d_pts.mean() - margin_pts) / se, n - 1)))


def sci_pow10(p_val):
    if p_val <= 0:
        return "10^{-300}"
    exp = int(math.ceil(math.log10(p_val)))
    return f"10^{{{exp}}}"


# ---- 1. Correlated closed-form selection-bias validation ------------------------------------------
corr_path = os.path.join(EXTRAS, "correlated_selection_bias.json")
if os.path.isfile(corr_path):
    cd = json.load(open(corr_path))
    cs = cd["summary"]
    smoothed = [r for r in cd["sim_rows"] if r["sigma_vox"] > 0]
    macros["corrNsim"] = str(len(cd["sim_rows"]))
    macros["corrNsmoothed"] = str(len(smoothed))
    macros["corrNprobes"] = str(cd["n_probes"])
    macros["corrIidMaeCent"] = f"{cs['smoothed_mae_iid_centroid_pts']:.1f}"
    macros["corrEffMaeCent"] = f"{cs['smoothed_mae_corr_centroid_pts']:.1f}"
    macros["corrIidMaeLR"] = f"{cs['smoothed_mae_iid_logreg_pts']:.1f}"
    macros["corrEffMaeLR"] = f"{cs['smoothed_mae_corr_logreg_pts']:.1f}"
    macros["corrEffMaxCent"] = f"{cs['all_max_err_corr_centroid_pts']:.1f}"

    sp_errs_iid, sp_errs_corr, sp_bs_100 = [], [], []
    sp_pred100, sp_obs100 = [], []
    for subj in ["04799", "04820", "04847"]:
        by_k = cd["starplus_null"][subj]["by_k"]
        sp_bs_100.append(by_k["100"]["b_s"])
        sp_pred100.append(by_k["100"]["pred_corr"])
        sp_obs100.append(by_k["100"]["obs_null_leak_centroid"])
        for entry in by_k.values():
            sp_errs_iid.append(abs(entry["pred_iid"] - entry["obs_null_leak_centroid"]))
            sp_errs_corr.append(abs(entry["pred_corr"] - entry["obs_null_leak_centroid"]))
    macros["corrSpIidMae"] = pts(np.mean(sp_errs_iid))
    macros["corrSpEffMae"] = pts(np.mean(sp_errs_corr))
    macros["corrSpBsRange"] = f"{min(sp_bs_100):.1f}--{max(sp_bs_100):.1f}"
    macros["corrSpPredRange"] = f"{min(sp_pred100):.3f}--{max(sp_pred100):.3f}"
    macros["corrSpObsRange"] = f"{min(sp_obs100):.3f}--{max(sp_obs100):.3f}"

# ---- 2. 94-subject MNI152 Brainomics Localizer ----------------------------------------------------
loc_path = os.path.join(EXTRAS, "localizer_94subj_results.json")
if os.path.isfile(loc_path):
    ld = json.load(open(loc_path))
    la = ld["arms"]
    ls = ld["stats"]
    lp = ld["permutation"]
    lan = ld["anatomy"]
    lsc = ld["scaling_curve"]
    lbc = ld["binary_closed_form_check"]

    macros["locNsubj"] = str(ld["n_subjects"])
    macros["locNex"] = str(ld["n_examples"])
    macros["locTotalSubj"] = str(6 + 3 + ld["n_subjects"])
    macros["locPwb"] = f"{ld['p_wb']:,}"
    macros["locPprior"] = f"{ld['p_prior']:,}"
    macros["locPminusPrior"] = f"{ld['p_wb'] - ld['p_prior']:,}"
    macros["locPriorSharePct"] = f"{100 * ld['prior_share']:.1f}\\%"
    macros["locNschaefer"] = str(ld["n_schaefer_parcels"])

    macros["locPriorNoSel"] = f3(la["prior/no_selection"]["mean"])
    macros["locPriorNoSelSD"] = f3(la["prior/no_selection"]["sd"])
    macros["locPriorSel"] = f3(la["prior/active_voxel"]["mean"])
    macros["locPriorSelSD"] = f3(la["prior/active_voxel"]["sd"])
    macros["locPriorStrict"] = f3(la["prior/sumf_strict"]["mean"])
    macros["locPriorStrictSD"] = f3(la["prior/sumf_strict"]["sd"])
    macros["locPriorStrictDeltaPts"] = spts(la["prior/sumf_strict"]["mean"] - la["prior/no_selection"]["mean"])
    macros["locPriorLOne"] = f3(la["prior/l1_logreg"]["mean"])
    macros["locPriorLOneSD"] = f3(la["prior/l1_logreg"]["sd"])
    macros["locPriorLOneDeltaPts"] = spts(la["prior/l1_logreg"]["mean"] - la["prior/no_selection"]["mean"])
    macros["locPriorDeltaPts"] = f"${ls['prior_sel_minus_nosel_pts']:+.1f}$"
    macros["locPriorP"] = f"{ls['prior_p']:.2f}"
    macros["locPriorTostFiveP"] = f"{ls['prior_tost_5pts_p']:.3f}"

    macros["locWbNoSel"] = f3(la["wb/no_selection"]["mean"])
    macros["locWbNoSelSD"] = f3(la["wb/no_selection"]["sd"])
    macros["locWbStrongC"] = f3(la["wb/no_selection_strong_c"]["mean"])
    macros["locWbSel"] = f3(la["wb/active_voxel"]["mean"])
    macros["locWbSelSD"] = f3(la["wb/active_voxel"]["sd"])
    macros["locWbDeltaPts"] = f"{ls['wb_sel_minus_nosel_pts']:.1f}"
    macros["locWbSumfCOne"] = f3(la["wb/sumf_c1"]["mean"])
    macros["locWbAnovaCOne"] = f3(la["wb/anova_c1"]["mean"])
    macros["locWbRandomCOne"] = f3(la["wb/random_c1"]["mean"])
    macros["locWbVarCOne"] = f3(la["wb/variance_c1"]["mean"])
    macros["locWbPcaCOne"] = f3(la["wb/pca_c1"]["mean"])
    macros["locWbLOne"] = f3(la["wb/l1_logreg"]["mean"])
    macros["locWbLOneSD"] = f3(la["wb/l1_logreg"]["sd"])
    macros["locWbLOneInPriorPct"] = f"{100 * la['wb/l1_logreg']['prior_overlap']['mean_in_prior_frac']:.1f}\\%"
    macros["locWbLOneEnrich"] = f"{la['wb/l1_logreg']['prior_overlap']['mean_enrichment']:.1f}"
    macros["locWbSchaefer"] = f3(la["wb/schaefer400"]["mean"])
    macros["locWbSchaeferSD"] = f3(la["wb/schaefer400"]["sd"])
    macros["locWbSelVsSchaeferPts"] = pts(la["wb/active_voxel"]["mean"] - la["wb/schaefer400"]["mean"])
    macros["locWbSelVsPriorPts"] = pts(la["wb/active_voxel"]["mean"] - la["prior/no_selection"]["mean"])
    macros["locMinusPrior"] = f3(la["minus_prior/active_voxel"]["mean"])
    macros["locMinusPriorSD"] = f3(la["minus_prior/active_voxel"]["sd"])

    # Sample-size scaling macros
    macros["locScaleTwelveWbNo"] = f3(lsc["12"]["wb_nosel"])
    macros["locScaleTwelveWbSel"] = f3(lsc["12"]["wb_sel"])
    macros["locScaleTwelveGainPts"] = f"{lsc['12']['wb_gain_pts']:.1f}"
    macros["locScaleTwelvePrDeltaPts"] = f"${lsc['12']['prior_delta_pts']:+.1f}$"
    macros["locScaleTwentyFourWbNo"] = f3(lsc["24"]["wb_nosel"])
    macros["locScaleTwentyFourWbSel"] = f3(lsc["24"]["wb_sel"])
    macros["locScaleTwentyFourGainPts"] = f"{lsc['24']['wb_gain_pts']:.1f}"
    macros["locScaleFortyEightWbNo"] = f3(lsc["48"]["wb_nosel"])
    macros["locScaleFortyEightWbSel"] = f3(lsc["48"]["wb_sel"])
    macros["locScaleFortyEightGainPts"] = f"{lsc['48']['wb_gain_pts']:.1f}"

    # Coarse 4-way
    macros["locCoarseWbNo"] = f3(ld["coarse4_summary"]["wb_nosel"])
    macros["locCoarseWbSel"] = f3(ld["coarse4_summary"]["wb_sel"])
    macros["locCoarseGainPts"] = pts(ld["coarse4_summary"]["wb_sel"] - ld["coarse4_summary"]["wb_nosel"])
    macros["locCoarsePriorNo"] = f3(ld["coarse4_summary"]["prior_nosel"])
    macros["locCoarsePriorSel"] = f3(ld["coarse4_summary"]["prior_sel"])

    # Anatomy & permutations
    macros["locAnatFiveHFrac"] = f"{100 * lan['500']['mean_in_prior_frac']:.1f}\\%"
    macros["locAnatFiveHEnrich"] = f"{lan['500']['mean_enrichment']:.1f}"
    macros["locAnatFiveHMaxP"] = sci_pow10(lan["500"]["max_hypergeom_p"])
    macros["locAnatOneKFrac"] = f"{100 * lan['1000']['mean_in_prior_frac']:.1f}\\%"
    macros["locAnatOneKEnrich"] = f"{lan['1000']['mean_enrichment']:.1f}"
    macros["locAnatTwoKFrac"] = f"{100 * lan['2000']['mean_in_prior_frac']:.1f}\\%"
    macros["locAnatTwoKEnrich"] = f"{lan['2000']['mean_enrichment']:.1f}"
    macros["locPermN"] = str(lp["n_perm"])
    macros["locPermPfloor"] = f"{lp['prior_p']:.4f}"
    macros["locPriorNull"] = f3(lp["prior_null_mean"])
    macros["locMinusNull"] = f3(lp["minus_prior_null_mean"])
    macros["locMinusFixedObs"] = f3(lp["minus_prior_fixed_obs"])
    macros["locLeakySixWayNull"] = f3(lp["null_leaky_wb_6way_mean"])
    macros["locLeakySixWayNullPct"] = f"{100 * lp['null_leaky_wb_6way_mean']:.1f}\\%"

    # Closed-form check on MNI 40,786 voxels
    macros["locCfBs"] = f"{lbc['b_s']:.1f}"
    macros["locCfKeff"] = f"{lbc['k_eff']:.1f}"
    macros["locCfPredIid"] = f3(lbc["pred_iid"])
    macros["locCfPredCorr"] = f3(lbc["pred_corr"])
    macros["locCfObsCent"] = f3(lbc["obs_null_leak_centroid"])
    macros["locCfErrPts"] = pts(abs(lbc["pred_corr"] - lbc["obs_null_leak_centroid"]))
    macros["locCfIidErrPts"] = pts(abs(lbc["pred_iid"] - lbc["obs_null_leak_centroid"]))

    # Table rows for 94-subject Localizer controls
    loc_rows = [
        ("Harvard--Oxford prior (6,223 voxels)", "None (all prior voxels)",
         f"{f3(la['prior/no_selection']['mean'])} $\\pm$ {f3(la['prior/no_selection']['sd'])}", "--"),
        ("", "Summed one-vs-rest $F$ ($k\\in\\mathcal{K}\\cup\\{\\mathrm{all}\\}$)",
         f"{f3(la['prior/active_voxel']['mean'])} $\\pm$ {f3(la['prior/active_voxel']['sd'])}",
         f"${ls['prior_sel_minus_nosel_pts']:+.1f}$"),
        ("", "Summed one-vs-rest $F$ (strict subset, $C=1$)",
         f"{f3(la['prior/sumf_strict']['mean'])} $\\pm$ {f3(la['prior/sumf_strict']['sd'])}",
         spts(la["prior/sumf_strict"]["mean"] - la["prior/no_selection"]["mean"])),
        ("", "Embedded $\\ell_1$ logistic regression",
         f"{f3(la['prior/l1_logreg']['mean'])} $\\pm$ {f3(la['prior/l1_logreg']['sd'])}",
         spts(la["prior/l1_logreg"]["mean"] - la["prior/no_selection"]["mean"])),
        ("Whole brain (40,786 voxels)", "None (all voxels, $\\ell_2$)",
         f"{f3(la['wb/no_selection']['mean'])} $\\pm$ {f3(la['wb/no_selection']['sd'])}", "--"),
        ("", "None (strong $\\ell_2$, $C$ down to $10^{-4}$)",
         f"{f3(la['wb/no_selection_strong_c']['mean'])} $\\pm$ {f3(la['wb/no_selection_strong_c']['sd'])}",
         spts(la["wb/no_selection_strong_c"]["mean"] - la["wb/no_selection"]["mean"])),
        ("", "Summed one-vs-rest $F$ (Eq.~\\ref{eq:score})",
         f"{f3(la['wb/active_voxel']['mean'])} $\\pm$ {f3(la['wb/active_voxel']['sd'])}",
         spts(la["wb/active_voxel"]["mean"] - la["wb/no_selection"]["mean"])),
        ("", "Multi-class ANOVA $F$ ($C=1$)",
         f"{f3(la['wb/anova_c1']['mean'])} $\\pm$ {f3(la['wb/anova_c1']['sd'])}",
         spts(la["wb/anova_c1"]["mean"] - la["wb/no_selection"]["mean"])),
        ("", "Embedded $\\ell_1$ logistic regression",
         f"{f3(la['wb/l1_logreg']['mean'])} $\\pm$ {f3(la['wb/l1_logreg']['sd'])}",
         spts(la["wb/l1_logreg"]["mean"] - la["wb/no_selection"]["mean"])),
        ("", "Random voxels ($C=1$)",
         f"{f3(la['wb/random_c1']['mean'])} $\\pm$ {f3(la['wb/random_c1']['sd'])}",
         spts(la["wb/random_c1"]["mean"] - la["wb/no_selection"]["mean"])),
        ("", "Highest-variance voxels ($C=1$)",
         f"{f3(la['wb/variance_c1']['mean'])} $\\pm$ {f3(la['wb/variance_c1']['sd'])}",
         spts(la["wb/variance_c1"]["mean"] - la["wb/no_selection"]["mean"])),
        ("", "Principal components ($C=1$)",
         f"{f3(la['wb/pca_c1']['mean'])} $\\pm$ {f3(la['wb/pca_c1']['sd'])}",
         spts(la["wb/pca_c1"]["mean"] - la["wb/no_selection"]["mean"])),
        ("Cortical parcellation (366 parcels)", "Schaefer-2018 functional atlas",
         f"{f3(la['wb/schaefer400']['mean'])} $\\pm$ {f3(la['wb/schaefer400']['sd'])}",
         spts(la["wb/schaefer400"]["mean"] - la["wb/no_selection"]["mean"])),
        ("Whole brain minus prior (34,563 voxels)", "Summed one-vs-rest $F$",
         f"{f3(la['minus_prior/active_voxel']['mean'])} $\\pm$ {f3(la['minus_prior/active_voxel']['sd'])}",
         spts(la["minus_prior/active_voxel"]["mean"] - la["wb/no_selection"]["mean"])),
    ]
    tlines = []
    for pool_lbl, ctrl_lbl, acc_str, d_str in loc_rows:
        if pool_lbl and tlines:
            tlines[-1] += " \\addlinespace"
        tlines.append(f"{pool_lbl} & {ctrl_lbl} & {acc_str} & {d_str} \\\\")
    macros["locTableRows"] = " ".join(tlines)

# ---- 3. Haxby embedded sparsity & 3D spatial Ward parcellation ------------------------------------
mod_subj = {}
for p in sorted(glob.glob(os.path.join(EXTRAS, "mod_ctrl_*.json"))):
    d = json.load(open(p))
    mod_subj.update(d["subjects"])
if os.path.isfile(os.path.join(EXTRAS, "haxby_modern_controls.json")):
    mod_subj.update(json.load(open(os.path.join(EXTRAS, "haxby_modern_controls.json")))["subjects"])

base_subj = {}
for p in sorted(glob.glob(os.path.join(EXTRAS, "sel_robust_*.json"))):
    base_subj.update(json.load(open(p))["subjects"])

mod_complete = len(mod_subj) == 6 and len(base_subj) == 6 and all(
    all(f"{pool}/{k}" in mod_subj[str(i)]["arms"] for pool in ("wb", "vt") for k in ("l1_logreg", "enet_logreg", "ward_parcel"))
    for i in range(1, 7)
)
if mod_complete:
    ids = [str(i) for i in range(1, 7)]
    wb_none = np.array([base_subj[s]["arms"]["wb/none/logreg"]["mean"] for s in ids])
    vt_none = np.array([base_subj[s]["arms"]["vt/none/logreg"]["mean"] for s in ids])

    for key, tag in [("l1_logreg", "LOneLR"), ("enet_logreg", "Enet"), ("ward_parcel", "Ward")]:
        wb_v = np.array([mod_subj[s]["arms"][f"wb/{key}"]["mean"] for s in ids])
        vt_v = np.array([mod_subj[s]["arms"][f"vt/{key}"]["mean"] for s in ids])
        d_wb = wb_v - wb_none
        d_vt = vt_v - vt_none
        macros[f"hxMod{tag}WB"] = f3(wb_v.mean())
        macros[f"hxMod{tag}WBdelta"] = spts(d_wb.mean())
        macros[f"hxMod{tag}WBabs"] = pts(abs(d_wb.mean()))
        macros[f"hxMod{tag}WBpos"] = str(int((np.round(100 * d_wb, 1) > 0).sum()))
        macros[f"hxMod{tag}VT"] = f3(vt_v.mean())
        macros[f"hxMod{tag}VTdelta"] = spts(d_vt.mean())
        macros[f"hxMod{tag}VTabs"] = pts(abs(d_vt.mean()))
        macros[f"hxMod{tag}VTpos"] = str(int((np.round(100 * d_vt, 1) > 0).sum()))
        macros[f"hxMod{tag}VTtostThree"] = f"{tost_subj(100 * d_vt, 3.0):.3f}"
        macros[f"hxMod{tag}VTtostFive"] = f"{tost_subj(100 * d_vt, 5.0):.3f}"

    wb_l1 = np.array([mod_subj[s]["arms"]["wb/l1_logreg"]["mean"] for s in ids])
    wb_en = np.array([mod_subj[s]["arms"]["wb/enet_logreg"]["mean"] for s in ids])
    macros["hxEnetMinusLOneWBpts"] = spts((wb_en - wb_l1).mean())
    macros["hxEnetMinusLOneWBabs"] = pts(abs((wb_en - wb_l1).mean()))
    macros["hxEnetBeatsLOnePos"] = str(int((np.round(100 * (wb_en - wb_l1), 1) > 0).sum()))

    # Anatomical convergence of embedded L1 (and Elastic-Net if recorded) on whole-brain Haxby
    enr = [mod_subj[s]["arms"]["wb/l1_logreg"]["vt_overlap"]["mean_enrichment"] for s in ids]
    fr = [100 * mod_subj[s]["arms"]["wb/l1_logreg"]["vt_overlap"]["mean_in_vt_frac"] for s in ids]
    nnz = [mod_subj[s]["arms"]["wb/l1_logreg"]["mean_nnz"] for s in ids]
    max_p = max(mod_subj[s]["arms"]["wb/l1_logreg"]["vt_overlap"]["max_hypergeom_p"] for s in ids)
    macros["hxLOneEnrichRange"] = f"{min(enr):.0f}--{max(enr):.0f}"
    macros["hxLOneEnrichMean"] = f"{np.mean(enr):.0f}"
    macros["hxLOneInVTRange"] = f"{min(fr):.1f}--{max(fr):.1f}\\%"
    macros["hxLOneNnzRange"] = f"{min(nnz):.0f}--{max(nnz):.0f}"
    macros["hxLOneMaxP"] = sci_pow10(max_p)

    if all("vt_overlap" in mod_subj[s]["arms"]["wb/enet_logreg"] for s in ids):
        enr_e = [mod_subj[s]["arms"]["wb/enet_logreg"]["vt_overlap"]["mean_enrichment"] for s in ids]
        fr_e = [100 * mod_subj[s]["arms"]["wb/enet_logreg"]["vt_overlap"]["mean_in_vt_frac"] for s in ids]
        nnz_e = [mod_subj[s]["arms"]["wb/enet_logreg"]["mean_nnz"] for s in ids]
        max_pe = max(mod_subj[s]["arms"]["wb/enet_logreg"]["vt_overlap"]["max_hypergeom_p"] for s in ids)
        macros["hxEnetEnrichRange"] = f"{min(enr_e):.0f}--{max(enr_e):.0f}"
        macros["hxEnetEnrichMean"] = f"{np.mean(enr_e):.0f}"
        macros["hxEnetInVTRange"] = f"{min(fr_e):.1f}--{max(fr_e):.1f}\\%"
        macros["hxEnetNnzRange"] = f"{min(nnz_e):.0f}--{max(nnz_e):.0f}"
        macros["hxEnetMaxP"] = sci_pow10(max_pe)

    mod_lines = []
    subj_wb_lines = []
    subj_vt_lines = []
    for i_row, (key, label, short_lbl) in enumerate([
        ("l1_logreg", "Embedded $\\ell_1$ penalty", "Embedded $\\ell_1$ penalty"),
        ("enet_logreg", "Elastic-net penalty ($\\ell_1/\\ell_2=0.5$)", "Elastic-net ($\\ell_1/\\ell_2=0.5$)"),
        ("ward_parcel", "3D spatial Ward parcellation", "3D spatial Ward parcellation"),
    ]):
        wb_v = np.array([mod_subj[s]["arms"][f"wb/{key}"]["mean"] for s in ids])
        vt_v = np.array([mod_subj[s]["arms"][f"vt/{key}"]["mean"] for s in ids])
        d_wb, d_vt = wb_v - wb_none, vt_v - vt_none
        p_wb_cnt = int((np.round(100 * d_wb, 1) > 0).sum())
        p_vt_cnt = int((np.round(100 * d_vt, 1) > 0).sum())
        clf_col = "Sparse / parcellated logistic" if i_row == 0 else ""
        mod_lines.append(
            f"{clf_col} & {label} & {f3(wb_v.mean())} & {spts(d_wb.mean())} ({p_wb_cnt}/6) "
            f"& {f3(vt_v.mean())} & {spts(d_vt.mean())} ({p_vt_cnt}/6) \\\\"
        )
        wb_cells = " & ".join(f3(x) for x in wb_v)
        vt_cells = " & ".join(f3(x) for x in vt_v)
        subj_wb_lines.append(f"Logistic regression & {short_lbl} & {wb_cells} \\\\")
        subj_vt_lines.append(f"Logistic regression & {short_lbl} & {vt_cells} \\\\")

    macros["hxModRows"] = " ".join(mod_lines)
    macros["hxModSubjWBrows"] = " ".join(subj_wb_lines)
    macros["hxModSubjVTrows"] = " ".join(subj_vt_lines)

    out_dir_tex = os.path.dirname(os.path.abspath(OUT_TEX))
    for cand in ("numbers_tmlr.tex", "numbers_robustness.tex"):
        tmlr_tex = os.path.join(out_dir_tex, cand)
        if os.path.isfile(tmlr_tex):
            for line in open(tmlr_tex, encoding="utf-8"):
                if line.startswith(r"\newcommand{\rbSubjRows}{"):
                    rb_sr = line[len(r"\newcommand{\rbSubjRows}{"):-2]
                    sep = r"\addlinespace \multicolumn{8}{@{}l}{\emph{Prior (VT)}} \\"
                    if sep in rb_sr:
                        wb_p, vt_p = rb_sr.split(sep, 1)
                        macros["allRobustSubjRows"] = (
                            wb_p.strip() + " " + " ".join(subj_wb_lines)
                            + " " + sep + " "
                            + vt_p.strip() + " " + " ".join(subj_vt_lines)
                        )
            break

with open(OUT_TEX, "w", encoding="utf-8", newline="\n") as f:
    f.write("% AUTO-GENERATED by make_numbers_upgrades.py -- do not edit by hand\n")
    for k, v in macros.items():
        assert "\n" not in v, f"Newline in macro {k}"
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(f"wrote {len(macros)} macros to {OUT_TEX}; mod_ctrl complete: {mod_complete}")
