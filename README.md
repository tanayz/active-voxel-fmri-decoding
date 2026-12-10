# Anatomical Priors and Voxel Selection in fMRI Decoding

Code accompanying the paper *"Anatomical Priors and Voxel Selection as Interchangeable Dimensionality Controls in
fMRI Decoding: A Leakage-Free Study"* (Chowdhury, 2026). Preprint: Research Square,
doi:[10.21203/rs.3.rs-10828698/v2](https://doi.org/10.21203/rs.3.rs-10828698/v2).

This repository contains the scripts needed to reproduce every number, table, and figure reported in the paper across
103 subjects in three public fMRI datasets. It does not include exploratory/debugging scripts or abandoned experimental
variants that did not make it into the final results.

## Datasets

All three datasets are fetched automatically by the scripts on first run — no manual download needed.

- **StarPlus** (Mitchell et al., 2004; 3 subjects): downloaded directly from the CMU StarPlus archive via `urllib`.
- **Haxby** (Haxby et al., 2001; 6 subjects): downloaded via `nilearn.datasets.fetch_haxby`.
- **Brainomics Functional Localizer** (Pinel et al., 2007; Papadopoulos Orfanos et al., 2017; 94 subjects in MNI152 space): downloaded via `nilearn.datasets.fetch_localizer_contrasts`, paired with the Harvard–Oxford cortical atlas (`fetch_atlas_harvard_oxford`) and Schaefer-2018 400-parcel functional atlas (`fetch_atlas_schaefer_2018`).

## Setup

```bash
pip install -r requirements.txt
```

All scripts are CPU-compatible and self-contained (no cross-file imports) — each can be run directly, e.g.:

```bash
python starplus/starplus_glm_nested_cv.py
python localizer/localizer_94subj_nested_cv.py
```

Each script writes its results to a JSON file in the working directory (or `/kaggle/working/` if run inside a Kaggle
kernel).

## Script-to-result mapping

### StarPlus (`starplus/`)

| Script | Produces |
|---|---|
| `replicate_baselines.py` | Raw-window baseline and active-ROI selection — a reproduction of Chowdhury (2014)'s Algorithm 3.5.2 (rank ROIs by standalone accuracy, greedily average in the best-performing ones). |
| `starplus_glm_benchmark.py` | Pre-fix GLM beta-series pipeline with the feature-selection leakage bug described in the paper (voxel ranking computed once on the full dataset before cross-validation splitting). Included alongside the fixed version below so the leakage magnitude (13.7 points on one subject) is independently reproducible. |
| `starplus_glm_nested_cv.py` | Leak-free StarPlus result (GLM beta-series + active-voxel selection; 92.9% mean). |
| `starplus_permutation_test.py` | Permutation-test significance values for StarPlus. |
| `starplus_null_leakage.py` | The pre-fix rank-then-sweep protocol scored on randomly permuted labels (chance 0.5): shows it reports 92.5–95.2% on data with no signal. |
| `starplus_ablation.py` | StarPlus attribution ablation: beta-series features without vs. with active-voxel selection under the identical nested protocol (`k` grid extended by `"all"`, per-fold choices recorded), plus a permutation test of the no-selection arm repeating its full nested procedure. |

### Haxby (`haxby/`)

| Script | Produces |
|---|---|
| `haxby_vt_final.py` | **Primary Haxby VT analysis.** For every subject, from one procedure: (i) nested-CV accuracy of VT-restricted active-voxel selection with the per-fold chosen `k` recorded; (ii) the whole-VT no-selection baseline under the identical nested protocol; (iii) a permutation test repeating the *full* nested procedure under block-wise within-run label permutation. |
| `haxby_wholebrain_ablation.py` | Whole-brain (39,912-voxel) ablation, with vs. without selection under the nested protocol; `ARMS`/`C_VALUES` switches reproduce the strong-regularization check (`C` down to `1e-4`). |
| `haxby_selection_anatomy.py` | Anatomy of whole-brain selection (Figure 3, anatomy table): for every subject and leave-one-run-out fold, ranks all 39,912 voxels on training runs only and locates the top 500/1,000 relative to the VT mask (share in VT, enrichment, hypergeometric `p`, face/house overlap, distance and anterior–posterior position outside VT, per-voxel selection-frequency NIfTI maps); also evaluates whole brain *minus* VT. |
| `haxby_outside_vt_perm.py` | Block-wise within-run permutation test (`N=50`) of decoding from the whole brain minus VT (`k=1000, C=1`). |
| `haxby_selector_robustness.py` | Robustness of the selection-versus-prior comparison to the selector and classifier: summed one-vs-rest `F`, multi-class ANOVA `F`, random voxels, highest-variance voxels, principal components, linear SVM, and Gaussian-kernel SVM without and with selection. |
| `haxby_rbf_tuned.py` | Gaussian-kernel SVM arms with `C` and kernel width tuned in the inner loop on precomputed kernels. |
| `haxby_modern_controls.py` | Embedded multivariate sparsity (exact $\ell_1$ logistic regression and Elastic-Net $\ell_1/\ell_2=0.5$ logistic regression via working-set KKT-verified SpaRSA / `celer`) and unsupervised 3D spatial Ward parcellation on both the whole-brain and VT pools across all 6 subjects, plus hypergeometric VT enrichment of non-zero sparse weights. |
| `haxby_null_leakage.py` | The `nilearn` example (ungrouped `cv=5` and run-grouped) and pre-fix selection-before-split scored on real and block-permuted labels. |
| `haxby_ladder.py` | Step-by-step decomposition ladder from the `nilearn` tutorial pipeline to the standard whole-VT analysis. |
| `haxby_nilearn_baseline.py` | Pinned-version reproduction of `nilearn`'s `plot_haxby_multiclass.py` example under ungrouped `cv=5` vs. leave-one-run-out. |
| `haxby_benchmark.py` | Pre-fix leaky voxel-ranking pipeline used to quantify real-data leakage inflation (Appendix A). |
| `haxby_raw_nested_cv.py` | Leak-free raw-frame active-voxel selection, whole brain, all 6 subjects. |
| `haxby_raw_vt_nested_cv.py` | Earlier 11-fold inner-loop VT analysis variant (71.7% mean; Appendix E). |
| `haxby_vt_nested_cv.py` | GLM beta-series + VT-restricted active-voxel selection (Appendix E; 66.8% mean). |
| `haxby_raw_permutation_test.py` | Earlier fixed-pipeline permutation test of the whole-brain raw-frame track (kept for record; superseded by `haxby_vt_final.py`). |
| `haxby_hyperalignment_sanity.py` | Simplified cross-subject Procrustes alignment negative result (Appendix E). |

### Brainomics Functional Localizer (`localizer/`)

| Script | Produces |
|---|---|
| `localizer_94subj_nested_cv.py` | **94-subject MNI152 cross-subject benchmark (Figure 5, Localizer table).** Evaluates 6-way fine-grained cognitive and retinotopic decoding (`n = 564` contrast maps across 94 subjects; 10-fold outer / 4-fold inner subject-grouped nested CV) comparing a 16-region Harvard–Oxford cortical prior (6,223 voxels), active-voxel selection on the 40,786-voxel MNI brain mask, embedded $\ell_1$ logistic regression, Schaefer-2018 cortical parcellation (366 covered parcels), label-blind controls (random, variance, PCA), and whole brain minus prior. Also computes the sample-size scaling curve (`N = 12, 24, 48, 94`), coarse 4-way cross-system saturation check, group-level MNI152 selection-frequency NIfTI map, 100 within-subject label permutations, and MNI closed-form selection-bias check. |

### Simulation (`simulation/`)

| Script | Produces |
|---|---|
| `leakage_simulation.py` | Ground-truth simulation on pure noise in the Haxby layout: selection-before-split and ungrouped-CV bias as a function of voxel count and temporal autocorrelation (Figure 2). |
| `selection_bias_theory.py` | Closed-form approximation of selection-before-split accuracy on independent pure-noise features over 32 configurations. |
| `correlated_selection_bias.py` | Correlated-fMRI generalization of the closed-form selection-bias formula via split-half unlabeled Rademacher probing ($k_{\mathrm{eff}} = k / b_S(k)$), validated across smoothed 3D Gaussian random fields and real StarPlus single-trial beta-series null permutations (Figure 4C). |

### Paper numbers & figures (`paper/`)

| Script | Produces |
|---|---|
| `merge_haxby_final.py` | Merges per-subject `haxby_vt_final_s*.json` files into one verified results file. |
| `build_results.sh` | Master rebuild script for numbers, figures, and LaTeX compilation. |
| `make_numbers.py` | Generates primary LaTeX macros (`numbers.tex`). |
| `make_numbers_robustness.py` | Generates selector/classifier robustness and i.i.d. theory macros (`numbers_robustness.tex`). |
| `make_numbers_upgrades.py` | Generates `numbers_upgrades.tex` for the 94-subject MNI Localizer benchmark, Haxby embedded sparsity and 3D Ward parcellation controls, and correlated-fMRI closed-form selection-bias validation. |
| `selection_stats.py` | Nadeau–Bengio corrected resampled `t`-tests and TOST equivalence tests. |
| `make_figures.py` | Draws Figure 1 (per-subject nested CV accuracy on Haxby VT and StarPlus). |
| `make_fig2.py` | Draws Figure 2 (ground-truth leakage simulation). |
| `make_fig3.py` | Draws Figure 3 (Haxby native-space selection stability, VT enrichment, minus-VT decoding). |
| `make_fig4.py` | Draws Figure 4 (i.i.d. and spatially correlated closed-form selection-bias theory vs. simulation and real fMRI). |
| `make_fig5.py` | Draws Figure 5 (94-subject MNI152 group selection-frequency maps, sample-size scaling curve `N = 12..94`, and dimensionality-control comparison). |
| `make_graphical_abstract.py` | Draws the three-panel graphical abstract summarizing sample-size scaling, MNI152 cortical convergence, and correlated-fMRI leakage prediction. |

## Methodology notes

- All headline results use strictly nested, group-respecting cross-validation: scanner-run grouping on Haxby,
  trial grouping on StarPlus, and subject grouping on the 94-subject Brainomics Functional Localizer. Every
  feature-selection, parcellation, scaling, and hyperparameter step is fit strictly inside each training fold.
- Permutation tests repeat the nested procedure under exchangeability-respecting label permutations (block-wise
  within-run on Haxby, trial-grouped on StarPlus, within-subject on Localizer).
- Library versions used for reported numbers are recorded at the top of each results JSON.

## Citing

```bibtex
@article{chowdhury2026activevoxel,
  author  = {Chowdhury, Tanay},
  title   = {Anatomical Priors and Voxel Selection as Interchangeable Dimensionality Controls
             in {fMRI} Decoding: A Leakage-Free Study},
  journal = {Research Square (preprint)},
  year    = {2026},
  doi     = {10.21203/rs.3.rs-10828698/v2},
  url     = {https://doi.org/10.21203/rs.3.rs-10828698/v2}
}
```

## License

MIT (see `LICENSE`).
