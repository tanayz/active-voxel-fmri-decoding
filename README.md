# Active-Voxel/ROI Selection for Small-Sample fMRI Decoding

Code accompanying the paper *"Anatomical Priors and Voxel Selection as Interchangeable Dimensionality Controls in
fMRI Decoding: A Leakage-Free Study"* (Chowdhury, 2026). Preprint: Research Square,
doi:[10.21203/rs.3.rs-10828698/v2](https://doi.org/10.21203/rs.3.rs-10828698/v2).

This repository contains the scripts needed to reproduce every number reported in the paper. It does not
include exploratory/debugging scripts or abandoned experimental variants that did not make it into the
final results.

## Datasets

Both datasets are fetched automatically by the scripts on first run — no manual download needed.

- **StarPlus** (Mitchell et al., 2004): downloaded directly from the CMU StarPlus archive via `urllib`.
- **Haxby** (Haxby et al., 2001): downloaded via `nilearn.datasets.fetch_haxby`.

## Setup

```bash
pip install -r requirements.txt
```

All scripts are CPU-only and self-contained (no cross-file imports) — each can be run directly, e.g.:

```bash
python starplus/starplus_glm_nested_cv.py
```

Each script writes its results to a `results.json` file in the working directory (or `/kaggle/working/`
if run inside a Kaggle kernel, which is how the original results were generated on Kaggle's free CPU
tier).

## Script-to-result mapping

### StarPlus (`starplus/`)

| Script | Produces |
|---|---|
| `replicate_baselines.py` | Raw-window baseline and active-ROI selection (Table I, "Raw-window baseline" column) — a faithful reproduction of Chowdhury (2014)'s original Algorithm 3.5.2 (rank ROIs by standalone accuracy, greedily average in the best-performing ones). |
| `starplus_glm_benchmark.py` | Pre-fix GLM beta-series pipeline with the feature-selection leakage bug described in the paper (voxel ranking computed once on the full dataset before cross-validation splitting). Included alongside the fixed version below so the leakage magnitude (13.7 points on one subject) is independently reproducible, not just asserted. |
| `starplus_glm_nested_cv.py` | Headline StarPlus result (Table I, GLM beta-series + active-voxel selection column; 92.9% mean, leak-free). |
| `starplus_permutation_test.py` | Permutation-test significance values reported in Table I. |
| `starplus_null_leakage.py` | The pre-fix rank-then-sweep protocol scored on randomly permuted labels (chance 0.5): shows it reports ~93-95% on data with no signal. |
| `starplus_ablation.py` | StarPlus attribution ablation (the ablation table): beta-series features without vs. with active-voxel selection under the identical nested protocol (k grid extended by "all", per-fold choices recorded), plus a permutation test of the no-selection arm repeating its full nested procedure. Shows the StarPlus gain belongs to the features, not the selection step. |

### Haxby (`haxby/`)

| Script | Produces |
|---|---|
| `haxby_vt_final.py` | **Final Haxby analysis (the all-subjects table, the "ours" rows of the subject-2 table, columns D–E of the ladder table, and the last column of the preprocessing table).** For every subject, from one procedure: (i) nested-CV accuracy of VT-restricted active-voxel selection with the per-fold chosen `k` recorded; (ii) the whole-VT no-selection baseline under the identical nested protocol; (iii) a permutation test that repeats the *full* nested procedure under block-wise within-run label permutation. Prints library versions. Edit `SUBJECTS` to split across kernels (the per-subject JSONs merge trivially). |
| `haxby_wholebrain_ablation.py` | Whole-brain (39,912-voxel) ablation, with vs without selection under the final nested protocol; `ARMS`/`C_VALUES` switches reproduce the strong-regularization check (C down to 1e-4). Shows when selection matters (+25 points). |
| `haxby_selection_anatomy.py` | Anatomy of whole-brain selection (Figure 3, anatomy table): for every subject and leave-one-run-out fold, ranks all 39,912 voxels on the training runs only and locates the top 500/1,000 relative to the VT mask (share in VT, enrichment over VT's share of the brain, hypergeometric p, overlap with the face/house masks, distance and anterior-posterior position of selected voxels outside VT, per-voxel selection-frequency maps saved as NIfTI with the VT mask and mean EPI); also runs the nested pipeline on the whole brain *minus* VT. |
| `haxby_outside_vt_perm.py` | Block-wise within-run permutation test (N=50) of decoding from the whole brain minus VT, with the hyperparameters the nested search chose most often for that pool (k=1000, C=1) applied identically to real and permuted labels. |
| `haxby_selector_robustness.py` | Robustness of the selection-versus-prior comparison to the selector and the classifier: for the whole-brain and VT pools, the nested leave-one-run-out protocol with the summed one-vs-rest F ranking, the multi-class ANOVA F ranking, random voxels, the highest-variance voxels and principal components (logistic regression), and with a linear and a Gaussian-kernel SVM without and with selection; C = 1, k chosen in the inner loop, everything fitted on training runs only. Edit `SUBJECTS` to split across kernels. |
| `haxby_rbf_tuned.py` | The Gaussian-kernel SVM arms of `haxby_selector_robustness.py` with C and the kernel width tuned in the inner loop (precomputed kernels, so the grid is cheap); also recomputes the default-hyperparameter arm as a check on the implementation. |
| `haxby_null_leakage.py` | The nilearn example (ungrouped cv=5 and run-grouped) and the pre-fix sweep (whole brain, VT) scored on real and block-permuted labels. |
| `haxby_ladder.py` | Decomposition ladder (the tutorial-to-standard-analysis ladder tables): the nilearn example's pipeline restricted to the VT mask, then + feature standardization, then + one-vs-rest logistic regression at C=1, all leave-one-run-out. Shows how the gap between the run-grouped tutorial and our no-selection pipeline splits between anatomical prior, scaling, classifier and tuning. |
| `haxby_nilearn_baseline.py` | Pinned-version reproduction of nilearn's `plot_haxby_multiclass.py` example (the two nilearn rows of the ladder table): the identical SelectKBest+SVC pipeline scored with the example's ungrouped `cv=5` and with leave-one-run-out, so the fold assignment is the only difference. |
| `haxby_benchmark.py` | Original (unpinned) run of the nilearn baseline plus the pre-fix leaky voxel-ranking pipeline used to quantify the leakage bug's impact (leakage table) against the fixed version below. The nilearn numbers in the ladder table now come from `haxby_nilearn_baseline.py`. |
| `haxby_raw_nested_cv.py` | Fixed, leak-free raw-frame active-voxel selection, whole brain, all 6 subjects (preprocessing table, "Raw, whole brain" column; also the fixed counterpart used to quantify the raw-frame leakage delta). |
| `haxby_raw_vt_nested_cv.py` | Earlier variant of the final analysis with an 11-fold leave-one-run-out inner loop and a larger grid (71.7% mean; reported in the text as an analysis variant). Superseded by `haxby_vt_final.py`. |
| `haxby_vt_nested_cv.py` | GLM beta-series + VT-restricted active-voxel selection (preprocessing table, "Beta, VT" column; 66.8% mean). |
| `haxby_raw_permutation_test.py` | Earlier fixed-pipeline permutation test of the *whole-brain* raw-frame track. Kept for the record; its p-values are no longer reported because it tested a different pipeline than the one in the paper and chose its fixed hyperparameters on the full dataset. Superseded by the full-procedure test in `haxby_vt_final.py`. |
| `haxby_hyperalignment_sanity.py` | Cross-subject hyperalignment negative result (52.8% solo vs. 25.1% pooled for subject 4). |

### Simulation (`simulation/`)

| Script | Produces |
|---|---|
| `leakage_simulation.py` | Ground-truth simulation on pure noise in the Haxby layout: selection-before-split and ungrouped-CV bias as a function of voxel count and temporal autocorrelation (Figure 2). |
| `selection_bias_theory.py` | Closed-form approximation of the accuracy that selection before the split reports on pure noise (two classes, independent features), checked against simulated cross-validation with a nearest-centroid classifier and logistic regression over 32 configurations. |

### Paper numbers (`paper/`)

| Script | Produces |
|---|---|
| `merge_haxby_final.py` | Merges the per-subject `haxby_vt_final_s*.json` files from split runs into one results file, refusing to mix runs with different library versions or configs. |
| `build_results.sh` | Runs the steps below in order: merges the per-subject Haxby results, regenerates both macro files, redraws the figures (the anatomy figure when `MAPS` points to the NIfTI maps) and, if `MAIN` names a manuscript, compiles it. Usage and environment variables are in its header. |
| `make_numbers.py` | Generates the LaTeX macro file (`numbers.tex`) that feeds every results-derived number in the manuscript from the JSON outputs above, so tables and prose cannot drift from the result files. |
| `make_numbers_robustness.py` | Generates `numbers_robustness.tex`: the selector / classifier robustness tables (from `haxby_selector_robustness.py` and `haxby_rbf_tuned.py`) and the closed-form check (from `selection_bias_theory.py`). |
| `selection_stats.py` | Corrected resampled t-tests per subject and a TOST equivalence test for selection vs no selection. |
| `make_fig2.py` | Draws Figure 2 (simulation). |
| `make_fig3.py` | Draws Figure 3 (where whole-brain selection puts its voxels: selection-frequency maps, share inside VT, decoding with VT removed). |
| `make_fig4.py` | Draws the closed-form prediction of the selection bias against simulation, from the output of `selection_bias_theory.py`. |
| `make_figures.py` | Draws Figure 1 (per-subject accuracy, our pipeline without vs. with active-voxel selection, with the permutation null) from the same JSON files. |

## Methodology notes

- All headline results use nested cross-validation: an outer `LeaveOneGroupOut`/`GroupKFold` loop for
  evaluation, with feature-selection and classifier hyperparameters tuned only on each outer fold's
  training data via an inner grid search. Feature selection is implemented as an
  `sklearn.base.BaseEstimator`/`TransformerMixin` living inside a `Pipeline`, so it is refit per fold
  rather than computed once on the full dataset — see `starplus_glm_nested_cv.py` or
  `haxby_raw_vt_nested_cv.py` for the canonical pattern (class `ActiveVoxelSelector`).
- The paired "pre-fix"/"fixed" scripts in each dataset's directory exist specifically to make the
  leakage-magnitude claims in the paper independently verifiable, not as a general changelog of the
  project's development history.
- Permutation tests repeat the *entire* nested procedure (inner grid search included) under each label
  permutation. For Haxby, labels are permuted at the block level within each run so that block structure
  and run membership are preserved (`block_permute_labels` in `haxby_vt_final.py`).
- Library versions used for the reported numbers are printed at the top of each script's log and stored
  in its results JSON.

## Citing

If you use this code — in particular the nested-CV `ActiveVoxelSelector` pattern, the block-wise
within-run permutation test, or the pre-fix/fixed pairs for quantifying feature-selection leakage —
please cite the paper (GitHub's "Cite this repository" button uses `CITATION.cff`):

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
