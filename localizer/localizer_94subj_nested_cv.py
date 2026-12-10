"""
Cross-subject MNI152 evaluation on the 94-subject Brainomics Functional Localizer dataset
(Pinel et al., 2007; Papadopoulos Orfanos et al., 2017): comparing an a priori Harvard-Oxford cortical
anatomical prior, data-driven active-voxel selection, embedded l1 sparsity, and the Schaefer-400
functional parcellation under strictly nested, subject-grouped cross-validation.

Primary 6-way fine-grained cognitive & retinotopic task (n = 564 maps across 94 subjects; chance = 1/6):
  1. horizontal checkerboard  vs.  2. vertical checkerboard      (early visual retinotopy)
  3. sentence listening       vs.  4. calculation (auditory cue) (auditory language vs. arithmetic)
  5. sentence reading         vs.  6. calculation (visual cue)   (visual reading vs. arithmetic)
All six maps of any subject are kept strictly in the same fold (10-fold subject-grouped outer CV,
4-fold subject-grouped inner CV).

Also evaluates:
  - Sample-size scaling across N in {12, 24, 48, 94} subjects (testing how the whole-brain gap between
    unselected l2 classification and prior/selection evolves from typical single-study fMRI sample sizes
    to large-cohort neuroimaging, qualifying Chu et al., 2012).
  - Comparison against the 4-way coarse cross-system task (visual checkerboard, sentence reading,
    auditory calculation, left hand button press; n = 376 maps) where high macroscopic SNR saturates
    whole-brain decoding.
  - Group-level MNI152 selection-frequency NIfTI map across outer training folds, enrichment inside the
    Harvard-Oxford prior, and decoding with the prior removed (whole brain minus prior).
  - Full nested-procedure permutation tests (N = 100 within-subject label permutations) and correlated
    closed-form selection-bias validation on real MNI contrast maps.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import platform
import re
import sys
import time
import warnings

warnings.filterwarnings("ignore", message=".*iprint.*")
warnings.filterwarnings("ignore", category=FutureWarning)

from scipy import stats
from scipy.stats import hypergeom, norm
import nibabel as nib
import numpy as np
import sklearn
import nilearn
from nilearn import datasets, image
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TASK6_CONTRASTS = [
    "horizontal checkerboard",
    "vertical checkerboard",
    "sentence listening",
    "calculation (auditory cue)",
    "sentence reading",
    "calculation (visual cue)",
]

COARSE4_CONTRASTS = [
    "checkerboard",
    "sentence reading",
    "calculation (auditory cue)",
    "left button press (auditory cue)",
]

OUTER_SPLITS = 10
INNER_SPLITS = 4
N_JOBS = 3
N_PERM = 100
SEED = 0

K_PRIOR = [100, 250, 500, 1000, 2000]
K_WB = [100, 500, 1000, 2000, 5000]
K_PCA = [20, 50, 100, 200]
C_GRID = [0.01, 0.1, 1.0, 10.0]
C_STRONG_WB = [1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0]
C_L1_GRID = [0.02, 0.05, 0.1, 0.25, 0.5, 1.0]

# Canonical Harvard-Oxford cortical regions for retinotopic visual, auditory/language, and parietal calculation
PRIOR6_KEYWORDS = [
    "Intracalcarine Cortex",
    "Supracalcarine Cortex",
    "Cuneal Cortex",
    "Occipital Pole",
    "Lingual Gyrus",
    "Occipital Fusiform Gyrus",
    "Lateral Occipital Cortex, inferior division",
    "Heschl's Gyrus",
    "Inferior Frontal Gyrus, pars triangularis",
    "Inferior Frontal Gyrus, pars opercularis",
    "Superior Temporal Gyrus, posterior division",
    "Middle Temporal Gyrus, posterior division",
    "Middle Temporal Gyrus, temporooccipital part",
    "Superior Parietal Lobule",
    "Angular Gyrus",
    "Supramarginal Gyrus, posterior division",
]

OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else "."


def versions():
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit-learn": sklearn.__version__,
        "nilearn": nilearn.__version__,
        "nibabel": nib.__version__,
    }


def summed_f(X, y):
    s = np.zeros(X.shape[1])
    for c in np.unique(y):
        f, _ = f_classif(X, (y == c).astype(int))
        s += np.nan_to_num(f, nan=0.0)
    return s


class ExactL2OvRLogReg(ClassifierMixin, BaseEstimator):
    """Exact l2-penalized One-vs-Rest logistic regression accelerated via the Representer Theorem when p > n.

    For standardized Z_tr = U S V^T (thin SVD, V^T V = I_r, r = min(n, p)), the l2-regularized objective
    (1/2)||w||_2^2 + C sum_i log(1 + exp(-y_i (w^T z_i + b))) has w* in span(Z_tr^T), so w* = V alpha*
    where alpha* minimizes the identical objective on (U S) in R^{n x r}, and test logits are (Z_te V) alpha* + b*.
    Verified at runtime against scikit-learn's full-space OneVsRestClassifier(LogisticRegression).
    """

    def __init__(self, C=1.0):
        self.C = C

    def fit(self, X, y):
        n, p = X.shape
        X64 = np.asarray(X, dtype=np.float64)
        if p > n + 32:
            G = X64 @ X64.T
            lam, U = np.linalg.eigh(G)
            keep = lam > 1e-12 * max(1.0, float(lam.max()))
            s = np.sqrt(lam[keep])
            U_k = U[:, keep]
            self.X_tr_ = X64
            self.proj_ = U_k / s[None, :]
            X_red = U_k * s[None, :]
        else:
            self.X_tr_ = None
            self.proj_ = None
            X_red = X64
        self.clf_ = OneVsRestClassifier(LogisticRegression(C=self.C, solver="lbfgs", tol=1e-6, max_iter=5000))
        self.clf_.fit(X_red, y)
        self.classes_ = self.clf_.classes_
        return self

    def predict(self, X):
        X64 = np.asarray(X, dtype=np.float64)
        if self.proj_ is not None:
            X_red = (X64 @ self.X_tr_.T) @ self.proj_
        else:
            X_red = X64
        return self.clf_.predict(X_red)

    def score(self, X, y):
        return float(np.mean(self.predict(X) == y))


def make_l2_logreg(C=1.0):
    return ExactL2OvRLogReg(C=C)


class Reduce(BaseEstimator, TransformerMixin):
    def __init__(self, method="sumf", k=500, seed=SEED):
        self.method = method
        self.k = k
        self.seed = seed

    def fit(self, X, y):
        p = X.shape[1]
        self.all_ = (self.k == "all") or (int(self.k) >= p)
        self.pca_ = None
        if self.all_:
            self.idx_ = np.arange(p)
            return self
        k = int(self.k)
        if self.method == "sumf":
            self.idx_ = np.argsort(-summed_f(X, y))[:k]
        elif self.method == "anova":
            f, _ = f_classif(X, y)
            self.idx_ = np.argsort(-np.nan_to_num(f, nan=0.0))[:k]
        elif self.method == "random":
            self.idx_ = np.random.RandomState(self.seed).permutation(p)[:k]
        elif self.method == "variance":
            self.idx_ = np.argsort(-X.var(axis=0))[:k]
        elif self.method == "pca":
            self.scaler_ = StandardScaler().fit(X)
            kc = min(k, X.shape[0] - 1, p)
            self.pca_ = PCA(n_components=kc, svd_solver="randomized", random_state=self.seed)
            self.pca_.fit(self.scaler_.transform(X))
        else:
            raise ValueError(self.method)
        return self

    def transform(self, X):
        if self.pca_ is not None:
            return self.pca_.transform(self.scaler_.transform(X))
        return X[:, self.idx_]


def corrected_resampled_t(diffs, n_train, n_test):
    diffs = np.asarray(diffs, dtype=float)
    J = len(diffs)
    sd2 = np.var(diffs, ddof=1)
    if sd2 == 0:
        return 0.0, 1.0
    se = np.sqrt((1.0 / J + n_test / n_train) * sd2)
    t_stat = float(np.mean(diffs) / se)
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=J - 1))
    return t_stat, p_val


def tost_folds(diffs_pts, margin_pts, n_train, n_test):
    diffs_pts = np.asarray(diffs_pts, dtype=float)
    J = len(diffs_pts)
    se = np.sqrt((1.0 / J + n_test / n_train) * np.var(diffs_pts, ddof=1))
    if se == 0:
        return 0.0 if abs(np.mean(diffs_pts)) < margin_pts else 1.0
    p1 = stats.t.sf((np.mean(diffs_pts) + margin_pts) / se, df=J - 1)
    p2 = stats.t.cdf((np.mean(diffs_pts) - margin_pts) / se, df=J - 1)
    return float(max(p1, p2))


def prefetch_contrasts_parallel(contrast_list):
    def _one(cname):
        t0 = time.time()
        d = datasets.fetch_localizer_contrasts([cname], n_subjects=None, verbose=0)
        print(f"  Cached {cname}: {len(d.cmaps)} maps ({time.time()-t0:.1f}s)", flush=True)
        return cname
    with ThreadPoolExecutor(max_workers=3) as ex:
        list(ex.map(_one, contrast_list))


def load_contrast_matrix(contrast_list):
    per_contrast_paths = []
    subj_ids_ref = None
    ref_img = None
    for cname in contrast_list:
        d = datasets.fetch_localizer_contrasts([cname], n_subjects=None, verbose=0)
        ids = [re.search(r"(S\d+)", p).group(1) for p in d.cmaps]
        if subj_ids_ref is None:
            subj_ids_ref = ids
            ref_img = nib.load(d.cmaps[0])
        else:
            assert ids == subj_ids_ref, f"Subject order mismatch for {cname}"
        per_contrast_paths.append(d.cmaps)

    n_subj = len(subj_ids_ref)
    valid_counts = np.zeros(ref_img.shape, dtype=np.int32)
    vols, y_list, g_list = [], [], []
    for s_idx in range(n_subj):
        for c_idx in range(len(contrast_list)):
            arr = nib.load(per_contrast_paths[c_idx][s_idx]).get_fdata()
            valid_counts += (np.isfinite(arr) & (arr != 0)).astype(np.int32)
            vols.append(arr.astype(np.float32))
            y_list.append(c_idx)
            g_list.append(s_idx)

    brain_mask_3d = valid_counts == (n_subj * len(contrast_list))
    flat_brain = np.where(brain_mask_3d.ravel())[0]
    X = np.vstack([v.ravel()[flat_brain] for v in vols]).astype(np.float32)
    return X, np.array(y_list, dtype=np.int64), np.array(g_list, dtype=np.int64), subj_ids_ref, ref_img, brain_mask_3d, flat_brain


def build_harvard_oxford_prior(ref_img, brain_mask_3d, flat_brain, keywords):
    ho = datasets.fetch_atlas_harvard_oxford("cort-maxprob-thr25-2mm", verbose=0)
    ho_img = ho.maps if isinstance(ho.maps, nib.spatialimages.SpatialImage) else nib.load(ho.maps)
    ho_res = image.resample_to_img(ho_img, ref_img, interpolation="nearest", force_resample=True, copy_header=True)
    ho_data = np.rint(ho_res.get_fdata()).astype(np.int32)

    matched_ids, matched_names = [], []
    for kw in keywords:
        found = [idx for idx, lab in enumerate(ho.labels) if kw.lower() in lab.lower()]
        assert len(found) == 1, f"Expected exact match for {kw!r}, got {found}"
        matched_ids.append(found[0])
        matched_names.append(ho.labels[found[0]])

    prior_3d = np.isin(ho_data, matched_ids) & brain_mask_3d
    prior_col_idx = np.where(prior_3d.ravel()[flat_brain])[0]
    return prior_3d, prior_col_idx, matched_names


def build_schaefer_parcellation(ref_img, flat_brain, X):
    sch = datasets.fetch_atlas_schaefer_2018(n_rois=400, yeo_networks=7, resolution_mm=2, verbose=0)
    sch_img = sch.maps if isinstance(sch.maps, nib.spatialimages.SpatialImage) else nib.load(sch.maps)
    sch_res = image.resample_to_img(sch_img, ref_img, interpolation="nearest", force_resample=True, copy_header=True)
    sch_data = np.rint(sch_res.get_fdata()).astype(np.int32)
    parcel_ids = sch_data.ravel()[flat_brain]
    unique_pids = sorted(int(pid) for pid in np.unique(parcel_ids) if pid > 0)
    P = np.zeros((X.shape[0], len(unique_pids)), dtype=np.float32)
    for col, pid in enumerate(unique_pids):
        P[:, col] = X[:, parcel_ids == pid].mean(axis=1)
    return P, len(unique_pids)


def run_nested_logreg(X, y, groups, k_grid, c_grid, method="sumf", outer_splits=OUTER_SPLITS):
    outer = GroupKFold(n_splits=outer_splits)
    scores, chosen_k, chosen_c = [], [], []
    if k_grid is None:
        pipe = Pipeline([("scale", StandardScaler()), ("clf", make_l2_logreg())])
        for tr, te in outer.split(X, y, groups):
            g = GridSearchCV(pipe, {"clf__C": c_grid},
                             cv=GroupKFold(n_splits=INNER_SPLITS), scoring="accuracy", n_jobs=N_JOBS)
            g.fit(X[tr], y[tr], groups=groups[tr])
            scores.append(float(g.score(X[te], y[te])))
            chosen_c.append(float(g.best_params_["clf__C"]))
            chosen_k.append(int(X.shape[1]))
        return {"mean": float(np.mean(scores)), "sd": float(np.std(scores, ddof=1)),
                "per_fold": scores, "chosen_k": chosen_k, "chosen_C": chosen_c}

    pipe = Pipeline([("reduce", Reduce(method=method)), ("scale", StandardScaler()), ("clf", make_l2_logreg())])
    for tr, te in outer.split(X, y, groups):
        valid_k = []
        for k in k_grid:
            if k == "all" or int(k) >= X.shape[1]:
                if "all" not in valid_k:
                    valid_k.append("all")
            else:
                valid_k.append(int(k))
        g = GridSearchCV(
            pipe, {"reduce__k": valid_k, "clf__C": c_grid},
            cv=GroupKFold(n_splits=INNER_SPLITS), scoring="accuracy", n_jobs=N_JOBS
        )
        g.fit(X[tr], y[tr], groups=groups[tr])
        scores.append(float(g.score(X[te], y[te])))
        bk = g.best_params_["reduce__k"]
        chosen_k.append(int(X.shape[1]) if bk == "all" else int(bk))
        chosen_c.append(float(g.best_params_["clf__C"]))
    return {"mean": float(np.mean(scores)), "sd": float(np.std(scores, ddof=1)),
            "per_fold": scores, "chosen_k": chosen_k, "chosen_C": chosen_c}


def run_nested_l1(X, y, groups, prior_set=None):
    outer = GroupKFold(n_splits=OUTER_SPLITS)
    scores, chosen_c, nnz_list, enrich_list, frac_list = [], [], [], [], []
    p = X.shape[1]
    for tr, te in outer.split(X, y, groups):
        pipe = Pipeline([
            ("scale", StandardScaler()),
            ("clf", OneVsRestClassifier(
                LogisticRegression(penalty="l1", solver="liblinear", tol=1e-3, max_iter=2000, random_state=SEED)
            )),
        ])
        g = GridSearchCV(pipe, {"clf__estimator__C": C_L1_GRID},
                         cv=GroupKFold(n_splits=INNER_SPLITS), scoring="accuracy", n_jobs=N_JOBS)
        g.fit(X[tr], y[tr], groups=groups[tr])
        scores.append(float(g.score(X[te], y[te])))
        chosen_c.append(float(g.best_params_["clf__estimator__C"]))
        W = np.vstack([e.coef_.ravel() for e in g.best_estimator_.named_steps["clf"].estimators_])
        act = np.where(np.any(np.abs(W) > 1e-6, axis=0))[0]
        nnz_list.append(int(len(act)))
        if prior_set is not None and len(act) > 0:
            in_p = sum(1 for i in act if i in prior_set)
            frac = in_p / len(act)
            frac_list.append(float(frac))
            enrich_list.append(float(frac / (len(prior_set) / p)))
    out = {"mean": float(np.mean(scores)), "sd": float(np.std(scores, ddof=1)),
           "per_fold": scores, "chosen_C": chosen_c, "mean_nnz": float(np.mean(nnz_list))}
    if prior_set is not None and frac_list:
        out["prior_overlap"] = {
            "mean_in_prior_frac": float(np.mean(frac_list)),
            "mean_enrichment": float(np.mean(enrich_list)),
        }
    return out


def permute_within_subjects(y, groups, rng):
    y_perm = y.copy()
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        y_perm[idx] = rng.permutation(y_perm[idx])
    return y_perm


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    out_json = os.path.join(OUT_DIR, "localizer_94subj_results.json")
    print("Versions:", json.dumps(versions()), flush=True)

    print("Prefetching any uncached TASK6 contrasts across 3 threads...", flush=True)
    prefetch_contrasts_parallel(TASK6_CONTRASTS)

    t0 = time.time()
    X, y, groups, subj_ids, ref_img, brain_mask_3d, flat_brain = load_contrast_matrix(TASK6_CONTRASTS)
    prior_3d, prior_idx, prior_names = build_harvard_oxford_prior(ref_img, brain_mask_3d, flat_brain, PRIOR6_KEYWORDS)
    P_sch, n_sch_rois = build_schaefer_parcellation(ref_img, flat_brain, X)
    n_examples, p_wb = X.shape
    p_prior = len(prior_idx)
    prior_set = set(int(i) for i in prior_idx)
    minus_idx = np.array([i for i in range(p_wb) if i not in prior_set], dtype=np.int64)
    print(f"Loaded 6-way Localizer: {len(subj_ids)} subjects, X={X.shape} (chance={1/6:.3f}), "
          f"prior={p_prior} ({100*p_prior/p_wb:.1f}%), Schaefer={n_sch_rois} parcels ({time.time()-t0:.1f}s)", flush=True)

    X_prior = X[:, prior_idx]
    X_minus = X[:, minus_idx]

    # Runtime verification: ExactL2OvRLogReg matches full-space scikit-learn LogisticRegression identically
    tr0, te0 = next(GroupKFold(n_splits=OUTER_SPLITS).split(X_prior, y, groups))
    sc0 = StandardScaler().fit(X_prior[tr0])
    Ztr0, Zte0 = sc0.transform(X_prior[tr0]), sc0.transform(X_prior[te0])
    p_exact = ExactL2OvRLogReg(C=1.0).fit(Ztr0, y[tr0]).predict(Zte0)
    p_ref = OneVsRestClassifier(LogisticRegression(C=1.0, solver="lbfgs", tol=1e-6, max_iter=5000)).fit(Ztr0, y[tr0]).predict(Zte0)
    assert np.array_equal(p_exact, p_ref), f"Representer SVD mismatch: {np.mean(p_exact == p_ref)}"
    print("Verified Representer-Theorem SVD matches full-space LogisticRegression 100.0% on fold 0.", flush=True)

    arms = {}
    for name, fn in [
        ("prior/no_selection", lambda: run_nested_logreg(X_prior, y, groups, None, C_GRID)),
        ("prior/active_voxel", lambda: run_nested_logreg(X_prior, y, groups, K_PRIOR + ["all"], C_GRID, "sumf")),
        ("prior/sumf_strict", lambda: run_nested_logreg(X_prior, y, groups, K_PRIOR, [1.0], "sumf")),
        ("prior/l1_logreg", lambda: run_nested_l1(X_prior, y, groups)),
        ("wb/no_selection", lambda: run_nested_logreg(X, y, groups, None, C_GRID)),
        ("wb/no_selection_strong_c", lambda: run_nested_logreg(X, y, groups, None, C_STRONG_WB)),
        ("wb/active_voxel", lambda: run_nested_logreg(X, y, groups, K_WB, C_GRID, "sumf")),
        ("wb/sumf_c1", lambda: run_nested_logreg(X, y, groups, K_WB, [1.0], "sumf")),
        ("wb/anova_c1", lambda: run_nested_logreg(X, y, groups, K_WB, [1.0], "anova")),
        ("wb/random_c1", lambda: run_nested_logreg(X, y, groups, K_WB, [1.0], "random")),
        ("wb/variance_c1", lambda: run_nested_logreg(X, y, groups, K_WB, [1.0], "variance")),
        ("wb/pca_c1", lambda: run_nested_logreg(X, y, groups, K_PCA, [1.0], "pca")),
        ("wb/l1_logreg", lambda: run_nested_l1(X, y, groups, prior_set=prior_set)),
        ("wb/schaefer400", lambda: run_nested_logreg(P_sch, y, groups, None, C_GRID)),
        ("minus_prior/active_voxel", lambda: run_nested_logreg(X_minus, y, groups, K_WB, C_GRID, "sumf")),
    ]:
        ta = time.time()
        arms[name] = fn()
        print(f"  [6-way] {name}: {arms[name]['mean']:.3f} +/- {arms[name]['sd']:.3f} ({time.time()-ta:.1f}s)", flush=True)

    # Sample-size scaling curve across N in {12, 24, 48, 94} subjects (qualifying Chu et al., 2012)
    print("Running sample-size scaling curve (N = 12, 24, 48, 94 subjects)...", flush=True)
    scaling_curve = {}
    for n_sub in [12, 24, 48, 94]:
        if n_sub == 94:
            scaling_curve["94"] = {
                "wb_nosel": arms["wb/no_selection"]["mean"],
                "wb_sel": arms["wb/active_voxel"]["mean"],
                "prior_nosel": arms["prior/no_selection"]["mean"],
                "prior_sel": arms["prior/active_voxel"]["mean"],
            }
            continue
        # Average over 5 random draws of n_sub subjects for stable curve
        rng_s = np.random.RandomState(SEED)
        wbn, wbs, prn, prs = [], [], [], []
        n_outer_s = 6 if n_sub == 12 else 8
        for _ in range(5):
            chosen_subs = sorted(rng_s.choice(len(subj_ids), size=n_sub, replace=False))
            sub_mask = np.isin(groups, chosen_subs)
            Xs, ys, gs = X[sub_mask], y[sub_mask], groups[sub_mask]
            Xps = X_prior[sub_mask]
            wbn.append(run_nested_logreg(Xs, ys, gs, None, C_GRID, outer_splits=n_outer_s)["mean"])
            wbs.append(run_nested_logreg(Xs, ys, gs, K_WB, C_GRID, "sumf", outer_splits=n_outer_s)["mean"])
            prn.append(run_nested_logreg(Xps, ys, gs, None, C_GRID, outer_splits=n_outer_s)["mean"])
            prs.append(run_nested_logreg(Xps, ys, gs, K_PRIOR + ["all"], C_GRID, "sumf", outer_splits=n_outer_s)["mean"])
        scaling_curve[str(n_sub)] = {
            "wb_nosel": float(np.mean(wbn)),
            "wb_sel": float(np.mean(wbs)),
            "prior_nosel": float(np.mean(prn)),
            "prior_sel": float(np.mean(prs)),
            "wb_gain_pts": float(100.0 * (np.mean(wbs) - np.mean(wbn))),
            "prior_delta_pts": float(100.0 * (np.mean(prs) - np.mean(prn))),
        }
        print(f"  [Scaling N={n_sub}] WB_nosel={np.mean(wbn):.3f}, WB_sel={np.mean(wbs):.3f} "
              f"(+{100*(np.mean(wbs)-np.mean(wbn)):.1f} pts), Prior_nosel={np.mean(prn):.3f}, "
              f"Prior_sel={np.mean(prs):.3f} ({100*(np.mean(prs)-np.mean(prn)):+.1f} pts)", flush=True)

    # Coarse 4-way cross-system contrast summary (already cached!)
    Xc4, yc4, gc4, _, ref4, mask4, flat4 = load_contrast_matrix(COARSE4_CONTRASTS)
    _, prior4_idx, _ = build_harvard_oxford_prior(
        ref4, mask4, flat4, PRIOR6_KEYWORDS + ["Precentral Gyrus", "Postcentral Gyrus"]
    )
    coarse4 = {
        "wb_nosel": run_nested_logreg(Xc4, yc4, gc4, None, C_GRID)["mean"],
        "wb_sel": run_nested_logreg(Xc4, yc4, gc4, K_WB, C_GRID, "sumf")["mean"],
        "prior_nosel": run_nested_logreg(Xc4[:, prior4_idx], yc4, gc4, None, C_GRID)["mean"],
        "prior_sel": run_nested_logreg(Xc4[:, prior4_idx], yc4, gc4, K_PRIOR + ["all"], C_GRID, "sumf")["mean"],
    }
    print("  [Coarse 4-way]", json.dumps({k: round(v, 3) for k, v in coarse4.items()}), flush=True)

    # Fold-level comparison & equivalence tests on primary 6-way task
    n_test_avg = n_examples / OUTER_SPLITS
    n_train_avg = n_examples - n_test_avg
    diff_prior = np.array(arms["prior/active_voxel"]["per_fold"]) - np.array(arms["prior/no_selection"]["per_fold"])
    diff_wb = np.array(arms["wb/active_voxel"]["per_fold"]) - np.array(arms["wb/no_selection"]["per_fold"])
    t_prior, p_prior_diff = corrected_resampled_t(diff_prior, n_train_avg, n_test_avg)
    t_wb, p_wb_diff = corrected_resampled_t(diff_wb, n_train_avg, n_test_avg)
    tost_prior_3 = tost_folds(100.0 * diff_prior, 3.0, n_train_avg, n_test_avg)
    tost_prior_5 = tost_folds(100.0 * diff_prior, 5.0, n_train_avg, n_test_avg)

    # Group-level MNI152 selection-frequency map & prior enrichment (training folds only!)
    outer = GroupKFold(n_splits=OUTER_SPLITS)
    freq_counts_1000 = np.zeros(p_wb, dtype=np.float32)
    anatomy_by_k = {}
    for k_eval in [500, 1000, 2000]:
        fracs, enrichs, pvals = [], [], []
        for tr, _ in outer.split(X, y, groups):
            top_idx = np.argsort(-summed_f(X[tr], y[tr]))[:k_eval]
            if k_eval == 1000:
                freq_counts_1000[top_idx] += 1.0
            in_p = int(sum(1 for i in top_idx if i in prior_set))
            frac = in_p / k_eval
            fracs.append(frac)
            enrichs.append(frac / (p_prior / p_wb))
            pvals.append(float(hypergeom.sf(in_p - 1, p_wb, p_prior, k_eval)))
        anatomy_by_k[str(k_eval)] = {
            "mean_in_prior_frac": float(np.mean(fracs)),
            "min_in_prior_frac": float(np.min(fracs)),
            "max_in_prior_frac": float(np.max(fracs)),
            "mean_enrichment": float(np.mean(enrichs)),
            "max_hypergeom_p": float(np.max(pvals)),
        }
        print(f"  anatomy k={k_eval}: {100*np.mean(fracs):.1f}% in prior (enrichment {np.mean(enrichs):.2f}x, "
              f"p <= {np.max(pvals):.2e})", flush=True)

    freq_vol = np.zeros(brain_mask_3d.shape, dtype=np.float32)
    freq_vol.ravel()[flat_brain] = freq_counts_1000 / OUTER_SPLITS
    nib.save(nib.Nifti1Image(freq_vol, ref_img.affine), os.path.join(OUT_DIR, "localizer_mni_selection_freq.nii.gz"))
    nib.save(nib.Nifti1Image(prior_3d.astype(np.uint8), ref_img.affine),
             os.path.join(OUT_DIR, "localizer_mni_prior_mask.nii.gz"))

    # Permutation tests (N = 100 within-subject permutations)
    modal_k_minus = int(stats.mode(arms["minus_prior/active_voxel"]["chosen_k"], keepdims=False).mode)
    modal_c_minus = float(stats.mode(arms["minus_prior/active_voxel"]["chosen_C"], keepdims=False).mode)
    rng = np.random.RandomState(SEED)
    null_prior, null_minus, null_leaky_wb = [], [], []
    print(f"Running {N_PERM} within-subject permutations...", flush=True)
    t_perm = time.time()
    for b in range(N_PERM):
        yp = permute_within_subjects(y, groups, rng)
        null_prior.append(run_nested_logreg(X_prior, yp, groups, None, C_GRID)["mean"])
        pipe_m = Pipeline([("reduce", Reduce(method="sumf", k=modal_k_minus)),
                           ("scale", StandardScaler()), ("clf", make_l2_logreg(modal_c_minus))])
        sc_m = [float(pipe_m.fit(X_minus[tr], yp[tr]).score(X_minus[te], yp[te]))
                for tr, te in outer.split(X_minus, yp, groups)]
        null_minus.append(float(np.mean(sc_m)))
        top_leak = np.argsort(-summed_f(X, yp))[:1000]
        pipe_l = Pipeline([("scale", StandardScaler()), ("clf", make_l2_logreg(1.0))])
        sc_l = [float(pipe_l.fit(X[tr][:, top_leak], yp[tr]).score(X[te][:, top_leak], yp[te]))
                for tr, te in outer.split(X[:, top_leak], yp, groups)]
        null_leaky_wb.append(float(np.mean(sc_l)))
    print(f"  Permutations done in {time.time()-t_perm:.1f}s: prior_null={np.mean(null_prior):.3f}, "
          f"minus_null={np.mean(null_minus):.3f}, leaky_wb_null={np.mean(null_leaky_wb):.3f}", flush=True)

    pipe_mf = Pipeline([("reduce", Reduce(method="sumf", k=modal_k_minus)),
                        ("scale", StandardScaler()), ("clf", make_l2_logreg(modal_c_minus))])
    obs_minus_fixed_mean = float(np.mean([
        float(pipe_mf.fit(X_minus[tr], y[tr]).score(X_minus[te], y[te]))
        for tr, te in outer.split(X_minus, y, groups)
    ]))
    p_perm_prior = float((1 + sum(v >= arms["prior/no_selection"]["mean"] for v in null_prior)) / (N_PERM + 1))
    p_perm_minus = float((1 + sum(v >= obs_minus_fixed_mean for v in null_minus)) / (N_PERM + 1))

    # Closed-form correlated selection-bias check on balanced binary retinotopy pair (horiz vs vert, n=188)
    bin_mask = np.isin(y, [0, 1])
    Xb, gb = X[bin_mask], groups[bin_mask]
    ug = np.unique(gb)
    half_a = np.isin(gb, ug[::2])
    Za, Zb = StandardScaler().fit_transform(Xb[half_a]), StandardScaler().fit_transform(Xb[~half_a])
    ga = gb[half_a]
    rng_b = np.random.RandomState(42)
    vbs = []
    for _ in range(40):
        ya = np.zeros(len(ga))
        for g_id in np.unique(ga):
            pos = np.where(ga == g_id)[0]
            ya[pos] = [1.0, -1.0] if rng_b.rand() < 0.5 else [-1.0, 1.0]
        sc_a = ya @ Za
        t_idx = np.argsort(-(sc_a ** 2))[:100]
        sgn = np.sign(sc_a[t_idx]); sgn[sgn == 0] = 1.0
        vbs.append(float(np.var(Zb[:, t_idx] @ sgn, ddof=1) / 100.0))
    b_s_loc = max(1.0, float(np.mean(vbs)))
    k_eff_loc = 100.0 / b_s_loc
    nb = len(Xb)
    q = 100.0 / (2.0 * p_wb)
    c_val = norm.isf(q)
    m_val = 1.0 + c_val * norm.pdf(c_val) / q
    nt, nv = nb * 0.9, nb * 0.1
    pred_iid_bin = float(norm.cdf(np.sqrt(100.0) * (m_val / nb - 1.0 / nt) / np.sqrt(m_val / nb + nv / (nt ** 2))))
    pred_corr_bin = float(norm.cdf(np.sqrt(k_eff_loc) * (m_val / nb - 1.0 / nt) / np.sqrt(m_val / nb + nv / (nt ** 2))))

    obs_bin_leak_lr, obs_bin_leak_cent = [], []
    for _ in range(30):
        yp_b = rng_b.permutation(np.tile([1.0, -1.0], len(ug)))
        Zfull = StandardScaler().fit_transform(Xb)
        l_idx = np.argsort(-((yp_b @ Zfull) ** 2))[:100]
        fold_lr, fold_cent = [], []
        for tr, te in GroupKFold(n_splits=10).split(Xb, yp_b, gb):
            sc = StandardScaler().fit(Xb[tr][:, l_idx])
            Ztr, Zte = sc.transform(Xb[tr][:, l_idx]), sc.transform(Xb[te][:, l_idx])
            clf = LogisticRegression(C=1.0, solver="liblinear", tol=1e-3, max_iter=2000).fit(Ztr, yp_b[tr])
            fold_lr.append(float(clf.score(Zte, yp_b[te])))
            mp, mn = Ztr[yp_b[tr] > 0].mean(0), Ztr[yp_b[tr] < 0].mean(0)
            fold_cent.append(float(np.mean(np.sign((Zte - 0.5 * (mp + mn)) @ (mp - mn)) == yp_b[te])))
        obs_bin_leak_lr.append(float(np.mean(fold_lr)))
        obs_bin_leak_cent.append(float(np.mean(fold_cent)))

    out = {
        "versions": versions(),
        "n_subjects": len(subj_ids),
        "n_examples": n_examples,
        "contrasts_6way": TASK6_CONTRASTS,
        "contrasts_4way_coarse": COARSE4_CONTRASTS,
        "p_wb": p_wb,
        "p_prior": p_prior,
        "prior_share": p_prior / p_wb,
        "prior_regions": prior_names,
        "n_schaefer_parcels": n_sch_rois,
        "outer_splits": OUTER_SPLITS,
        "inner_splits": INNER_SPLITS,
        "arms": arms,
        "scaling_curve": scaling_curve,
        "coarse4_summary": coarse4,
        "stats": {
            "prior_sel_minus_nosel_pts": float(100.0 * np.mean(diff_prior)),
            "prior_t": t_prior,
            "prior_p": p_prior_diff,
            "prior_tost_3pts_p": tost_prior_3,
            "prior_tost_5pts_p": tost_prior_5,
            "wb_sel_minus_nosel_pts": float(100.0 * np.mean(diff_wb)),
            "wb_t": t_wb,
            "wb_p": p_wb_diff,
            "declined_selection_folds_in_prior": int(sum(k >= p_prior for k in arms["prior/active_voxel"]["chosen_k"])),
        },
        "anatomy": anatomy_by_k,
        "permutation": {
            "n_perm": N_PERM,
            "prior_null_mean": float(np.mean(null_prior)),
            "prior_null_max": float(np.max(null_prior)),
            "prior_p": p_perm_prior,
            "minus_prior_fixed_k": modal_k_minus,
            "minus_prior_fixed_c": modal_c_minus,
            "minus_prior_fixed_obs": obs_minus_fixed_mean,
            "minus_prior_null_mean": float(np.mean(null_minus)),
            "minus_prior_null_max": float(np.max(null_minus)),
            "minus_prior_p": p_perm_minus,
            "null_leaky_wb_6way_mean": float(np.mean(null_leaky_wb)),
        },
        "binary_closed_form_check": {
            "n": nb,
            "p": p_wb,
            "k": 100,
            "b_s": round(b_s_loc, 3),
            "k_eff": round(k_eff_loc, 2),
            "pred_iid": round(pred_iid_bin, 4),
            "pred_corr": round(pred_corr_bin, 4),
            "obs_null_leak_centroid": round(float(np.mean(obs_bin_leak_cent)), 4),
            "obs_null_leak_logreg": round(float(np.mean(obs_bin_leak_lr)), 4),
        },
    }
    with open(out_json, "w") as f:
        json.dump(out, f, indent=1)
    print("LOCALIZER 94-SUBJECT COMPLETE!", json.dumps(out["stats"], indent=1), flush=True)


if __name__ == "__main__":
    sys.exit(main())
