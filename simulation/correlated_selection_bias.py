"""
Correlated-feature generalization of the closed-form selection-bias approximation (Eq. 5), validated on
spatially smoothed 3D Gaussian random fields and on real StarPlus single-trial beta-series fMRI data.

In spatially correlated fMRI data, selecting the top k features on all n examples picks spatially
contiguous clusters of positively correlated voxels with matching contrast signs. While the expected
manufactured margin scales linearly with k, the variance of the linear combination on held-out test folds
is inflated by the spatial cluster factor b_S(k) >= 1 among the k selected features, reducing the
effective number of independent selected features to k_eff = k / b_S(k).

Crucially, b_S(k) is estimated WITHOUT real labels and WITHOUT high-dimensional Marchenko-Pastur bias via
split-half unlabeled Rademacher probing on X: split rows of X into two disjoint group-respecting halves
(X_A, X_B), draw random null signs y_A in {+1,-1}^{n_A} on X_A, select top-k features S with signs s_j on
standardized X_A, and measure the out-of-sample variance ratio V_B = Var_{i in B}(sum_{j in S} s_j z_{B,ij}) / k
on standardized X_B. For independent features E[V_B] = 1 identically for any (n, p); for correlated fMRI
features E[V_B] = b_S(k) > 1 directly measures the spatial variance inflation of top-k selection.
"""
import json
import os
import sys
import urllib.request
import warnings

warnings.filterwarnings("ignore", message=".*iprint.*")
warnings.filterwarnings("ignore", category=FutureWarning)

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn.glm.first_level import FirstLevelModel
from nilearn.maskers import NiftiMasker
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

OUT = sys.argv[1] if len(sys.argv) > 1 else "correlated_selection_bias.json"
DATA_DIR = "/kaggle/working/data" if os.path.isdir("/kaggle/working") else "./data"
SEEDS = 20
N_PROBES = 40
TR = 0.5
STIM_DURATION = 4.0
SECOND_STIM_OFFSET = 8.0

STARPLUS_URLS = {
    "04799": "http://www.cs.cmu.edu/afs/cs.cmu.edu/project/theo-81/www/data-starplus-04799-v7.mat",
    "04820": "http://www.cs.cmu.edu/afs/cs.cmu.edu/project/theo-83/www/data-starplus-04820-v7.mat",
    "04847": "http://www.cs.cmu.edu/afs/cs.cmu.edu/project/theo-81/www/data-starplus-04847-v7.mat",
}


def top_mean_chi2(k, p):
    q = min(max(k / (2.0 * p), 1e-12), 0.4999)
    c = norm.isf(q)
    return 1.0 + c * norm.pdf(c) / q


def predicted_iid(n, p, k, folds=10):
    m = top_mean_chi2(k, p)
    n_t, n_v = n * (folds - 1) / folds, n / folds
    return float(norm.cdf(np.sqrt(k) * (m / n - 1.0 / n_t) / np.sqrt(m / n + n_v / n_t ** 2)))


def predicted_correlated(n_eff, p, k, k_eff, folds=10):
    m = top_mean_chi2(k, p)
    n_t, n_v = n_eff * (folds - 1) / folds, n_eff / folds
    denom = np.sqrt(max(1e-12, m / n_eff + n_v / (n_t ** 2)))
    return float(norm.cdf(np.sqrt(k_eff) * (m / n_eff - 1.0 / n_t) / denom))


def estimate_unlabeled_keff(X, k, groups=None, seed=0):
    """Split-half unlabeled Rademacher probe for spatial cluster variance factor b_S(k)."""
    rng = np.random.RandomState(seed)
    n, p = X.shape
    k = min(k, p)
    if groups is not None:
        ug = np.unique(groups)
        half_g = set(ug[::2])
        mask_a = np.array([g in half_g for g in groups])
    else:
        mask_a = (np.arange(n) % 2) == 0
    Xa, Xb = X[mask_a], X[~mask_a]
    Za = StandardScaler().fit_transform(Xa)
    Zb = StandardScaler().fit_transform(Xb)
    ga = groups[mask_a] if groups is not None else None

    vbs = []
    for _ in range(N_PROBES):
        if ga is not None:
            ug_a = np.unique(ga)
            counts = [np.sum(ga == g) for g in ug_a]
            if all(c == 2 for c in counts):
                ya = np.zeros(len(ga))
                for g in ug_a:
                    pos = np.where(ga == g)[0]
                    ya[pos] = [1.0, -1.0] if rng.rand() < 0.5 else [-1.0, 1.0]
            else:
                signs = rng.choice([1.0, -1.0], size=len(ug_a))
                g2s = dict(zip(ug_a, signs))
                ya = np.array([g2s[g] for g in ga])
        else:
            ya = np.ones(len(Za))
            ya[:len(Za) // 2] = -1.0
            rng.shuffle(ya)
        scores = ya @ Za
        top_idx = np.argsort(-(scores ** 2))[:k]
        s = np.sign(scores[top_idx])
        s[s == 0] = 1.0
        proj_b = Zb[:, top_idx] @ s
        vbs.append(float(np.var(proj_b, ddof=1) / k))
    b_s = max(1.0, float(np.mean(vbs)))
    return float(k / b_s), b_s


def centroid_acc(Xtr, ytr, Xte, yte):
    sc = StandardScaler().fit(Xtr)
    Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
    mu_p, mu_n = Ztr[ytr > 0].mean(0), Ztr[ytr < 0].mean(0)
    s = (Zte - (mu_p + mu_n) / 2) @ (mu_p - mu_n)
    return float(np.mean(np.sign(s) == yte))


def logreg_acc(Xtr, ytr, Xte, yte):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(Xtr), ytr)
    return float(clf.score(sc.transform(Xte), yte))


def make_3d_field(n, grid_shape, sigma_vox, seed):
    rng = np.random.RandomState(seed)
    raw = rng.standard_normal((n,) + grid_shape).astype(np.float32)
    if sigma_vox > 0:
        for i in range(n):
            raw[i] = gaussian_filter(raw[i], sigma=sigma_vox, mode="nearest")
    return raw.reshape(n, -1)


def eval_leaky_and_nested(X, y, k, groups=None, folds=10, seed=0):
    Z_full = StandardScaler().fit_transform(X)
    leak_idx = np.argsort(-((y @ Z_full) ** 2))[:k]
    splitter = (GroupKFold(n_splits=folds).split(X, y, groups)
                if groups is not None
                else StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed).split(X, y))
    lc, ll, nc = [], [], []
    for tr, te in splitter:
        lc.append(centroid_acc(X[tr][:, leak_idx], y[tr], X[te][:, leak_idx], y[te]))
        ll.append(logreg_acc(X[tr][:, leak_idx], y[tr], X[te][:, leak_idx], y[te]))
        Ztr = StandardScaler().fit_transform(X[tr])
        in_idx = np.argsort(-((y[tr] @ Ztr) ** 2))[:k]
        nc.append(centroid_acc(X[tr][:, in_idx], y[tr], X[te][:, in_idx], y[te]))
    return float(np.mean(lc)), float(np.mean(ll)), float(np.mean(nc))


def build_starplus_betas(subject, cache_dir=DATA_DIR):
    """Exact StarPlus single-trial beta-series pipeline matching starplus_ablation.py / starplus_null_leakage.py."""
    os.makedirs(cache_dir, exist_ok=True)
    dest = os.path.join(cache_dir, f"data-starplus-{subject}-v7.mat")
    if not (os.path.exists(dest) and os.path.getsize(dest) > 1_000_000):
        urllib.request.urlretrieve(STARPLUS_URLS[subject], dest)
    mat = loadmat(dest, squeeze_me=True, struct_as_record=False)
    info, data, meta = np.atleast_1d(mat["info"]), np.atleast_1d(mat["data"]), mat["meta"]
    dimx, dimy, dimz = int(meta.dimx), int(meta.dimy), int(meta.dimz)
    col_to_coord = np.asarray(meta.colToCoord, dtype=int) - 1
    n_tp = int(max(int(e.maxt) for e in info))
    volume = np.zeros((dimx, dimy, dimz, n_tp), dtype=np.float32)
    mask = np.zeros((dimx, dimy, dimz), dtype=np.uint8)
    mask[col_to_coord[:, 0], col_to_coord[:, 1], col_to_coord[:, 2]] = 1
    for i, entry in enumerate(info):
        d = np.asarray(data[i], dtype=np.float32)
        t0 = int(entry.mint) - 1
        volume[col_to_coord[:, 0], col_to_coord[:, 1], col_to_coord[:, 2], t0:t0 + d.shape[0]] = d.T
    func_img, mask_img = nib.Nifti1Image(volume, np.eye(4)), nib.Nifti1Image(mask, np.eye(4))

    rows = []
    for i, entry in enumerate(info):
        if int(entry.cond) <= 1:
            continue
        onset0 = (int(entry.mint) - 1) * TR
        fs = str(entry.firstStimulus)
        fl, sl = ("picture", "sentence") if fs == "P" else ("sentence", "picture")
        rows.append({"onset": onset0, "duration": STIM_DURATION,
                     "trial_type": f"t{i}_{fl}", "base_label": fl, "trial": i})
        rows.append({"onset": onset0 + SECOND_STIM_OFFSET, "duration": STIM_DURATION,
                     "trial_type": f"t{i}_{sl}", "base_label": sl, "trial": i})
    events_full = pd.DataFrame(rows)
    glm = FirstLevelModel(t_r=TR, hrf_model="spm", drift_model="cosine", high_pass=0.01,
                          mask_img=mask_img, smoothing_fwhm=None, minimize_memory=False, verbose=0)
    glm.fit(func_img, events=events_full[["onset", "duration", "trial_type"]])
    masker = NiftiMasker(mask_img=mask_img, standardize=False).fit()
    X_rows, y_rows, g_rows = [], [], []
    for _, ev in events_full.iterrows():
        beta_img = glm.compute_contrast(ev["trial_type"], output_type="effect_size")
        X_rows.append(np.asarray(masker.transform(beta_img)).reshape(-1))
        y_rows.append(1.0 if ev["base_label"] == "picture" else -1.0)
        g_rows.append(int(ev["trial"]))
    return np.vstack(X_rows).astype(np.float32), np.array(y_rows), np.array(g_rows)


def main():
    print("=== Part 1: 3D Spatially Correlated Gaussian Field Validation ===", flush=True)
    sim_rows = []
    configs = [
        (80, (18, 18, 16), 0.0, 100),
        (80, (18, 18, 16), 0.8, 100),
        (80, (18, 18, 16), 1.3, 100),
        (80, (18, 18, 16), 1.8, 100),
        (80, (18, 18, 16), 1.3, 25),
        (80, (18, 18, 16), 1.3, 250),
        (160, (18, 18, 16), 0.0, 100),
        (160, (18, 18, 16), 1.3, 100),
        (160, (18, 18, 16), 1.8, 100),
        (80, (25, 25, 25), 1.3, 100),
        (80, (25, 25, 25), 1.8, 250),
        (160, (25, 25, 25), 1.5, 250),
    ]
    for n, gshape, sigma, k in configs:
        p = int(np.prod(gshape))
        X0 = make_3d_field(n, gshape, sigma, seed=999)
        k_eff, b_s = estimate_unlabeled_keff(X0, k=k, seed=42)
        pred_iid = predicted_iid(n, p, k, folds=10)
        pred_corr = predicted_correlated(n, p, k, k_eff, folds=10)
        lcs, lls, ncs = [], [], []
        for s in range(SEEDS):
            Xs = make_3d_field(n, gshape, sigma, seed=s)
            ys = np.repeat([1.0, -1.0], n // 2)
            lc, ll, nc = eval_leaky_and_nested(Xs, ys, k=k, folds=10, seed=s)
            lcs.append(lc); lls.append(ll); ncs.append(nc)
        row = {
            "n": n, "p": p, "sigma_vox": sigma, "k": k,
            "b_s": round(b_s, 3), "k_eff": round(k_eff, 2),
            "pred_iid": round(pred_iid, 4),
            "pred_corr": round(pred_corr, 4),
            "sim_leak_centroid": round(float(np.mean(lcs)), 4),
            "sim_leak_logreg": round(float(np.mean(lls)), 4),
            "sim_nested": round(float(np.mean(ncs)), 4),
            "err_iid_centroid": round(abs(pred_iid - float(np.mean(lcs))), 4),
            "err_corr_centroid": round(abs(pred_corr - float(np.mean(lcs))), 4),
            "err_iid_logreg": round(abs(pred_iid - float(np.mean(lls))), 4),
            "err_corr_logreg": round(abs(pred_corr - float(np.mean(lls))), 4),
        }
        sim_rows.append(row)
        print(json.dumps(row), flush=True)

    print("=== Part 2: Real StarPlus fMRI Null-Label Validation ===", flush=True)
    sp_rows = {}
    for subj in ["04799", "04820", "04847"]:
        X, y_real, groups = build_starplus_betas(subj)
        n, p = X.shape
        subj_res = {"n": n, "p": p, "by_k": {}}
        for k in [50, 100, 250]:
            k_eff, b_s = estimate_unlabeled_keff(X, k=k, groups=groups, seed=0)
            pred_iid = predicted_iid(n, p, k, folds=10)
            pred_corr = predicted_correlated(n, p, k, k_eff, folds=10)
            rng = np.random.RandomState(123)
            lcs, lls, ncs = [], [], []
            for s in range(50):
                # Permute across examples retaining trial grouping of folds (matching starplus_null_leakage.py)
                y_perm = rng.permutation(y_real)
                lc, ll, nc = eval_leaky_and_nested(X, y_perm, k=k, groups=groups, folds=10, seed=s)
                lcs.append(lc); lls.append(ll); ncs.append(nc)
            entry = {
                "b_s": round(b_s, 3), "k_eff": round(k_eff, 2),
                "pred_iid": round(pred_iid, 4),
                "pred_corr": round(pred_corr, 4),
                "obs_null_leak_centroid": round(float(np.mean(lcs)), 4),
                "obs_null_leak_logreg": round(float(np.mean(lls)), 4),
                "obs_null_nested": round(float(np.mean(ncs)), 4),
            }
            subj_res["by_k"][str(k)] = entry
            print(f"[StarPlus {subj} k={k}]", json.dumps(entry), flush=True)
        sp_rows[subj] = subj_res

    smoothed = [r for r in sim_rows if r["sigma_vox"] > 0]
    summary = {
        "smoothed_mae_iid_centroid_pts": round(100 * float(np.mean([r["err_iid_centroid"] for r in smoothed])), 2),
        "smoothed_mae_corr_centroid_pts": round(100 * float(np.mean([r["err_corr_centroid"] for r in smoothed])), 2),
        "smoothed_mae_iid_logreg_pts": round(100 * float(np.mean([r["err_iid_logreg"] for r in smoothed])), 2),
        "smoothed_mae_corr_logreg_pts": round(100 * float(np.mean([r["err_corr_logreg"] for r in smoothed])), 2),
        "all_max_err_corr_centroid_pts": round(100 * float(np.max([r["err_corr_centroid"] for r in sim_rows])), 2),
        "all_max_err_corr_logreg_pts": round(100 * float(np.max([r["err_corr_logreg"] for r in sim_rows])), 2),
    }
    print("SUMMARY:", json.dumps(summary), flush=True)
    with open(OUT, "w") as f:
        json.dump({"seeds": SEEDS, "n_probes": N_PROBES, "sim_rows": sim_rows,
                   "starplus_null": sp_rows, "summary": summary}, f, indent=1)


if __name__ == "__main__":
    main()
