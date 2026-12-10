"""
Embedded multivariate sparsity (exact l1 logistic regression and elastic-net logistic regression) and
unsupervised 3D spatial Ward parcellation compared against univariate active-voxel selection and the
ventral temporal (VT) anatomical prior on Haxby (all 6 subjects), under strictly nested leave-one-run-out
cross-validation.

Also measures the anatomical convergence of embedded sparsity on the whole brain (39,912 voxels):
in each outer fold, what fraction of voxels assigned non-zero weights by l1 and elastic-net logistic
regression fall inside VT, and the corresponding hypergeometric enrichment over VT's share of the brain.
"""
import json
import os
import platform
import sys
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*iprint.*")

from joblib import Parallel, delayed
from scipy.sparse import csr_matrix
from scipy.stats import hypergeom
import nibabel as nib
import numpy as np
import pandas as pd
import sklearn
import nilearn
from nilearn import datasets
from nilearn.maskers import NiftiMasker
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.image import grid_to_graph
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler

try:
    from celer import LogisticRegression as CelerLogReg
    HAS_CELER = True
except ImportError:
    HAS_CELER = False

SUBJECTS = [1, 2, 3, 4, 5, 6]
INNER_SPLITS = 4
N_JOBS = int(os.environ.get("FMRI_N_JOBS", "12"))
WARD_JOBS = int(os.environ.get("FMRI_WARD_JOBS", "12"))
SEED = 0
# Spans ~5 active voxels up to >n_train (~1,700 active voxels across 8 OvR classes)
C_L1_GRID = [0.01, 0.02, 0.05, 0.10, 0.15]
C_ENET_GRID = [0.02, 0.05, 0.10, 0.20]
C_PRIOR_GRID = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0]
L1_RATIO_ENET = 0.5
K_WARD_WB = [100, 250, 500, 1000, 2000]
K_WARD_VT = [25, 50, 100, 200]
OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
OUT_NAME = "haxby_modern_controls.json"


def versions():
    v = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit-learn": sklearn.__version__,
        "nilearn": nilearn.__version__,
        "nibabel": nib.__version__,
    }
    if HAS_CELER:
        import celer
        v["celer"] = celer.__version__
    return v


def fetch_with_retry(subject, attempts=5, wait=90):
    for i in range(attempts):
        try:
            return datasets.fetch_haxby(subjects=[subject])
        except Exception as exc:
            print(f"fetch_haxby attempt {i + 1}/{attempts} failed: {exc!r}; retrying in {wait}s", flush=True)
            time.sleep(wait)
    return datasets.fetch_haxby(subjects=[subject])


def _sparsa_subproblem(Z_ws, Y, W_init, b_init, lam1, lam2, tol=5e-5, max_iter=250):
    """Barzilai-Borwein proximal gradient (SpaRSA) with Armijo line search on working set Z_ws."""
    n = Z_ws.shape[0]
    M = Y.shape[1]
    W = W_init.copy()
    b = b_init.copy()

    def f_grad(Wc, bc):
        logits = Z_ws @ Wc + bc[None, :]
        loss_v = (np.logaddexp(0.0, logits) - Y * logits).mean(axis=0) + 0.5 * lam2 * np.sum(Wc * Wc, axis=0)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
        diff = (probs - Y) / float(n)
        gW = Z_ws.T @ diff + lam2 * Wc
        gb = diff.sum(axis=0)
        return loss_v, gW, gb, diff

    f_val, gW, gb, diff = f_grad(W, b)
    alpha = np.ones(M, dtype=np.float64)

    for _ in range(max_iter):
        W_old, b_old, gW_old, gb_old, f_old = W, b, gW, gb, f_val
        W_new = np.empty_like(W)
        b_new = np.empty_like(b)
        act = np.ones(M, dtype=bool)
        for _ in range(20):
            step = 1.0 / alpha[act]
            U = W_old[:, act] - gW_old[:, act] * step[None, :]
            thr = lam1 * step[None, :]
            W_try = np.sign(U) * np.maximum(np.abs(U) - thr, 0.0)
            b_try = b_old[act] - gb_old[act] * np.minimum(step * 4.0, 2.0)

            logits_try = Z_ws @ W_try + b_try[None, :]
            f_try = (np.logaddexp(0.0, logits_try) - Y[:, act] * logits_try).mean(axis=0) + 0.5 * lam2 * np.sum(W_try * W_try, axis=0)
            dW = W_try - W_old[:, act]
            db = b_try - b_old[act]
            quad = (f_old[act]
                    + np.sum(gW_old[:, act] * dW, axis=0)
                    + gb_old[act] * db
                    + 0.5 * alpha[act] * np.sum(dW * dW, axis=0)
                    + 0.125 * alpha[act] * (db * db))
            ok = f_try <= quad + 1e-12
            if np.any(ok):
                ok_idx = np.where(act)[0][ok]
                W_new[:, ok_idx] = W_try[:, ok]
                b_new[ok_idx] = b_try[ok]
                act[ok_idx] = False
            if not np.any(act):
                break
            alpha[act] *= 2.0
        if np.any(act):
            W_new[:, act] = W_try[:, ~ok]
            b_new[act] = b_try[~ok]

        W, b = W_new, b_new
        f_val, gW, gb, diff = f_grad(W, b)
        sW = W - W_old
        yW = gW - gW_old
        ss = np.sum(sW * sW, axis=0)
        sy = np.sum(sW * yW, axis=0)
        valid = (ss > 1e-20) & (sy > 1e-20)
        alpha[valid] = np.clip(sy[valid] / ss[valid], 1e-3, 1e6)

        rel = np.max(np.linalg.norm(sW, axis=0) / np.maximum(1.0, np.linalg.norm(W, axis=0)))
        if rel < tol:
            break
    return W, b, diff


def fit_workingset_sparse_path(Ztr, ytr, classes, c_grid, l1_ratio=0.5, tol=5e-5, kkt_tol=1e-2):
    """Exact KKT-verified working-set SpaRSA across a sorted regularization path c_grid.
    Matches scikit-learn's OneVsRest LogisticRegression(penalty='elasticnet', l1_ratio=l1_ratio, C=c).
    Returns dict mapping c_val -> (active_indices, W_active, b_vec).
    """
    n, p = Ztr.shape
    M = len(classes)
    Y = np.column_stack([(ytr == cl).astype(np.float64) for cl in classes])
    p_pos = np.clip(Y.mean(axis=0), 1e-4, 1.0 - 1e-4)
    b = np.log(p_pos / (1.0 - p_pos))

    if p <= 2000:
        Z64 = np.ascontiguousarray(Ztr, dtype=np.float64)
        W = np.zeros((p, M), dtype=np.float64)
        sols = {}
        for c_val in sorted(c_grid):
            lam1 = l1_ratio / (c_val * float(n))
            lam2 = (1.0 - l1_ratio) / (c_val * float(n))
            W, b, _ = _sparsa_subproblem(Z64, Y, W, b, lam1, lam2, tol=tol, max_iter=350)
            act_idx = np.where(np.any(np.abs(W) > 1e-6, axis=1))[0]
            sols[c_val] = (act_idx.copy(), W[act_idx].copy(), b.copy())
        return sols

    Z32 = np.ascontiguousarray(Ztr, dtype=np.float32)
    W_full = np.zeros((p, M), dtype=np.float64)
    ws = np.array([], dtype=np.int64)
    diff = ((p_pos[None, :] - Y) / float(n)).astype(np.float32)
    sols = {}

    for c_val in sorted(c_grid):
        lam1 = l1_ratio / (c_val * float(n))
        lam2 = (1.0 - l1_ratio) / (c_val * float(n))

        g_abs = np.max(np.abs(Z32.T @ diff), axis=1)
        in_ws = np.zeros(p, dtype=bool)
        if len(ws) > 0:
            in_ws[ws] = True
        cand = np.where(~in_ws)[0]
        n_init = min(len(cand), max(500, len(ws) // 2))
        if n_init > 0:
            top_add = cand[np.argpartition(g_abs[cand], -n_init)[-n_init:]]
            ws = np.union1d(ws, top_add)
            in_ws[ws] = True

        for _ in range(15):
            Z_ws = np.ascontiguousarray(Z32[:, ws], dtype=np.float64)
            W_ws, b, diff64 = _sparsa_subproblem(Z_ws, Y, W_full[ws], b, lam1, lam2, tol=tol, max_iter=250)
            W_full[ws] = W_ws
            diff = diff64.astype(np.float32)

            g_all = np.max(np.abs(Z32.T @ diff), axis=1)
            viol = np.where((~in_ws) & (g_all > lam1 * (1.0 + kkt_tol)))[0]
            if len(viol) == 0:
                break
            if len(viol) > 1500:
                viol = viol[np.argpartition(g_all[viol], -1500)[-1500:]]
            ws = np.union1d(ws, viol)
            in_ws[ws] = True

        keep_mask = np.any(np.abs(W_full[ws]) > 1e-6, axis=1)
        W_full[ws[~keep_mask]] = 0.0
        act_idx = ws[keep_mask]
        sols[c_val] = (act_idx.copy(), W_full[act_idx].copy(), b.copy())
        ws = act_idx

    return sols


def _score_sparse_sol(Zte, yte, classes, sol):
    idx, W_act, b_v = sol
    if len(idx) > 0:
        logits = Zte[:, idx] @ W_act + b_v[None, :]
    else:
        logits = np.broadcast_to(b_v[None, :], (Zte.shape[0], len(classes)))
    return float(np.mean(classes[np.argmax(logits, axis=1)] == yte))


def _summarize_sparse_folds(res, p, vt_set=None):
    scores, chosen_c, nnz_counts, vt_fracs, vt_enrich, vt_pvals = [], [], [], [], [], []
    for acc_out, best_c, active in res:
        scores.append(acc_out)
        chosen_c.append(best_c)
        k_act = int(len(active))
        nnz_counts.append(k_act)
        if vt_set is not None and k_act > 0:
            in_vt = int(sum(1 for idx in active if idx in vt_set))
            frac = in_vt / k_act
            vt_share = len(vt_set) / p
            vt_fracs.append(float(frac))
            vt_enrich.append(float(frac / vt_share))
            vt_pvals.append(float(hypergeom.sf(in_vt - 1, p, len(vt_set), k_act)))
    out = {
        "mean": float(np.mean(scores)), "sd": float(np.std(scores)),
        "per_fold": scores, "chosen_C": chosen_c, "nnz_voxels": nnz_counts,
        "mean_nnz": float(np.mean(nnz_counts)),
    }
    if vt_set is not None and vt_fracs:
        out["vt_overlap"] = {
            "mean_in_vt_frac": float(np.mean(vt_fracs)),
            "min_in_vt_frac": float(np.min(vt_fracs)),
            "mean_enrichment": float(np.mean(vt_enrich)),
            "max_hypergeom_p": float(np.max(vt_pvals)),
        }
    return out


def _fit_one_l1_lr(Ztr, ytr, Zte, yte, c_val):
    if HAS_CELER and Ztr.shape[1] > 2000:
        Zf_tr = np.asfortranarray(Ztr, dtype=np.float64)
        Zf_te = np.asfortranarray(Zte, dtype=np.float64)
        clf = OneVsRestClassifier(CelerLogReg(penalty="l1", C=c_val, tol=1e-3, max_iter=150))
        clf.fit(Zf_tr, ytr)
        acc = float(clf.score(Zf_te, yte))
    else:
        clf = OneVsRestClassifier(
            LogisticRegression(penalty="l1", solver="liblinear", C=c_val, tol=1e-3, max_iter=2000, random_state=SEED)
        )
        clf.fit(Ztr, ytr)
        acc = float(clf.score(Zte, yte))
    W = np.vstack([e.coef_.ravel() for e in clf.estimators_])
    active = np.where(np.any(np.abs(W) > 1e-6, axis=0))[0]
    return acc, active


def _l1_outer_fold(X, y, runs, tr, te, classes, c_grid):
    inner = GroupKFold(n_splits=INNER_SPLITS)
    Xtr, ytr, rtr = X[tr], y[tr], runs[tr]
    if not HAS_CELER and X.shape[1] > 2000:
        return _sparsa_outer_fold(X, y, runs, tr, te, classes, c_grid, l1_ratio=1.0)
    c_scores = {c: [] for c in c_grid}
    for itr, ite in inner.split(Xtr, ytr, rtr):
        sc = StandardScaler().fit(Xtr[itr])
        Z_itr, Z_ite = sc.transform(Xtr[itr]), sc.transform(Xtr[ite])
        for c_val in c_grid:
            acc, _ = _fit_one_l1_lr(Z_itr, ytr[itr], Z_ite, ytr[ite], c_val)
            c_scores[c_val].append(acc)
    best_c = float(max(c_grid, key=lambda c: np.mean(c_scores[c])))
    sc_out = StandardScaler().fit(Xtr)
    acc_out, active = _fit_one_l1_lr(sc_out.transform(Xtr), ytr, sc_out.transform(X[te]), y[te], best_c)
    return acc_out, best_c, active


def _sparsa_outer_fold(X, y, runs, tr, te, classes, c_grid, l1_ratio):
    inner = GroupKFold(n_splits=INNER_SPLITS)
    Xtr, ytr, rtr = X[tr], y[tr], runs[tr]
    c_scores = {c: [] for c in c_grid}
    for itr, ite in inner.split(Xtr, ytr, rtr):
        sc = StandardScaler().fit(Xtr[itr])
        Z_itr, Z_ite = sc.transform(Xtr[itr]), sc.transform(Xtr[ite])
        sols = fit_workingset_sparse_path(Z_itr, ytr[itr], classes, c_grid, l1_ratio=l1_ratio)
        for c_val in c_grid:
            c_scores[c_val].append(_score_sparse_sol(Z_ite, ytr[ite], classes, sols[c_val]))
    best_c = float(max(c_grid, key=lambda c: np.mean(c_scores[c])))
    sc_out = StandardScaler().fit(Xtr)
    sol_out = fit_workingset_sparse_path(sc_out.transform(Xtr), ytr, classes, [best_c], l1_ratio=l1_ratio)[best_c]
    acc_out = _score_sparse_sol(sc_out.transform(X[te]), y[te], classes, sol_out)
    return acc_out, best_c, sol_out[0]


def eval_embedded_l1_logreg(X, y, runs, vt_set=None):
    outer = LeaveOneGroupOut()
    folds = list(outer.split(X, y, runs))
    classes = np.unique(y)
    p = X.shape[1]
    c_grid = C_L1_GRID if p > 2000 else C_PRIOR_GRID
    res = Parallel(n_jobs=N_JOBS, max_nbytes="1M")(
        delayed(_l1_outer_fold)(X, y, runs, tr, te, classes, c_grid) for tr, te in folds
    )
    return _summarize_sparse_folds(res, p, vt_set=vt_set)


def eval_embedded_enet_logreg(X, y, runs, l1_ratio=L1_RATIO_ENET, vt_set=None):
    outer = LeaveOneGroupOut()
    folds = list(outer.split(X, y, runs))
    classes = np.unique(y)
    p = X.shape[1]
    c_grid = C_ENET_GRID if p > 2000 else C_PRIOR_GRID
    res = Parallel(n_jobs=N_JOBS, max_nbytes="1M")(
        delayed(_sparsa_outer_fold)(X, y, runs, tr, te, classes, c_grid, l1_ratio) for tr, te in folds
    )
    return _summarize_sparse_folds(res, p, vt_set=vt_set)


def ward_labels_for_k_grid(X_fit, connectivity, k_grid):
    from sklearn.cluster._agglomerative import _hc_cut
    p = X_fit.shape[1]
    valid_ks = [k for k in k_grid if k < p] or [p]
    if valid_ks == [p]:
        return {p: np.arange(p)}
    Z_vox = StandardScaler().fit_transform(X_fit).T
    agg = AgglomerativeClustering(n_clusters=min(valid_ks), connectivity=connectivity,
                                  linkage="ward", compute_full_tree=True)
    agg.fit(Z_vox)
    return {k: _hc_cut(k, agg.children_, agg.n_leaves_) for k in valid_ks}


def pool_by_labels(X, labels, k):
    p = X.shape[1]
    counts = np.bincount(labels, minlength=k).astype(np.float32)
    counts[counts == 0] = 1.0
    proj = csr_matrix((1.0 / counts[labels], (np.arange(p), labels)), shape=(p, k), dtype=np.float32)
    return np.asarray(X @ proj, dtype=np.float32)


def _ward_one_outer_fold(X, y, runs, tr, te, conn, valid_ks):
    inner = GroupKFold(n_splits=INNER_SPLITS)
    Xtr, ytr, rtr = X[tr], y[tr], runs[tr]
    inner_acc = {k: [] for k in valid_ks}
    for itr, ite in inner.split(Xtr, ytr, rtr):
        cuts = ward_labels_for_k_grid(Xtr[itr], conn, valid_ks)
        for k in valid_ks:
            P_itr = pool_by_labels(Xtr[itr], cuts[k], k)
            P_ite = pool_by_labels(Xtr[ite], cuts[k], k)
            sc = StandardScaler().fit(P_itr)
            clf = OneVsRestClassifier(LogisticRegression(C=1.0, max_iter=5000))
            clf.fit(sc.transform(P_itr), ytr[itr])
            inner_acc[k].append(float(clf.score(sc.transform(P_ite), ytr[ite])))
    best_k = int(max(valid_ks, key=lambda k: np.mean(inner_acc[k])))
    cuts_outer = ward_labels_for_k_grid(Xtr, conn, [best_k])
    P_tr = pool_by_labels(Xtr, cuts_outer[best_k], best_k)
    P_te = pool_by_labels(X[te], cuts_outer[best_k], best_k)
    sc = StandardScaler().fit(P_tr)
    clf = OneVsRestClassifier(LogisticRegression(C=1.0, max_iter=5000))
    clf.fit(sc.transform(P_tr), ytr)
    return float(clf.score(sc.transform(P_te), y[te])), best_k


def eval_ward_parcellation(X, y, runs, mask_3d, k_grid):
    conn = grid_to_graph(*mask_3d.shape, mask=mask_3d)
    outer = LeaveOneGroupOut()
    valid_ks = [k for k in k_grid if k < X.shape[1]] or [X.shape[1]]
    folds = list(outer.split(X, y, runs))
    out = Parallel(n_jobs=WARD_JOBS, max_nbytes="1M")(
        delayed(_ward_one_outer_fold)(X, y, runs, tr, te, conn, valid_ks) for tr, te in folds
    )
    scores = [s for s, _ in out]
    chosen_ks = [k for _, k in out]
    return {
        "mean": float(np.mean(scores)), "sd": float(np.std(scores)),
        "per_fold": scores, "chosen_k": chosen_ks,
    }


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT_DIR, OUT_NAME)
    print("Versions:", json.dumps(versions()), flush=True)
    if os.path.isfile(out_path):
        with open(out_path) as f:
            results = json.load(f)
        results["versions"] = versions()
        results["c_enet_grid"] = C_ENET_GRID
        results["l1_ratio_enet"] = L1_RATIO_ENET
    else:
        results = {
            "versions": versions(),
            "c_l1_grid": C_L1_GRID,
            "c_enet_grid": C_ENET_GRID,
            "c_prior_grid": C_PRIOR_GRID,
            "l1_ratio_enet": L1_RATIO_ENET,
            "k_ward_wb": K_WARD_WB,
            "k_ward_vt": K_WARD_VT,
            "inner_splits": INNER_SPLITS,
            "subjects": {},
        }
    for subject in SUBJECTS:
        t_sub = time.time()
        h = fetch_with_retry(subject)
        labels = pd.read_csv(h.session_target[0], sep=" ")
        y_all, runs_all = labels["labels"].values, labels["chunks"].values
        whole_3d = nib.load(h.mask).get_fdata() > 0
        masker = NiftiMasker(mask_img=h.mask, runs=runs_all, smoothing_fwhm=4,
                             memory="nilearn_cache", memory_level=1, verbose=0)
        X_all = masker.fit_transform(h.func[0]).astype(np.float32)
        keep = y_all != "rest"
        X, y, runs = X_all[keep], y_all[keep], runs_all[keep]
        mvt = h.mask_vt[0] if isinstance(h.mask_vt, list) else h.mask_vt
        vt_3d = (nib.load(mvt).get_fdata() > 0) & whole_3d
        vt_idx = np.where(vt_3d.ravel()[np.where(whole_3d.ravel())[0]])[0]
        vt_set = set(int(i) for i in vt_idx)
        X_vt = X[:, vt_idx]
        print(f"[Subject {subject}] X={X.shape}, VT={len(vt_idx)}", flush=True)

        sres = results["subjects"].get(str(subject), {"n_wb": int(X.shape[1]), "n_vt": int(len(vt_idx)), "arms": {}})
        for label, fn in [
            ("wb/l1_logreg", lambda: eval_embedded_l1_logreg(X, y, runs, vt_set=vt_set)),
            ("vt/l1_logreg", lambda: eval_embedded_l1_logreg(X_vt, y, runs, vt_set=None)),
            ("wb/enet_logreg", lambda: eval_embedded_enet_logreg(X, y, runs, l1_ratio=L1_RATIO_ENET, vt_set=vt_set)),
            ("vt/enet_logreg", lambda: eval_embedded_enet_logreg(X_vt, y, runs, l1_ratio=L1_RATIO_ENET, vt_set=None)),
            ("wb/ward_parcel", lambda: eval_ward_parcellation(X, y, runs, whole_3d, K_WARD_WB)),
            ("vt/ward_parcel", lambda: eval_ward_parcellation(X_vt, y, runs, vt_3d, K_WARD_VT)),
        ]:
            if label in sres["arms"]:
                r = sres["arms"][label]
                print(f"  {label}: (cached) {r['mean']:.3f} +/- {r['sd']:.3f}", flush=True)
                continue
            t0 = time.time()
            r = fn()
            sres["arms"][label] = r
            extra = f" nnz={r.get('mean_nnz', 0):.0f}" if "mean_nnz" in r else ""
            if "vt_overlap" in r:
                extra += f" vt_enrich={r['vt_overlap']['mean_enrichment']:.1f}x ({100*r['vt_overlap']['mean_in_vt_frac']:.1f}%)"
            print(f"  {label}: {r['mean']:.3f} +/- {r['sd']:.3f}{extra} ({time.time()-t0:.1f}s)", flush=True)
            results["subjects"][str(subject)] = sres
            tmp_path = out_path + ".tmp"
            with open(tmp_path, "w") as f:
                json.dump(results, f, indent=1)
            os.replace(tmp_path, out_path)
        print(f"[Subject {subject}] complete in {time.time()-t_sub:.1f}s", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
