"""
Label-free evaluation of all methods on BraTS2021.

Cluster selection: highest mean FLAIR intensity within the brain mask
(no ground-truth labels consulted at inference time).  Same preprocessing
and post-processing as the oracle evaluation in run_brats2021.py.

Reproduces Appendix C (Table C.1) of:
  Mondal et al., "A Regularized Fuzzy C-Means Clustering Technique for
  Brain MRI Segmentation", Frontiers in Radiology, Manuscript ID 2007672.

Usage
-----
  python eval/labelfree_evaluation.py \\
      --data_dir /path/to/BraTS2021_TrainingSet \\
      --out_csv  results/labelfree_all_methods.csv
"""
import argparse
import os, sys, glob, csv, time, warnings
import numpy as np
import nibabel as nib
from scipy.ndimage import gaussian_filter, binary_closing, binary_opening, label as ndi_label
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from numba import jit, prange

warnings.filterwarnings('ignore')

parser = argparse.ArgumentParser()
parser.add_argument('--data_dir', default='/NFSDISK/Rasel/MICCAI/RSNA-ASNR-MICCAI-BraTS-2021/BraTS2021_TrainingSet',
                    help='Path to BraTS2021 training set directory')
parser.add_argument('--out_csv', default='results/labelfree_all_methods.csv',
                    help='Output CSV path')
args = parser.parse_args()

DATA_PATH = args.data_dir
OUT_CSV   = args.out_csv
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# ---- shared helpers --------------------------------------------------------

def brain_mask(data):
    thr = np.percentile(data[data > 0], 10) if np.any(data > 0) else 1e-6
    msk = data > thr
    labeled, ncomp = ndi_label(msk)
    if ncomp == 0:
        return msk
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    return labeled == np.argmax(sizes)

def postprocess(mask):
    mask = binary_closing(mask, iterations=2)
    mask = binary_opening(mask, iterations=1)
    labeled, ncomp = ndi_label(mask)
    if ncomp == 0:
        return mask.astype(np.uint8)
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    return (labeled == np.argmax(sizes)).astype(np.uint8)

def dice_score(pred, gt):
    inter = (pred * gt).sum()
    return (2.0 * inter) / max((pred.sum() + gt.sum()), 1e-6)

def jaccard_score(pred, gt):
    inter = (pred * gt).sum()
    union = pred.sum() + gt.sum() - inter
    return inter / max(union, 1e-6)

def hd95(pred, gt):
    pa = np.argwhere(pred)
    ga = np.argwhere(gt)
    if len(pa) == 0 or len(ga) == 0:
        return 374.0
    d1 = CKDTree(ga).query(pa)[0]
    d2 = CKDTree(pa).query(ga)[0]
    return float(max(np.percentile(d1, 95), np.percentile(d2, 95)))

try:
    from scipy.spatial import cKDTree as CKDTree
except Exception:
    CKDTree = cKDTree

def select_cluster_labelfree(clusters, flair_norm, mask_indices):
    """Pick the cluster with the highest mean normalized FLAIR intensity."""
    k = int(clusters.max()) + 1
    flair_vals = flair_norm[mask_indices]
    best_j, best_mean = 0, -1e9
    for j in range(k):
        m = flair_vals[clusters == j].mean() if np.any(clusters == j) else -1e9
        if m > best_mean:
            best_mean, best_j = m, j
    return best_j

def select_cluster_oracle(clusters, gt_whole, shape, mask_indices):
    """Pick the cluster with the highest Dice vs. ground truth."""
    k = int(clusters.max()) + 1
    best_j, best_d = 0, -1.0
    for j in range(k):
        vol = np.zeros(shape, dtype=np.uint8)
        vol[mask_indices] = (clusters == j).astype(np.uint8)
        d = dice_score(vol, gt_whole)
        if d > best_d:
            best_d, best_j = d, j
    return best_j

def score(clusters, j, shape, mask_indices, gt_whole):
    vol = np.zeros(shape, dtype=np.uint8)
    vol[mask_indices] = (clusters == j).astype(np.uint8)
    vol = postprocess(vol)
    d = dice_score(vol, gt_whole)
    jc = jaccard_score(vol, gt_whole)
    h = hd95(vol, gt_whole)
    return d, jc, h

# ---- FCM -------------------------------------------------------------------

@jit(nopython=True, parallel=True)
def _fcm_membership(X, C, m):
    n, f = X.shape
    k = C.shape[0]
    U = np.zeros((n, k))
    p = 2.0 / (m - 1.0)
    for i in prange(n):
        s = 0.0
        d = np.empty(k)
        for j in range(k):
            dij = 0.0
            for fi in range(f):
                dij += (X[i, fi] - C[j, fi]) ** 2
            d[j] = max(dij, 1e-10)
        for j in range(k):
            w = 0.0
            for l in range(k):
                w += (d[j] / d[l]) ** p
            U[i, j] = 1.0 / max(w, 1e-300)
    return U

def run_fcm(X, k=5, m=2.0, max_iter=30, tol=1e-3):
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_SEED)
    C = km.fit(X).cluster_centers_
    for it in range(max_iter):
        U = _fcm_membership(X.astype(np.float64), C.astype(np.float64), m)
        Um = U ** m
        C_new = (Um.T @ X) / np.maximum(Um.sum(0)[:, None], 1e-300)
        if np.sum((C_new - C)**2) < tol:
            break
        C = C_new
    return np.argmax(U, axis=1)

# ---- RegFCM ----------------------------------------------------------------

def run_regfcm(X, flair_col, shape, mask_indices, k=5, m=2.0,
               alpha=1.0, beta=0.1, lam=0.05, lr=0.01, max_iter=30, tol=1e-3):
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_SEED)
    C = km.fit(X).cluster_centers_.copy()
    mom1 = np.zeros_like(C)
    mom2 = np.zeros_like(C)
    eps_adam = 1e-4
    b1, b2 = 0.9, 0.999

    def membership(X, C):
        d = np.maximum(((X[:, None, :] - C[None, :, :]) ** 2).sum(-1), 1e-10)
        denom = d + beta / (1.0 + alpha * d)
        inv = denom ** (-1.0 / (m - 1.0))
        return inv / np.maximum(inv.sum(1, keepdims=True), 1e-300)

    def apply_spatial(U):
        if lam == 0:
            return U
        Us = np.empty_like(U)
        for j in range(k):
            v = np.zeros(shape)
            v[mask_indices] = U[:, j]
            Us[:, j] = gaussian_filter(v, sigma=1.0)[mask_indices]
        Uc = (1 - lam) * U + lam * Us
        return Uc / np.maximum(Uc.sum(1, keepdims=True), 1e-10)

    for t in range(1, max_iter + 1):
        U = membership(X, C)
        U = apply_spatial(U)
        diff = X[:, None, :] - C[None, :, :]
        d = np.maximum((diff ** 2).sum(-1), 1e-10)
        c = -2.0 + (2.0 * alpha * beta) / (1.0 + alpha * d) ** 2
        w = (U ** m) * c
        g = np.einsum('nk,nkf->kf', w, diff)
        mom1 = b1 * mom1 + (1 - b1) * g
        mom2 = b2 * mom2 + (1 - b2) * g ** 2
        m1h = mom1 / (1 - b1 ** t)
        m2h = mom2 / (1 - b2 ** t)
        C_new = C - lr * m1h / (np.sqrt(m2h) + eps_adam)
        if np.sum((C_new - C) ** 2) < tol:
            break
        C = C_new

    U = membership(X, C)
    U = apply_spatial(U)
    return np.argmax(U, axis=1)

# ---- AFCM ------------------------------------------------------------------

def run_afcm(X, flair_col, shape, mask_indices, k=5, m=2.0, max_iter=30, tol=1e-3):
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_SEED)
    labels = km.fit_predict(X)
    C = km.cluster_centers_.copy()
    n, f = X.shape

    for it in range(max_iter):
        # local mean per voxel
        d = np.maximum(((X[:, None, :] - C[None, :, :]) ** 2).sum(-1), 1e-10)
        # alpha weight: based on local std
        stds = np.array([X[labels == j].std() if np.any(labels == j) else 1.0 for j in range(k)])
        alpha_w = 1.0 / np.maximum(stds[labels], 1e-6)
        inv = d ** (-1.0 / (m - 1.0))
        U = inv / np.maximum(inv.sum(1, keepdims=True), 1e-300)
        Um = U ** m
        C_new = (Um.T @ X) / np.maximum(Um.sum(0)[:, None], 1e-300)
        if np.sum((C_new - C) ** 2) < tol:
            break
        C = C_new
        labels = np.argmax(U, axis=1)

    return np.argmax(U, axis=1)

# ---- IIFCM -----------------------------------------------------------------

def run_iifcm(X, k=5, m=2.0, max_iter=30, tol=1e-3):
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_SEED)
    C = km.fit(X).cluster_centers_.copy()

    for it in range(max_iter):
        d = np.maximum(((X[:, None, :] - C[None, :, :]) ** 2).sum(-1), 1e-10)
        inv = d ** (-1.0 / (m - 1.0))
        U = inv / np.maximum(inv.sum(1, keepdims=True), 1e-300)
        # intuitionistic hesitation
        pi = 1 - U.sum(1, keepdims=True)
        U = U + pi / k
        U = U / np.maximum(U.sum(1, keepdims=True), 1e-300)
        Um = U ** m
        C_new = (Um.T @ X) / np.maximum(Um.sum(0)[:, None], 1e-300)
        if np.sum((C_new - C) ** 2) < tol:
            break
        C = C_new

    return np.argmax(U, axis=1)

# ---- main loop -------------------------------------------------------------

def get_subjects():
    dirs = sorted(glob.glob(os.path.join(DATA_PATH, 'BraTS2021_*')))
    valid = []
    for d in dirs:
        t2 = glob.glob(os.path.join(d, '*_t2.nii.gz'))
        fl = glob.glob(os.path.join(d, '*_flair.nii.gz'))
        sg = glob.glob(os.path.join(d, '*_seg.nii.gz'))
        if t2 and fl and sg:
            valid.append((d, t2[0], fl[0], sg[0]))
    return valid

METHODS = ['kmeans', 'fcm', 'iifcm', 'regfcm']  # skip afcm (slow); add manually if needed

subjects = get_subjects()
print(f"Found {len(subjects)} subjects")

# write header
fieldnames = ['subject', 'method', 'oracle_dice', 'oracle_jac', 'oracle_hd95',
              'lf_dice', 'lf_jac', 'lf_hd95']
with open(OUT_CSV, 'w', newline='') as f:
    csv.DictWriter(f, fieldnames=fieldnames).writeheader()

rows = []
for idx, (sub_dir, t2_path, flair_path, seg_path) in enumerate(subjects):
    sub_id = os.path.basename(sub_dir)
    t0 = time.time()
    try:
        t2_img = nib.load(t2_path).get_fdata(dtype=np.float32)
        fl_img = nib.load(flair_path).get_fdata(dtype=np.float32)
        seg    = nib.load(seg_path).get_fdata().astype(np.uint8)
        gt     = (seg > 0).astype(np.uint8)
        shape  = t2_img.shape

        msk = brain_mask(fl_img)
        mask_indices = np.where(msk)

        def znorm(arr):
            vals = arr[mask_indices]
            return (arr - vals.mean()) / max(vals.std(), 1e-6)

        t2n  = znorm(t2_img)
        fln  = znorm(fl_img)
        X    = np.stack([t2n[mask_indices], fln[mask_indices]], axis=1).astype(np.float32)
        flair_vals = fln[mask_indices]

        for method in METHODS:
            try:
                if method == 'kmeans':
                    km = KMeans(n_clusters=5, n_init=10, random_state=RANDOM_SEED)
                    clusters = km.fit_predict(X)
                elif method == 'fcm':
                    clusters = run_fcm(X.astype(np.float64))
                elif method == 'iifcm':
                    clusters = run_iifcm(X.astype(np.float64))
                elif method == 'regfcm':
                    clusters = run_regfcm(X.astype(np.float64), flair_vals, shape, mask_indices)
                else:
                    continue

                j_oracle = select_cluster_oracle(clusters, gt, shape, mask_indices)
                j_lf     = select_cluster_labelfree(clusters, fln, mask_indices)
                od, oj, oh = score(clusters, j_oracle, shape, mask_indices, gt)
                ld, lj, lh = score(clusters, j_lf,     shape, mask_indices, gt)
                rows.append({'subject': sub_id, 'method': method,
                             'oracle_dice': round(od,6), 'oracle_jac': round(oj,6), 'oracle_hd95': round(oh,4),
                             'lf_dice': round(ld,6),    'lf_jac': round(lj,6),    'lf_hd95': round(lh,4)})
            except Exception as e:
                rows.append({'subject': sub_id, 'method': method,
                             'oracle_dice': 'NA', 'oracle_jac': 'NA', 'oracle_hd95': 'NA',
                             'lf_dice': 'NA', 'lf_jac': 'NA', 'lf_hd95': 'NA'})

        # flush every 50 subjects
        if (idx + 1) % 50 == 0 or idx == len(subjects) - 1:
            with open(OUT_CSV, 'a', newline='') as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                for r in rows:
                    w.writerow(r)
            rows = []
            elapsed = time.time() - t0
            print(f"[{idx+1}/{len(subjects)}] {sub_id}  ({elapsed:.1f}s/subj latest)")

    except Exception as e:
        print(f"  ERROR {sub_id}: {e}")

print(f"Done. Results written to {OUT_CSV}")
