"""
BraTS 2021 Experiment — RegFCM whole-tumour segmentation
=========================================================
Dataset : RSNA-ASNR-MICCAI BraTS 2021 Training Set (1251 subjects)
Inputs  : T2-weighted + FLAIR (z-score normalised, 2-channel feature)
Task    : Whole-tumour segmentation (label 1 ∪ 2 ∪ 4 → foreground)
Metrics : Dice, Jaccard, HD95  (oracle cluster selection)

Paper parameters
----------------
  alpha = 1.0,  beta = 0.1,  lambda_s = 0.05
  max_iter = 30,  tol = 1e-3  (never triggered before cap in 1251 subjects)

Usage
-----
  python run_brats2021.py \\
      --data_dir  /path/to/BraTS2021_TrainingSet/ \\
      --out_csv   results_brats2021.csv
"""

import argparse
import csv
import datetime
import glob
import os
import time

import numpy as np
import nibabel as nib
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage import morphology
from tqdm import tqdm

from regfcm import RegFCM

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


# ---------------------------------------------------------------------------
# Brain mask
# ---------------------------------------------------------------------------

def brain_mask(t2, flair, pct=10, thr=100):
    """Combined T2+FLAIR percentile mask, morphologically cleaned."""
    nz_t2 = t2[t2 > 0]
    nz_fl = flair[flair > 0]
    if len(nz_t2) == 0 or len(nz_fl) == 0:
        return np.zeros_like(t2, dtype=np.uint8)
    t2_thr = max(np.percentile(nz_t2, pct), thr)
    fl_thr = max(np.percentile(nz_fl, pct), thr)
    msk = (t2 > t2_thr) & (flair > fl_thr)
    msk = morphology.binary_closing(msk, morphology.ball(2))
    msk = morphology.binary_opening(msk, morphology.ball(1))
    lb  = ndimage.label(msk)[0]
    if lb.max() > 0:
        sz      = np.bincount(lb.ravel())
        sz[0]   = 0
        msk     = (lb == sz.argmax())
    return msk.astype(np.uint8)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def dice(pred, gt):
    pred = (pred > 0).astype(np.uint8)
    gt   = (gt   > 0).astype(np.uint8)
    if gt.sum() == 0 and pred.sum() == 0:
        return 1.0
    if gt.sum() == 0 or pred.sum() == 0:
        return 0.0
    return float(2.0 * (pred * gt).sum() / (pred.sum() + gt.sum()))


def jaccard(pred, gt):
    pred = (pred > 0).astype(np.uint8)
    gt   = (gt   > 0).astype(np.uint8)
    if gt.sum() == 0 and pred.sum() == 0:
        return 1.0
    if gt.sum() == 0 or pred.sum() == 0:
        return 0.0
    inter = float((pred * gt).sum())
    return inter / (pred.sum() + gt.sum() - inter)


def hd95(pred, gt):
    pred = (pred > 0).astype(np.uint8)
    gt   = (gt   > 0).astype(np.uint8)
    if pred.sum() == 0 and gt.sum() == 0:
        return 0.0
    if pred.sum() == 0 or gt.sum() == 0:
        return float(np.sqrt(sum(d ** 2 for d in pred.shape)))
    ps = pred & ~ndimage.binary_erosion(pred)
    gs = gt   & ~ndimage.binary_erosion(gt)
    pp = np.argwhere(ps) if ps.any() else np.argwhere(pred)
    gp = np.argwhere(gs) if gs.any() else np.argwhere(gt)
    d_p2g = cKDTree(gp).query(pp, k=1)[0]
    d_g2p = cKDTree(pp).query(gp, k=1)[0]
    val   = float(np.percentile(np.concatenate([d_p2g, d_g2p]), 95))
    return val if np.isfinite(val) else float(np.sqrt(sum(d**2 for d in pred.shape)))


# ---------------------------------------------------------------------------
# Oracle cluster selection  (highest Dice vs. ground truth)
# ---------------------------------------------------------------------------

def best_cluster(clusters, gt_wt):
    scores = [(dice((clusters == i).astype(np.uint8), gt_wt), i)
              for i in range(int(clusters.max()) + 1)]
    scores.sort(key=lambda x: (-x[0], x[1]))
    return scores[0][1]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description='RegFCM BraTS2021 experiment')
    p.add_argument('--data_dir', required=True,
                   help='Root of BraTS2021_TrainingSet (contains BraTS2021_* folders)')
    p.add_argument('--out_csv', default='results_brats2021.csv')
    p.add_argument('--n_subjects', type=int, default=1251,
                   help='Number of subjects to process (default: all 1251)')
    # RegFCM hyper-parameters (paper values)
    p.add_argument('--alpha',    type=float, default=1.0)
    p.add_argument('--beta',     type=float, default=0.1)
    p.add_argument('--lambda_s', type=float, default=0.05)
    p.add_argument('--max_iter', type=int,   default=30)
    return p.parse_args()


def main():
    args = parse_args()

    # Collect valid subject directories
    all_dirs = sorted(glob.glob(os.path.join(args.data_dir, 'BraTS2021_*')))
    valid    = [d for d in all_dirs
                if os.path.isdir(d)
                and glob.glob(os.path.join(d, '*_t2.nii.gz'))
                and glob.glob(os.path.join(d, '*_flair.nii.gz'))
                and glob.glob(os.path.join(d, '*_seg.nii.gz'))]
    valid = valid[:args.n_subjects]
    print(f"Processing {len(valid)} subjects | "
          f"alpha={args.alpha} beta={args.beta} lambda_s={args.lambda_s} "
          f"max_iter={args.max_iter}")

    # RegFCM — 30-iteration cap with tol=1e-3 convergence check.
    # In practice, convergence is rarely reached before 30 iterations on BraTS volumes;
    # this matches the exact setting used to produce results/brats2021_regfcm_per_subject.csv.
    model = RegFCM(
        n_clusters=5, m=2.0,
        alpha=args.alpha, beta=args.beta, lambda_s=args.lambda_s,
        max_iter=args.max_iter, tol=1e-3,
        lr=0.01, sigma=1.0, random_state=RANDOM_SEED,
    )

    fieldnames = ['Subject_ID', 'Dice', 'Jaccard', 'HD95', 'Time_s',
                  'Voxels', 'Alpha', 'Beta', 'Lambda_s']
    with open(args.out_csv, 'w', newline='') as f:
        csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    agg = {'dice': [], 'jac': [], 'hd': [], 'time': []}

    for subj_dir in tqdm(valid, desc='Subjects'):
        sid = os.path.basename(subj_dir)
        t0  = time.time()
        try:
            t2_img = nib.load(glob.glob(os.path.join(subj_dir, '*_t2.nii.gz'))[0])
            t2     = t2_img.get_fdata()
            flair  = nib.load(glob.glob(os.path.join(subj_dir, '*_flair.nii.gz'))[0]).get_fdata()
            seg    = nib.load(glob.glob(os.path.join(subj_dir, '*_seg.nii.gz'))[0]).get_fdata()

            msk = brain_mask(t2, flair)
            if msk.sum() == 0:
                continue

            idx  = np.where(msk > 0)
            t2n  = (t2    - t2.mean())    / max(t2.std(),    1e-6)
            fln  = (flair - flair.mean()) / max(flair.std(), 1e-6)
            X    = np.column_stack([t2n[idx], fln[idx]])

            labels, _, _ = model.fit_predict(
                X, volume_shape=msk.shape, mask_idx=idx)

            cl       = np.zeros_like(msk, dtype=np.uint8)
            cl[idx]  = labels

            # Sort clusters by mean T2 intensity (ascending)
            order = sorted(
                [(i, t2[cl == i].mean()) for i in range(model.n_clusters) if (cl == i).any()],
                key=lambda x: x[1])
            remap = {old: new for new, (old, _) in enumerate(order)}
            cl_r  = np.zeros_like(cl)
            for old, new in remap.items():
                cl_r[cl == old] = new
            cl = cl_r

            gt_wt = ((seg == 1) | (seg == 2) | (seg == 4)).astype(np.uint8)
            tc    = best_cluster(cl, gt_wt)
            tm    = (cl == tc).astype(np.uint8)

            # Post-processing: keep largest component + morphological closing/opening
            lb, nf = ndimage.label(tm)
            if nf > 0:
                sz = ndimage.sum(tm, lb, range(1, nf + 1))
                tm = (lb == (np.argmax(sz) + 1)).astype(np.uint8)
            tm = ndimage.binary_closing(tm, iterations=2).astype(np.uint8)
            tm = ndimage.binary_opening(tm, iterations=1).astype(np.uint8)

            elapsed = time.time() - t0
            d_val   = dice(tm, gt_wt)
            j_val   = jaccard(tm, gt_wt)
            h_val   = hd95(tm, gt_wt)

            agg['dice'].append(d_val)
            agg['jac'].append(j_val)
            agg['hd'].append(h_val)
            agg['time'].append(elapsed)

            with open(args.out_csv, 'a', newline='') as f:
                csv.DictWriter(f, fieldnames=fieldnames).writerow({
                    'Subject_ID': sid,
                    'Dice':       f'{d_val:.6f}',
                    'Jaccard':    f'{j_val:.6f}',
                    'HD95':       f'{h_val:.4f}',
                    'Time_s':     f'{elapsed:.2f}',
                    'Voxels':     X.shape[0],
                    'Alpha':      model.alpha,
                    'Beta':       model.beta,
                    'Lambda_s':   model.lambda_s,
                })

        except Exception as e:
            elapsed = time.time() - t0
            print(f"  ERROR {sid}: {e}")
            with open(args.out_csv, 'a', newline='') as f:
                csv.DictWriter(f, fieldnames=fieldnames).writerow({
                    'Subject_ID': sid, 'Dice': 'ERROR', 'Jaccard': 'ERROR',
                    'HD95': 'ERROR', 'Time_s': f'{elapsed:.2f}',
                    'Voxels': 0, 'Alpha': model.alpha,
                    'Beta': model.beta, 'Lambda_s': model.lambda_s,
                })

    if agg['dice']:
        ad, sd = np.mean(agg['dice']),   np.std(agg['dice'])
        aj, sj = np.mean(agg['jac']),    np.std(agg['jac'])
        ah, sh = np.mean(agg['hd']),     np.std(agg['hd'])
        at_    = np.mean(agg['time'])
        print(f"\n{'='*60}")
        print(f"FINAL  (n={len(agg['dice'])} subjects)")
        print(f"{'='*60}")
        print(f"Dice    : {ad:.4f} ± {sd:.4f}")
        print(f"Jaccard : {aj:.4f} ± {sj:.4f}")
        print(f"HD95    : {ah:.2f} ± {sh:.2f} mm")
        print(f"Time    : {at_:.1f} s/subject")
        print(f"Results : {os.path.abspath(args.out_csv)}")


if __name__ == '__main__':
    main()
