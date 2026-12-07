"""
BrainWeb Experiment — RegFCM brain tissue segmentation (CSF / GM / WM)
=======================================================================
Dataset : BrainWeb phantom (18 subjects, 1 mm isotropic, normal protocol)
Slices  : 50-100 (51 axial slices per subject) from each T1-weighted NIfTI
Labels  : CSF, GM, WM raw-binary ground-truth files (.rawb.gz)

Paper parameters
----------------
  alpha = 2.5,  beta = 0.075,  lambda_s = 0.5
  convergence : sum ||mu^(t+1) - mu^t||^2 < 1e-5,  max_iter = 1000

Usage
-----
  python run_brainweb.py \\
      --data_dir  /path/to/BrainWeb/NIfTI/ \\
      --gt_dir    /path/to/BrainWeb/GroundTruth/ \\
      --out_csv   results_brainweb.csv
"""

import argparse
import gzip
import os

import numpy as np
import nibabel as nib
import pandas as pd
from scipy.stats import zscore
from medpy.metric.binary import dc, jc

from regfcm import RegFCM


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def load_slice(nii_path, slice_idx):
    """Return one axial slice (float32) from a NIfTI file."""
    vol = nib.load(nii_path).get_fdata(dtype=np.float32)
    return vol[:, :, slice_idx]


def load_gt_slice(rawb_gz_path, slice_idx, dims=(181, 217, 181)):
    """Load a BrainWeb compressed raw-binary ground-truth and return one slice."""
    with gzip.open(rawb_gz_path, 'rb') as f:
        arr = np.frombuffer(f.read(), dtype=np.uint8).reshape(dims)
    return arr[slice_idx, :, :]


# ---------------------------------------------------------------------------
# Per-slice segmentation
# ---------------------------------------------------------------------------

def segment_slice(t1_slice, alpha, beta, lambda_s, max_iter, tol):
    """
    Run RegFCM on a single 2-D T1 slice.

    Returns
    -------
    seg : ndarray uint8  (same shape as t1_slice)
        Label map: 1=CSF, 2=GM, 3=WM  (sorted by centroid intensity).
    """
    # Brain mask: non-zero voxels
    brain_mask = t1_slice > 0
    if brain_mask.sum() == 0:
        return np.zeros_like(t1_slice, dtype=np.uint8)

    mask_idx   = np.where(brain_mask)
    brain_vals = t1_slice[mask_idx]
    X          = zscore(brain_vals).reshape(-1, 1)

    model = RegFCM(
        n_clusters=3, m=2.0,
        alpha=alpha, beta=beta, lambda_s=lambda_s,
        max_iter=max_iter, tol=tol,
        lr=0.001, sigma=1.0, random_state=42,
    )
    labels, centroids, _ = model.fit_predict(
        X, volume_shape=t1_slice.shape, mask_idx=mask_idx
    )

    # Sort clusters CSF(dark) → GM → WM(bright) by centroid intensity
    order  = np.argsort(centroids.flatten())
    remap  = {old: new + 1 for new, old in enumerate(order)}
    seg    = np.zeros_like(t1_slice, dtype=np.uint8)
    mapped = np.vectorize(remap.get)(labels)
    seg[mask_idx] = mapped
    return seg


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def dice_jaccard(pred_mask, gt_mask):
    if pred_mask.sum() == 0 and gt_mask.sum() == 0:
        return 1.0, 1.0
    if pred_mask.sum() == 0 or gt_mask.sum() == 0:
        return 0.0, 0.0
    return dc(pred_mask, gt_mask), jc(pred_mask, gt_mask)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description='RegFCM BrainWeb experiment')
    p.add_argument('--data_dir', required=True,
                   help='Directory with BrainWeb T1 NIfTI files (*.nii)')
    p.add_argument('--gt_dir', required=True,
                   help='Directory with ground-truth .rawb.gz files '
                        '(phantom_1.0mm_normal_{csf,gry,wht}.rawb.gz)')
    p.add_argument('--out_csv', default='results_brainweb.csv')
    p.add_argument('--slice_start', type=int, default=50)
    p.add_argument('--slice_end',   type=int, default=100)
    # RegFCM hyper-parameters (paper values)
    p.add_argument('--alpha',    type=float, default=2.5)
    p.add_argument('--beta',     type=float, default=0.075)
    p.add_argument('--lambda_s', type=float, default=0.5)
    p.add_argument('--max_iter', type=int,   default=1000)
    p.add_argument('--tol',      type=float, default=1e-5)
    return p.parse_args()


def main():
    args = parse_args()

    nii_files = sorted(f for f in os.listdir(args.data_dir) if f.endswith('.nii'))
    print(f"Found {len(nii_files)} NIfTI files in {args.data_dir}")

    gt_csf_path = os.path.join(args.gt_dir, 'phantom_1.0mm_normal_csf.rawb.gz')
    gt_gm_path  = os.path.join(args.gt_dir, 'phantom_1.0mm_normal_gry.rawb.gz')
    gt_wm_path  = os.path.join(args.gt_dir, 'phantom_1.0mm_normal_wht.rawb.gz')

    rows = []

    for nii_file in nii_files:
        nii_path = os.path.join(args.data_dir, nii_file)
        print(f"\n--- {nii_file} ---")

        for sl in range(args.slice_start, args.slice_end + 1):
            t1_slice = load_slice(nii_path, sl).T          # transpose to match GT orientation

            gt_csf = (load_gt_slice(gt_csf_path, sl) >= 120).astype(np.uint8)
            gt_gm  = (load_gt_slice(gt_gm_path,  sl) >= 120).astype(np.uint8)
            gt_wm  = (load_gt_slice(gt_wm_path,  sl) >= 120).astype(np.uint8)

            seg = segment_slice(t1_slice,
                                alpha=args.alpha, beta=args.beta,
                                lambda_s=args.lambda_s,
                                max_iter=args.max_iter, tol=args.tol)

            csf_pred = (seg == 1).astype(np.uint8)
            gm_pred  = (seg == 2).astype(np.uint8)
            wm_pred  = (seg == 3).astype(np.uint8)

            d_csf, j_csf = dice_jaccard(csf_pred, gt_csf)
            d_gm,  j_gm  = dice_jaccard(gm_pred,  gt_gm)
            d_wm,  j_wm  = dice_jaccard(wm_pred,  gt_wm)

            rows.append({
                'file': nii_file, 'slice': sl,
                'csf_dice': d_csf, 'csf_jac': j_csf,
                'gm_dice':  d_gm,  'gm_jac':  j_gm,
                'wm_dice':  d_wm,  'wm_jac':  j_wm,
            })

    df = pd.DataFrame(rows)
    df.to_csv(args.out_csv, index=False)

    print(f"\n{'='*60}")
    print("RESULTS (mean over all files and slices)")
    print(f"{'='*60}")
    for tissue, col in [('CSF', 'csf'), ('GM', 'gm'), ('WM', 'wm')]:
        print(f"  {tissue}  Dice={df[f'{col}_dice'].mean():.4f}  "
              f"Jaccard={df[f'{col}_jac'].mean():.4f}")
    print(f"\nFull results saved to: {os.path.abspath(args.out_csv)}")
    print(f"Parameters: alpha={args.alpha}, beta={args.beta}, "
          f"lambda_s={args.lambda_s}, max_iter={args.max_iter}, tol={args.tol}")


if __name__ == '__main__':
    main()
