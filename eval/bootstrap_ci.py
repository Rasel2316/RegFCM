"""
Bootstrap confidence intervals for pairwise Dice comparisons (RegFCM vs baselines).

Reproduces the 95% bootstrap CIs reported in Table 6 of:
  Mondal et al., "A Regularized Fuzzy C-Means Clustering Technique for
  Brain MRI Segmentation", Frontiers in Radiology, Manuscript ID 2007672.

Method
------
Paired bootstrap resampling (10,000 resamples, seed=42).  For each resample
we draw n subjects with replacement, compute mean Dice for RegFCM and for
the baseline, and record the difference.  The 2.5th and 97.5th percentiles
of the difference distribution form the 95% CI.

Usage
-----
  python eval/bootstrap_ci.py
"""

import csv
import numpy as np
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

REGFCM_CSV  = RESULTS_DIR / "brats2021_regfcm_per_subject.csv"
BASELINE_CSVS = {
    "K-means": RESULTS_DIR / "brats2021_kmeans_per_subject.csv",
    "FCM"    : RESULTS_DIR / "brats2021_fcm_per_subject.csv",
    "AFCM"   : RESULTS_DIR / "brats2021_afcm_per_subject.csv",
    "IIFCM"  : RESULTS_DIR / "brats2021_iifcm_per_subject.csv",
}

N_BOOT  = 10_000
SEED    = 42


def load_dice(path, dice_col="Dice"):
    """Return a dict {subject_id: dice_score} from a per-subject CSV."""
    scores = {}
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            sid = row.get("Subject_ID") or row.get("subject") or row.get("subject_id")
            try:
                scores[sid] = float(row[dice_col])
            except (ValueError, KeyError):
                pass
    return scores


def bootstrap_ci(a, b, n_boot=N_BOOT, seed=SEED):
    """Paired bootstrap CI for mean(a) - mean(b)."""
    rng = np.random.default_rng(seed)
    n = len(a)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[i] = a[idx].mean() - b[idx].mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return diffs.mean(), lo, hi


def main():
    reg_dict = load_dice(REGFCM_CSV)

    print(f"{'Baseline':<10}  {'n':>5}  {'RegFCM':>8}  {'Baseline':>8}  "
          f"{'ΔDice':>7}  {'95% CI'}")
    print("-" * 65)

    for name, path in BASELINE_CSVS.items():
        base_dict = load_dice(path)
        common = sorted(set(reg_dict) & set(base_dict))
        if not common:
            print(f"{name:<10}  no overlapping subjects")
            continue
        a = np.array([reg_dict[s]  for s in common])
        b = np.array([base_dict[s] for s in common])
        mean_diff, lo, hi = bootstrap_ci(a, b)
        print(f"{name:<10}  {len(common):>5}  {a.mean():>8.4f}  {b.mean():>8.4f}  "
              f"{mean_diff:>+7.4f}  [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
