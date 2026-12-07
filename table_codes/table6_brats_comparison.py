"""
Table 6 — BraTS 2021 quantitative comparison (all methods)
===========================================================
Reproduces Table 6 of:
  Mondal et al., "A Regularized Fuzzy C-Means Clustering Technique for
  Brain MRI Segmentation", Frontiers in Radiology, Manuscript ID 2007672.

Reads the per-subject result CSVs from results/ and computes:
  - Mean Dice ± SD, Jaccard, HD95 for each method
  - RegFCM win rate vs each baseline (fraction of subjects where RegFCM > baseline)
  - Two-sided Wilcoxon signed-rank p-value (paired per-subject Dice)
  - 95% bootstrap CI for paired mean ΔDice (10,000 resamples, seed=42)

Usage
-----
  python table_codes/table6_brats_comparison.py
"""

import csv
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

REGFCM_CSV    = RESULTS_DIR / "brats2021_regfcm_per_subject.csv"
BASELINE_CSVS = {
    "K-means": RESULTS_DIR / "brats2021_kmeans_per_subject.csv",
    "FCM"    : RESULTS_DIR / "brats2021_fcm_per_subject.csv",
    "IIFCM"  : RESULTS_DIR / "brats2021_iifcm_per_subject.csv",
    "AFCM"   : RESULTS_DIR / "brats2021_afcm_per_subject.csv",
}

N_BOOT = 10_000
SEED   = 42


def load_csv(path):
    """Return dict {subject_id: {Dice, Jaccard, HD95}} from per-subject CSV."""
    rows = {}
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            sid = row.get("Subject_ID") or row.get("subject") or row.get("subject_id")
            try:
                rows[sid] = {
                    "Dice":    float(row["Dice"]),
                    "Jaccard": float(row["Jaccard"]),
                    "HD95":    float(row["HD95"]),
                }
            except (ValueError, KeyError):
                pass
    return rows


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
    reg = load_csv(REGFCM_CSV)
    reg_dice_all  = np.array([v["Dice"]    for v in reg.values()])
    reg_jac_all   = np.array([v["Jaccard"] for v in reg.values()])
    reg_hd95_all  = np.array([v["HD95"]    for v in reg.values()])

    print("Table 6 — BraTS2021 quantitative comparison")
    print(f"{'Method':<12} {'n':>5}  {'Dice mean±SD':>16} {'Jaccard':>8} {'HD95':>7}"
          f"  {'Wins%':>6}  {'p-value':>12}  {'95% CI (ΔDice)':>18}")
    print("-" * 105)

    # RegFCM row
    print(f"{'RegFCM':<12} {len(reg):>5}  "
          f"{reg_dice_all.mean():>7.4f}±{reg_dice_all.std():>6.3f}  "
          f"{reg_jac_all.mean():>8.4f} {reg_hd95_all.mean():>7.2f}  "
          f"{'---':>6}  {'---':>12}  {'---':>18}")

    for name, path in BASELINE_CSVS.items():
        base = load_csv(path)
        common = sorted(set(reg) & set(base))
        a = np.array([reg[s]["Dice"]  for s in common])
        b = np.array([base[s]["Dice"] for s in common])
        b_jac  = np.array([base[s]["Jaccard"] for s in common])
        b_hd95 = np.array([base[s]["HD95"]    for s in common])

        wins = (a > b).mean()
        _, p  = stats.wilcoxon(a, b)
        _, lo, hi = bootstrap_ci(a, b)

        print(f"{name:<12} {len(common):>5}  "
              f"{b.mean():>7.4f}±{b.std():>6.3f}  "
              f"{b_jac.mean():>8.4f} {b_hd95.mean():>7.2f}  "
              f"{wins:>6.1%}  {p:>12.2e}  [{lo:+.3f}, {hi:+.3f}]")

    print()
    print("Source CSVs: results/brats2021_*_per_subject.csv")
    print("RegFCM parameters: alpha=1.0, beta=0.1, lambda_s=0.05, max_iter=30, seed=42")
    print("Bootstrap: 10,000 paired resamples, seed=42")


if __name__ == "__main__":
    main()
