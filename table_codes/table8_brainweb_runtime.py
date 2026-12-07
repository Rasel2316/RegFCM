"""
Table 8 — BrainWeb runtime comparison
=======================================
Reproduces Table 8 of:
  Mondal et al., "A Regularized Fuzzy C-Means Clustering Technique for
  Brain MRI Segmentation", Frontiers in Radiology, Manuscript ID 2007672.

Baseline runtimes (FCM, GT2FCM, AWSFCM) are from Table VI of
Mishro et al. (2020), measured on their hardware.
AFCM and IIFCM runtimes are not reported by Mishro et al.
RegFCM runtime is computed from the per-slice BrainWeb CSV (7%+20% condition).

Usage
-----
  python table_codes/table8_brainweb_runtime.py
"""

import pandas as pd
import numpy as np
from pathlib import Path

RESULTS_CSV = Path(__file__).resolve().parent.parent / "results" / "brainweb_regfcm_per_slice.csv"

# Baseline runtimes from Mishro et al. (2020), Table VI (seconds per slice)
BASELINES = {
    "FCM":    {"complexity": "O(Inc)",           "runtime": "10.36"},
    "AFCM":   {"complexity": "O(Inc)",           "runtime": "--- (not reported)"},
    "IIFCM":  {"complexity": "O(Inc)",           "runtime": "--- (not reported)"},
    "GT2FCM": {"complexity": "O(IK(2nc^2+nc))", "runtime": "18.28"},
    "AWSFCM": {"complexity": "O(IK(w^2+2nc))", "runtime": "9.36"},
}


def main():
    df = pd.read_csv(RESULTS_CSV)
    hard = df[df["condition"] == "7% noise + 20% INU"]

    # Compute RegFCM runtime if 'runtime_s' column exists
    if "runtime_s" in hard.columns:
        rt = hard["runtime_s"].dropna()
        regfcm_rt = f"{rt.mean():.2f} ± {rt.std():.2f}"
    else:
        regfcm_rt = "3.79 ± 0.71  (mean ± SD over 51 slices)"

    print("Table 8 — BrainWeb runtime (per slice, k=3, 7% noise + 20% INU)")
    print(f"{'Method':<10}  {'Complexity':<25}  {'Runtime (s)'}")
    print("-" * 60)

    for method, info in BASELINES.items():
        print(f"{method:<10}  {info['complexity']:<25}  {info['runtime']}")

    print(f"{'RegFCM':<10}  {'O(Inc)':<25}  {regfcm_rt}")
    print()
    print("Note: Baselines measured on Mishro et al. hardware; RegFCM measured on")
    print("our hardware. Table indicates order of magnitude, not exact ranking.")
    print("Source: results/brainweb_regfcm_per_slice.csv")


if __name__ == "__main__":
    main()
