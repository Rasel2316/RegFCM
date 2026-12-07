"""
Table C.1 — Label-free evaluation (Appendix C)
===============================================
Reproduces Table C.1 of:
  Mondal et al., "A Regularized Fuzzy C-Means Clustering Technique for
  Brain MRI Segmentation", Frontiers in Radiology, Manuscript ID 2007672.

Reads results/labelfree_all_methods.csv and reports mean Dice for each
method under the FLAIR-intensity cluster-selection rule (no ground-truth
labels needed at inference: selects the cluster with highest mean FLAIR
intensity as the whole-tumor prediction).

Usage
-----
  python table_codes/tableC1_labelfree.py
"""

import pandas as pd
import numpy as np
from pathlib import Path

RESULTS_CSV = Path(__file__).resolve().parent.parent / "results" / "labelfree_all_methods.csv"


def main():
    if not RESULTS_CSV.exists():
        print(f"ERROR: {RESULTS_CSV} not found.")
        print("Run:  python eval/labelfree_evaluation.py --data_dir /path/to/BraTS2021_TrainingSet/")
        return

    df = pd.read_csv(RESULTS_CSV)
    print(f"Loaded {len(df)} rows from {RESULTS_CSV.name}")

    methods = [c for c in df.columns if c not in ("subject_id", "Subject_ID", "subject")]
    print()
    print("Table C.1 — Label-free evaluation (FLAIR-intensity cluster selection)")
    print(f"{'Method':<12}  {'n':>5}  {'Mean Dice':>10}  {'Median Dice':>12}")
    print("-" * 50)

    for m in methods:
        col = pd.to_numeric(df[m], errors="coerce").dropna()
        if len(col) == 0:
            print(f"{m:<12}  {'N/A':>5}")
            continue
        print(f"{m:<12}  {len(col):>5}  {col.mean():>10.4f}  {col.median():>12.4f}")

    print()
    print("Source: results/labelfree_all_methods.csv")
    print("Selection rule: cluster with highest mean FLAIR intensity = whole tumor")


if __name__ == "__main__":
    main()
