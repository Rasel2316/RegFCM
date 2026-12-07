"""
Table 1 — BrainWeb performance (3% noise + 0% INU)
====================================================
Reproduces Table 1 of:
  Mondal et al., "A Regularized Fuzzy C-Means Clustering Technique for
  Brain MRI Segmentation", Frontiers in Radiology, Manuscript ID 2007672.

Reads the per-slice result CSV already in results/ and prints the
mean Dice, Jaccard, and Segmentation Accuracy (SA) for each tissue
(CSF, GM, WM) under the 3% noise + 0% INU BrainWeb condition.

The RegFCM values are computed from the GitHub CSV; baseline values
(FCM, AFCM, IIFCM, GT2FCM, AWSFCM) are reproduced from Table VI of
Mishro et al. (2020) and are hard-coded below.

Usage
-----
  python table_codes/table1_brainweb_3pct.py
"""

import pandas as pd
from pathlib import Path

RESULTS_CSV = Path(__file__).resolve().parent.parent / "results" / "brainweb_regfcm_per_slice.csv"
CONDITION   = "3% noise + 0% INU"

# Baseline values reproduced from Mishro et al. (2020), Table VI
# Format: {method: {tissue: (Dice, Jaccard, SA)}}
BASELINES = {
    "FCM":    {"CSF": (0.6767, 0.5095, 0.8498), "GM": (0.8734, 0.7624, 0.8039), "WM": (0.8591, 0.7516, 0.8667)},
    "AFCM":   {"CSF": (0.6724, 0.5101, 0.8524), "GM": (0.8735, 0.7721, 0.8052), "WM": (0.8515, 0.7611, 0.8628)},
    "IIFCM":  {"CSF": (0.6814, 0.5144, 0.8541), "GM": (0.8814, 0.7601, 0.8121), "WM": (0.8611, 0.7548, 0.8699)},
    "GT2FCM": {"CSF": (0.6824, 0.5386, 0.8612), "GM": (0.8867, 0.7778, 0.8284), "WM": (0.8701, 0.7687, 0.8845)},
    "AWSFCM": {"CSF": (0.7035, 0.5379, 0.8654), "GM": (0.9035, 0.7889, 0.8265), "WM": (0.8824, 0.7826, 0.9022)},
}


def main():
    df = pd.read_csv(RESULTS_CSV)
    sub = df[df["condition"] == CONDITION]
    regfcm = sub.groupby("tissue")[["dice", "jaccard", "accuracy"]].mean()

    print(f"Table 1  —  BrainWeb {CONDITION}")
    print(f"{'Method':<10}  {'CSF-Dice':>9} {'GM-Dice':>8} {'WM-Dice':>8}  "
          f"{'CSF-Jac':>8} {'GM-Jac':>7} {'WM-Jac':>7}  "
          f"{'CSF-SA':>7} {'GM-SA':>6} {'WM-SA':>6}")
    print("-" * 100)

    for method, tissues in BASELINES.items():
        csf, gm, wm = tissues["CSF"], tissues["GM"], tissues["WM"]
        print(f"{method:<10}  {csf[0]:>9.4f} {gm[0]:>8.4f} {wm[0]:>8.4f}  "
              f"{csf[1]:>8.4f} {gm[1]:>7.4f} {wm[1]:>7.4f}  "
              f"{csf[2]:>7.4f} {gm[2]:>6.4f} {wm[2]:>6.4f}")

    r = {t: regfcm.loc[t] for t in ["CSF", "GM", "WM"]}
    print(f"{'RegFCM':<10}  "
          f"{r['CSF']['dice']:>9.4f} {r['GM']['dice']:>8.4f} {r['WM']['dice']:>8.4f}  "
          f"{r['CSF']['jaccard']:>8.4f} {r['GM']['jaccard']:>7.4f} {r['WM']['jaccard']:>7.4f}  "
          f"{r['CSF']['accuracy']:>7.4f} {r['GM']['accuracy']:>6.4f} {r['WM']['accuracy']:>6.4f}")
    print()
    print("Source: results/brainweb_regfcm_per_slice.csv")
    print("Parameters: alpha=2.5, beta=0.075, lambda_s=0.5, tol=1e-5, max_iter=1000")


if __name__ == "__main__":
    main()
