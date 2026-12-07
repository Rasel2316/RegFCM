"""
Table 2 — BrainWeb performance (7% noise + 20% INU)
=====================================================
Reproduces Table 2 of:
  Mondal et al., "A Regularized Fuzzy C-Means Clustering Technique for
  Brain MRI Segmentation", Frontiers in Radiology, Manuscript ID 2007672.

Reads the per-slice result CSV already in results/ and prints the
mean Dice, Jaccard, and Segmentation Accuracy (SA) for each tissue
(CSF, GM, WM) under the 7% noise + 20% INU BrainWeb condition.

The RegFCM values are computed from the GitHub CSV; baseline values
(FCM, AFCM, IIFCM, GT2FCM, AWSFCM) are reproduced from Mishro et al. (2020).

Usage
-----
  python table_codes/table2_brainweb_7pct.py
"""

import pandas as pd
from pathlib import Path

RESULTS_CSV = Path(__file__).resolve().parent.parent / "results" / "brainweb_regfcm_per_slice.csv"
CONDITION   = "7% noise + 20% INU"

# Baseline values reproduced from Mishro et al. (2020), Table VI
BASELINES = {
    "FCM":    {"CSF": (0.6124, 0.4428, 0.7658), "GM": (0.7854, 0.7024, 0.7165), "WM": (0.7748, 0.7085, 0.7629)},
    "AFCM":   {"CSF": (0.6261, 0.4568, 0.7712), "GM": (0.7812, 0.7082, 0.7122), "WM": (0.7758, 0.7112, 0.7645)},
    "IIFCM":  {"CSF": (0.6258, 0.4681, 0.7649), "GM": (0.7856, 0.7124, 0.7185), "WM": (0.7806, 0.7184, 0.7718)},
    "GT2FCM": {"CSF": (0.6475, 0.4717, 0.7787), "GM": (0.7921, 0.7142, 0.7256), "WM": (0.8061, 0.7175, 0.7810)},
    "AWSFCM": {"CSF": (0.6584, 0.4857, 0.7849), "GM": (0.8099, 0.7264, 0.7364), "WM": (0.8134, 0.7214, 0.7829)},
}


def main():
    df = pd.read_csv(RESULTS_CSV)
    sub = df[df["condition"] == CONDITION]
    regfcm = sub.groupby("tissue")[["dice", "jaccard", "accuracy"]].mean()

    print(f"Table 2  —  BrainWeb {CONDITION}")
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
