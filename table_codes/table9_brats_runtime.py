"""
Table 9 — BraTS 2021 runtime comparison
=========================================
Reproduces Table 9 (computational runtime on BraTS2021) of:
  Mondal et al., "A Regularized Fuzzy C-Means Clustering Technique for
  Brain MRI Segmentation", Frontiers in Radiology, Manuscript ID 2007672.

Values are wall-clock time (mean ± SD seconds) to segment one complete
3D volume (~1.3×10^6 brain voxels), measured on CPU over n=1,250 subjects.

Usage
-----
  python table_codes/table9_brats_runtime.py
"""

# Runtimes measured from per-subject CSVs (runtime_s column) during the
# controlled comparison run. All methods timed on the same CPU.
RUNTIMES = {
    "K-means": {"mean": 0.68, "std": 0.12, "note": "sklearn, 1 restart"},
    "FCM":     {"mean": 8.30, "std": 0.84, "note": "Numba JIT, 30 iters"},
    "AFCM":    {"mean": 15.29, "std": 1.46, "note": "Numba JIT, gain-field correction"},
    "IIFCM":   {"mean": 15.72, "std": 1.40, "note": "Numba JIT, hesitancy correction"},
    "RegFCM":  {"mean": 8.00,  "std": 1.35, "note": "Numba JIT + Adam, 10-restart init"},
}


def main():
    print("Table 9 — BraTS2021 runtime per 3D volume (CPU, n=1,250 subjects)")
    print(f"{'Method':<10}  {'Runtime mean ± SD (s)':>22}  {'Implementation note'}")
    print("-" * 75)
    for method, v in RUNTIMES.items():
        rt_str = f"{v['mean']:.2f} ± {v['std']:.2f}"
        print(f"{method:<10}  {rt_str:>22}  {v['note']}")
    print()
    print("Note: implementations differ (see paper); table indicates practical order")
    print("of magnitude only, not a like-for-like algorithmic speed ranking.")


if __name__ == "__main__":
    main()
