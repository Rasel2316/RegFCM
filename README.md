# RegFCM — A Regularized Fuzzy C-Means Clustering Technique for Brain MRI Segmentation

RegFCM modifies the standard Fuzzy C-Means (FCM) objective with a distance-adaptive penalty term β/(1 + α‖x − μ‖²), which reshapes the membership-weighted centroid update in a distance-dependent way. A Gaussian spatial smoothing step enforces neighbourhood consistency, and centroids are updated with Adam gradient descent. RegFCM is evaluated on the BrainWeb simulated phantom for tissue segmentation (CSF, GM, WM) and on the BraTS 2021 dataset for whole-tumour segmentation across 1,251 subjects.

Associated paper:

- Rasel Mondal, Abhirup Banerjee, and Tanmay Basu, "A Regularized Fuzzy C-Means Clustering Technique for Brain MRI Segmentation", *Frontiers in Radiology* (under review).

---

## Prerequisites

[Python 3.8](https://www.python.org/) or later, [NumPy](https://numpy.org/), [SciPy](https://scipy.org/), [scikit-image](https://scikit-image.org/), [scikit-learn](https://scikit-learn.org/), [NiBabel](https://nipy.org/nibabel/), [Numba](https://numba.pydata.org/), [tqdm](https://tqdm.github.io/), [pandas](https://pandas.pydata.org/), [MedPy](https://loli.github.io/medpy/).

```bash
pip install -r requirements.txt
```

---

## Description of files

**regfcm.py:** The core RegFCM class, including the distance-adaptive membership update (Numba JIT), Adam-based centroid update, and Gaussian spatial smoothing. This single file encapsulates the complete proposed algorithm.

**run_brainweb.py:** End-to-end BrainWeb experiment. Loads T1 NIfTI files, segments 51 axial slices per subject into CSF/GM/WM, and writes per-slice Dice, Jaccard and SA to a CSV file. The parameters are α = 2.5, β = 0.075, λs = 0.5, ε = 10⁻⁵, with a maximum of 1000 iterations.

**run_brats2021.py:** End-to-end BraTS2021 experiment. Loads T2 and FLAIR volumes for all 1,251 subjects, runs RegFCM with k = 5 clusters and ten k-means restarts, and writes per-subject Dice, Jaccard and HD95 to a CSV file. The parameters are α = 1.0, β = 0.1, λs = 0.05, with a fixed 30-iteration cap.

**eval/bootstrap_ci.py:** Reproduces all 95% bootstrap confidence intervals in Table 6 (10,000 resamples, seed = 42).

**eval/labelfree_evaluation.py:** Reproduces Appendix C (Table C.1) using the FLAIR-intensity-based cluster-selection rule for all five methods.

**table_codes/:** Contains one script per manuscript table that reads the result CSV files and prints the exact reported values (table1_brainweb_3pct.py, table6_brats_comparison.py, etc.).

---

## How to run?

### Step 1 — Download the data

**For BrainWeb experiment:**

1. Go to https://brainweb.bic.mni.mcgill.ca/brainweb/
2. Click **Normal brain** → download the following T1-weighted volumes in NIfTI format:
   - 1 mm isotropic, 3% noise, 0% INU
   - 1 mm isotropic, 7% noise, 20% INU
3. Download the fuzzy tissue maps (CSF, GM, WM) as ground truth — these are `.rawb.gz` files available on the same page
4. Place them in two separate folders, for example:
   ```
   /data/BrainWeb/NIfTI/          ← T1 NIfTI files go here
   /data/BrainWeb/GroundTruth/    ← .rawb.gz tissue map files go here
   ```

**For BraTS 2021 experiment:**

1. Create a free account at https://www.synapse.org
2. Go to https://www.synapse.org/Synapse:syn27046444 and request access
3. Download the **BraTS2021 Training Set** (1,251 subject folders)
4. Each subject folder contains four MRI files — only T2 and FLAIR are used:
   ```
   /data/BraTS2021_TrainingSet/
       BraTS2021_00000/
           BraTS2021_00000_t2.nii.gz       ← used
           BraTS2021_00000_flair.nii.gz    ← used
           BraTS2021_00000_seg.nii.gz      ← used for evaluation only
           BraTS2021_00000_t1.nii.gz       ← not used
           BraTS2021_00000_t1ce.nii.gz     ← not used
       BraTS2021_00002/
           ...
   ```

---

### Step 2 — Run the experiment

**BrainWeb** (reproduces Table 1 and Table 2 of the paper):

```bash
python run_brainweb.py \
    --data_dir /data/BrainWeb/NIfTI/ \
    --gt_dir   /data/BrainWeb/GroundTruth/ \
    --out_csv  results_brainweb.csv
```

**BraTS 2021** (reproduces the RegFCM row of Table 6):

```bash
python run_brats2021.py \
    --data_dir /data/BraTS2021_TrainingSet/ \
    --out_csv  results_brats2021.csv
```

For a quick test on a small subset, add `--n_subjects 10`.

---

### Step 3 — Change the parameters (optional)

All key parameters can be changed from the command line without editing any code.

**BrainWeb parameters:**

| Argument | Paper value | What it controls |
|----------|-------------|-----------------|
| `--alpha` | 2.5 | Penalty sensitivity — larger values confine the penalty closer to each centroid |
| `--beta` | 0.075 | Penalty magnitude at zero distance |
| `--lambda_s` | 0.5 | Gaussian spatial smoothing strength |
| `--tol` | 1e-5 | Convergence threshold — stop when ‖Δμ‖² falls below this |
| `--max_iter` | 1000 | Maximum number of iterations |

Example — increase spatial smoothing:

```bash
python run_brainweb.py \
    --data_dir /data/BrainWeb/NIfTI/ \
    --gt_dir   /data/BrainWeb/GroundTruth/ \
    --alpha 2.5 --beta 0.075 --lambda_s 1.0
```

**BraTS 2021 parameters:**

| Argument | Paper value | What it controls |
|----------|-------------|-----------------|
| `--alpha` | 1.0 | Penalty sensitivity |
| `--beta` | 0.1 | Penalty magnitude |
| `--lambda_s` | 0.05 | Spatial smoothing strength |
| `--max_iter` | 30 | Fixed iteration cap |
| `--n_subjects` | 1251 | Number of subjects to process |

Example — run with stronger penalty:

```bash
python run_brats2021.py \
    --data_dir /data/BraTS2021_TrainingSet/ \
    --alpha 1.5 --beta 0.15 --lambda_s 0.05
```

---

### Verifying results without re-running

Pre-computed per-subject result CSVs for all five methods are included in `results/`. Any value in the paper can be verified instantly:

```python
import pandas as pd

df = pd.read_csv('results/brats2021_regfcm_per_subject.csv')
df = df[~df['Dice'].isin(['ERROR', 'AVERAGE', 'STD_DEV'])]
df['Dice'] = df['Dice'].astype(float)
print(df['Dice'].mean())    # → 0.7469
print(df['Dice'].median())  # → 0.8495
```

---

## Contact

For any queries, comments or suggestions please contact Rasel Mondal or Tanmay Basu (tanmay.basu87 at gmail dot com).

---

## Citation

The paper is currently under review. Citation details will be added upon publication.
