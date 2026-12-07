# table_codes — Scripts that reproduce each paper table

Each script reads from `results/` CSVs and prints the numbers reported in the
corresponding table of the paper.  No re-running of the full experiments is
needed; the CSVs already contain all per-subject and per-slice outputs.

| Script | Table | Description |
|--------|-------|-------------|
| `table1_brainweb_3pct.py` | Table 1 | BrainWeb Dice/Jaccard/SA — 3% noise + 0% INU |
| `table2_brainweb_7pct.py` | Table 2 | BrainWeb Dice/Jaccard/SA — 7% noise + 20% INU |
| `table6_brats_comparison.py` | Table 6 | BraTS2021 all-method comparison + bootstrap CI |
| `table8_brainweb_runtime.py` | Table 8 | BrainWeb runtime per slice |
| `table9_brats_runtime.py` | Table 9 | BraTS2021 runtime per 3D volume |
| `tableC1_labelfree.py` | Appendix C, Table C.1 | Label-free evaluation (FLAIR-intensity rule) |

## Quick start

```bash
# From the repo root
python table_codes/table1_brainweb_3pct.py
python table_codes/table2_brainweb_7pct.py
python table_codes/table6_brats_comparison.py
python table_codes/table8_brainweb_runtime.py
python table_codes/table9_brats_runtime.py
python table_codes/tableC1_labelfree.py   # requires results/labelfree_all_methods.csv
```

## Expected key outputs

**Table 1 (3% noise + 0% INU) — RegFCM row:**
- CSF: Dice=0.8527, Jaccard=0.7449, SA=0.9644
- GM:  Dice=0.9246, Jaccard=0.8599, SA=0.9283
- WM:  Dice=0.9568, Jaccard=0.9180, SA=0.9697

**Table 2 (7% noise + 20% INU) — RegFCM row:**
- CSF: Dice=0.8503, Jaccard=0.7413, SA=0.9633
- GM:  Dice=0.8951, Jaccard=0.8109, SA=0.8942
- WM:  Dice=0.8843, Jaccard=0.7936, SA=0.9207

**Table 6 (BraTS2021) — key values:**
- RegFCM: Dice=0.7469±0.285, Jaccard=0.6649, HD95=17.70 mm
- K-means: Dice=0.6379, wins=67.2%, p=9.4e-30, CI=[+0.090,+0.128]
- FCM:     Dice=0.6601, wins=65.3%, p=8.1e-23, CI=[+0.069,+0.106]
- IIFCM:   Dice=0.6735, wins=63.8%, p=3.7e-16, CI=[+0.055,+0.093]
- AFCM:    Dice=0.6321, wins=63.6%, p=2.4e-25, CI=[+0.095,+0.136]
