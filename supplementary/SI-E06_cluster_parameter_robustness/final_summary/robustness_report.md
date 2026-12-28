# Robustness of unsupervised criteria in clustering: final summary (ACC primary target)

This directory (`supplementary/SI-E06_cluster_parameter_robustness/final_summary/`) is the final reorganization of three supplementary experiments. It **does not overwrite** the main-experiment `cache` or `results`. The old `summary/` directory and old summary scripts were archived and are no longer canonical.

- Primary target: **ACC** (`cac_spearman` under `objective == ACC`); the main-experiment null band is **|CAC| < 0.139** (q = 200).
- The main scaling in E1 is **z-score** (`StandardScaler` in `fseval/datasets.py`). Pointwise checks confirmed that E1 z-score method-level Mean CAC and Mean TA match main-fig2 panel e exactly (maximum absolute difference < 1e-15).
- All figures use the manuscript final style (`paper/final_assets/style.py`): Arial, low-saturation `brbg` palette, manuscript font tokens, 300 dpi PNG + SVG, half-width 86 mm or full-width 180 mm, and light-gray null-band shading.
- The old silhouette-baseline imbalance was fixed in this version by matching the baseline to the four datasets covered by silhouette selection.

## 1. Experiment 1: feature-scaling sensitivity (method level, ACC primary target)

### 1.1 Reorganization

- Results are shown at the method level, consistent with the main text: each method is first averaged over dataset x FSR x model.
- Three scalings share one method-level panel (a): z-score (teal circles, main-text protocol), raw (ochre squares), and min-max (slate triangles). Points for the three scalings are slightly offset horizontally.
- Panel (b) shows method-level Mean TA: each method selects its top-k features, is clustered by five clustering models, and TA accuracy is averaged over dataset x first five FSR levels x model. z-score reuses the main-experiment `rbp_clustering.csv`; raw/min-max were selected and clustered on the scaled matrices (`scaling_sensitivity/full/selected_ta/`).
- Main figure: `figures/fig1_scaling_sensitivity.png/.svg`.

### 1.2 Method-level mean CAC (ACC)

| Method | z-score | raw | min-max | range |
|---|---:|---:|---:|---:|
| Variance | 0.005 | 0.042 | -0.050 | 0.091 |
| Lap Score | 0.040 | 0.016 | 0.063 | 0.046 |
| SPECtrum | 0.041 | -0.007 | 0.074 | 0.081 |
| NDFS | 0.155 | 0.014 | 0.111 | 0.140 |
| MCFS | 0.066 | -0.037 | 0.023 | 0.102 |
| RSPCA | 0.005 | -0.021 | 0.041 | 0.062 |
| Sim Entropy | -0.014 | -0.035 | -0.072 | 0.058 |
| Rep Entropy | -0.001 | 0.037 | -0.059 | 0.095 |
| Mutual Corre | -0.012 | 0.044 | 0.024 | 0.055 |
| MICI | -0.024 | -0.008 | -0.064 | 0.057 |
| MDCM | 0.001 | 0.078 | 0.001 | 0.077 |
| Linear Depend | -0.054 | 0.092 | 0.048 | 0.146 |
| MPMR | 0.003 | 0.091 | -0.002 | 0.093 |
| FS-MWK++ | -0.016 | 0.012 | -0.042 | 0.054 |
| Concrete AE | -0.006 | -0.064 | -0.026 | 0.058 |
| Inf-FS | -0.021 | 0.040 | 0.020 | 0.062 |

Conclusion: Under ACC, method-level mean CAC of the 16 unsupervised criteria changes noticeably across scalings, but not in a consistent direction. Most methods remain inside the null band; only NDFS exceeds the band under z-score (0.155), and it returns to the band under raw/min-max. Scaling can change the band status of individual cells but does not produce a consistent gain across methods.

### 1.3 Cell counts inside and outside the band (ACC)

Each scaling has 6 datasets x 5 FSR levels x 16 methods x 5 models = **2,400** cells; null band |CAC| < 0.139.

| Scaling | Valid cells | Inside band | Inside % | Outside band | Outside % | Positive outside | Negative outside | NaN (constant TA) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| z-score | 2400 | 1423 | 59.29% | 977 | 40.71% | 522 | 455 | 0 |
| raw | 2384 | 1082 | 45.39% | 1302 | 54.61% | 668 | 634 | 16 |
| min-max | 2384 | 1274 | 53.44% | 1110 | 46.56% | 584 | 526 | 16 |

The 16 undefined raw cells are Yeast, FSR tier 1, BIR (constant TA, CAC undefined); the 16 undefined min-max cells are Parkinson's, FSR tier 1, BIR. Undefined cells are counted separately and are not counted as outside the band.

**Paired band transitions** (only cells valid under both scalings, 2,384 pairs):

| Transition | Stay inside | Inside -> outside | Outside -> inside | Stay outside | Net outside change | New outside (positive / negative) |
|---|---:|---:|---:|---:|---:|---:|
| z-score -> raw | 707 | 704 | 375 | 598 | +329 | 373 / 331 |
| z-score -> min-max | 881 | 538 | 393 | 572 | +145 | 273 / 265 |

### 1.4 TA accuracy (method-level Mean TA, ACC)

Method-level values below match Fig. 2e of the main text for z-score. Equal-weight means over the 16 methods are z-score 0.6102, raw 0.6109, min-max 0.6070; differences are small and inconsistent in direction, matching the CAC conclusion. Detailed per-method values are in `exp1_method_mean_ta_acc.csv`.

## 2. Experiment 2: graph/spectral neighbourhood size k sensitivity (ACC)

Only four graph/spectral criteria are involved: Laplacian Score, SPECtrum, MCFS and NDFS. k is treated as a categorical setting (3, 5, 10, 20, 30) with equal category spacing. Main figure: `figures/fig2_graph_k_sensitivity.png/.svg`.

| Method | k=3 | k=5 | k=10 | k=20 | k=30 | range |
|---|---:|---:|---:|---:|---:|---:|
| Lap Score | 0.0435 | 0.0401 | 0.0288 | 0.0154 | 0.0028 | 0.0408 |
| SPECtrum | 0.0443 | 0.0406 | 0.0295 | 0.0155 | 0.0027 | 0.0416 |
| MCFS | 0.0478 | 0.0657 | 0.0630 | 0.0589 | 0.0538 | 0.0179 |
| NDFS | 0.1548 | 0.1548 | 0.1548 | 0.1545 | 0.1540 | 0.0008 |

Lap Score and SPECtrum decrease with increasing k; MCFS peaks near k=5 and then slowly declines; NDFS stays above the null band but is almost invariant to k. Its graph k is hard-coded to 5 in the main implementation; the near-flat curve reflects row-normalized criterion values changing only slightly with k, not the absence of a k parameter.

## 3. Experiment 3: cluster count K and clustering-model perturbations (ACC)

### 3.1 K grid: method-level K_true points and paired delta-CAC range

K grids differ by dataset: Bankruptcy 2-4, Obesity 2-6, Parkinson's 2-4, Ionosphere 2-4, COIL20 18-22. The two Experiment 3 results share one two-panel figure, `figures/fig3_k_and_model_sensitivity.png/.svg`: panel a is the method-level K summary and paired-change range; panel b is the model-perturbation dumbbell plot.

- Points show mean CAC over the five datasets at K_true (ACC target).
- Error bars show the minimum and maximum mean paired delta-CAC over the other four offsets (delta K = -2, -1, +1, +2), overlaid on the K_true mean.
- Endpoint annotations identify which delta K produces each bound.
- Paired deltas are computed within each dataset as `CAC(K) - CAC(K_true)`, then averaged by offset: delta K = -2 and -1 have n=2 (Obesity, COIL20); delta K = +1 and +2 have n=5. Datasets with K_true=2 (Bankruptcy, Parkinson's, Ionosphere) contribute only delta K = 0, +1, +2.
- Yeast is excluded from the K grid because it is multi-label and ACC-only.

Dataset-level K-grid mean CAC (TA accuracy in parentheses):

| Dataset | K-grid mean CAC (TA) | K_true |
|---|---|---:|
| Bankruptcy | K2 -0.0555 (0.7033); K3 -0.0744 (0.6344); K4 -0.0902 (0.5918) | 2 |
| Obesity | K2 0.0965 (0.4731); K3 0.0665 (0.4564); K4 0.0684 (0.4381); K5 0.0631 (0.4047); K6 0.0612 (0.3730) | 4 |
| Parkinson's | K2 0.0310 (0.6118); K3 0.1135 (0.6072); K4 -0.0616 (0.5126) | 2 |
| Ionosphere | K2 0.0579 (0.6634); K3 0.0468 (0.6095); K4 0.0313 (0.5694) | 2 |
| COIL20 | K18 0.0225 (0.6104); K19 0.0377 (0.6228); K20 0.0111 (0.6313); K21 0.0404 (0.6485); K22 0.0369 (0.6528) | 20 |

Dataset-level K-grid mean CAC all fall inside the null band (-0.0902 to 0.1135). For method-level paired ranges, 11 of 16 methods stay completely inside the band; five touch or cross it: NDFS (0.0913 to 0.2025), MCFS (0.0499 to 0.1449), Linear Depend (-0.1961 to -0.0455), FS-MWK++ (-0.1532 to 0.0187), and Inf-FS (-0.1508 to 0.0508). At K_true itself only NDFS (0.1605) lies outside the band.

### 3.2 Clustering-model perturbations

Panel b shows seven paired baseline-to-tuned conditions. Gray open circles are matched baselines on the same dataset set; dark teal filled circles are tuned conditions; segments connect each pair. The x axis spans -0.2 to 0.2, shading marks |CAC| < 0.139, dashed vertical lines mark -0.139 and +0.139, and a solid vertical line marks zero.

| Model | Perturbation | Datasets | Baseline CAC | Tuned CAC | Delta CAC | Baseline TA | Tuned TA | Delta TA |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| K-means | n_init = 50 | 5 | 0.0226 | 0.0215 | -0.0011 | 0.6096 | 0.6184 | +0.0088 |
| K-means | silhouette-selected K | 4 | 0.0254 | 0.0250 | -0.0005 | 0.6042 | 0.5881 | -0.0160 |
| Agglomerative | linkage = average | 5 | 0.0115 | 0.0613 | +0.0498 | 0.6652 | 0.5882 | -0.0770 |
| Spectral | n_neighbors = 20 | 5 | 0.0502 | 0.0415 | -0.0088 | 0.6858 | 0.6599 | -0.0259 |
| HDBSCAN | min_cluster_size and min_samples x2 | 5 | 0.0047 | 0.0024 | -0.0023 | 0.5728 | 0.5439 | -0.0289 |
| Birch | threshold = 0.2 | 5 | 0.0021 | 0.0098 | +0.0076 | 0.6789 | 0.6709 | -0.0080 |
| Birch | threshold = 0.8 | 5 | 0.0021 | 0.0039 | +0.0018 | 0.6789 | 0.6800 | +0.0010 |

Notes:
1. Silhouette-selected K covers four datasets (Bankruptcy, Obesity, Parkinson's, Ionosphere; not COIL20). The matched four-dataset baseline gives CAC 0.0254 and TA 0.6042, correcting the previous five-dataset baseline error.
2. K-means has two perturbations (`n_init=50` and silhouette-selected K); HDBSCAN has one joint condition changing `min_cluster_size` and `min_samples` together.
3. Even the largest change (Agglomerative linkage=average, about +0.050 CAC) remains well below the 0.139 boundary and lowers TA; none of the seven conditions moves unsupervised criteria outside the approximately-random band.

## 4. Output files

- Report: `final_summary/robustness_report.md`
- Figures: `figures/fig1_scaling_sensitivity.*`, `figures/fig2_graph_k_sensitivity.*`, `figures/fig3_k_and_model_sensitivity.*`
- Tables: `exp1_method_mean_cac_acc.csv`, `exp1_method_mean_ta_acc.csv`, `exp1_zero_band_summary.csv`, `exp1_zero_band_transition_summary.csv`, `exp1_zero_band_newly_out_by_method.csv`, `exp1_ta_accuracy_by_dataset.csv`, `exp1_ta_accuracy_by_cell.csv`, `exp2_method_mean_cac_acc_by_k.csv`, `exp3_k_grid_acc_by_dataset.csv`, `exp3_k_grid_acc_by_method.csv`, `exp3_k_sensitivity_method_band.csv`, `exp3_model_tuning_acc_summary.csv`
- Scripts: `scripts/reorganize_summary.py` replots the three figures from `final_summary`; `scripts/method_ta.py` computes the E1 raw/min-max method-level TA from `scaling_sensitivity/full/selected_ta/` without modifying the main experiment cache or results.