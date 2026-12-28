# Null-band audit: tie and multiplicity checks for the 0.139 null band

Experiment directory: `supplementary/SI-E12_null_band_calibration/null_band_analysis/`
Output directory: `null_band_analysis/out/`

The experiment only reads `cache/` and `results/` and does not modify existing result files.

## 1. Decision rules fixed before computation

Three possible outcomes were specified in advance:
1. If the empirical per-cell null band is materially wider than 0.139 and the deviation grows monotonically with tie fraction, then 0.139 must be replaced by dataset/task-specific calibration and the text/figures updated.
2. If the empirical band is of the same order as 0.139 and the deviation does not grow with ties, keep 0.139 and add a calibration paragraph plus one SI table.
3. If the empirical band is systematically narrower than 0.139, then 0.139 is conservative; keep it and state that direction.

## 2. Design

| Item | Value | Note |
|---|---|---|
| Cells tested | 33,390 | 24 datasets x 9 k values x 5 models x criteria; clustering split into ACC/ARI/NMI targets |
| Cells matching the published grid | 32,670 | Yeast clustering ACC has no entry in the manuscript clustering table and is counted separately |
| Permutations B | 1,000 per cell | Also B=10,000 precision check on a 300-cell stratified subsample |
| Permutation seed | 20261211 | Derived per cell from `crc32(dataset\|task\|objective\|k\|model\|criterion)`; independent of experiment seed 42 |
| Statistic | Spearman rho with average ranks, identical to `compute_cac` | Ties handled as in scipy |
| Per-cell output | 95th percentile of the |rho| null distribution `c_emp`; share `level` with ||rho*|| > 0.139; permutation p-value | `level` is the realised size of the 0.139 band in that cell |
| Multiplicity | Benjamini-Hochberg within task family at alpha 0.05 and 0.01 | Compares permutation p and published p |

Permutation of objective values after rank transformation is equivalent to permuting the average-rank vector, reducing each Spearman rho to an inner product; 1,000 permutations run as one matrix multiplication. All 33,390 cells take about 35 s on 18 threads.

**Sanity check**: recomputed |rho| from cached raw vectors differs from published `cac_spearman` by at most 5.6e-16.

## 3. Results

### 3.1 Ties are substantial

| Task | Objective | Median tie fraction | Maximum | Median distinct values among 200 subsets |
|---|---|---:|---:|---:|
| Classification | Accuracy | 0.795 | 0.970 | 109 (Sonar only 22) |
| Clustering | ACC | 0.570 | 0.925 | 88 |
| Clustering | ARI | 0.140 | 0.860 | 160 |
| Clustering | NMI | 0.125 | 0.860 | 161 |
| Regression | 1-relative error | 0.000 | 0.750 | 200 |

Classification and clustering objectives are nearly discrete. For example, Sonar (n_test=125) produces only 22 distinct accuracies over 200 subsets (tie fraction 0.89). The concern that 0.139 was derived under continuous-rank assumptions is therefore real. Regression is nominally continuous, but a few Wine Quality cells reach tie fraction 0.75.

### 3.2 The 0.139 band is nevertheless calibrated

| Task | Objective | Analytic band | Median empirical band | Empirical P5-P95 | Median realised level | P90 | Maximum |
|---|---|---|---:|---|---:|---:|---:|
| Classification | ACC | 0.139 | 0.1385 | 0.1319-0.1455 | 0.050 | 0.059 | 0.079 |
| Clustering | ACC | 0.139 | 0.1384 | 0.1318-0.1454 | 0.049 | 0.059 | 0.077 |
| Clustering | ARI | 0.139 | 0.1385 | 0.1317-0.1454 | 0.050 | 0.059 | 0.081 |
| Clustering | NMI | 0.139 | 0.1386 | 0.1320-0.1452 | 0.050 | 0.058 | 0.074 |
| Regression | ACC | 0.139 | 0.1384 | 0.1317-0.1456 | 0.050 | 0.059 | 0.076 |

- Median empirical band across all task/objective groups is 0.1383-0.1386 versus analytic 0.13895 (difference 0.0004).
- The realised level of the 0.139 band has median 0.050, P90 0.059 and maximum 0.081; in 90% of cells the actual false-positive rate is at most 5.9%.
- The deviation does not depend on ties: Spearman rho between `level` and tie fraction is 0.004, and with n_test is 0.004-0.030.

### 3.3 Cell-to-cell scatter is Monte Carlo noise

On a 300-cell stratified subsample with B increased from 1,000 to 10,000, the mean critical value converges to 0.1388 in every task/objective group, the standard deviation contracts by a factor of 2.55-3.47 (close to sqrt(10) = 3.16), and realised level becomes 0.0496-0.0499. The spread of 0.132-0.157 at B=1,000 is therefore estimation noise in the 95th percentile, with per-cell precision about +/-0.004.

### 3.4 Replacing the band changes very few calls

| Task | Objective | Out-of-band calls at 0.139 | Calls with empirical band | Changed cells | Share |
|---|---:|---:|---:|---:|---:|
| Classification | ACC | 9,056 | 9,069 | 107 | 0.74% |
| Clustering | ACC | 1,228 | 1,237 | 41 | 1.19% |
| Clustering | ARI | 1,275 | 1,285 | 42 | 1.22% |
| Clustering | NMI | 1,437 | 1,453 | 40 | 1.16% |
| Regression | ACC | 5,243 | 5,251 | 44 | 0.55% |
| Total | | 18,239 | 18,295 | 274 | 0.84% |

Only 274 of 32,670 cells (0.84%) change out-of-band status; all have |rho| very close to 0.139.

### 3.5 Published p-values and permutation p-values

| alpha | Same call | Permutation only significant | Normal approximation only significant | Agreement |
|---|---:|---:|---:|---:|
| 0.05 | 32,402 | 134 | 134 | 99.18% |
| 0.01 | 32,273 | 154 | 243 | 98.78% |

At alpha 0.05 the disagreements are symmetric (134 each way, 0.8% total); at 0.01 the normal approximation is slightly liberal. Published p-values contain no material error, but permutation p-values are distribution-free and can be reported in the SI; the main text can state agreement with the normal approximation.

### 3.6 Multiplicity

| Scope | Cells | Out-of-band calls | Permutation p<0.05 | BH pass at alpha=0.05 | Retained | Removed by BH |
|---|---:|---:|---:|---:|---:|---:|
| All (published grid) | 32,670 | 18,239 | 18,253 | 16,667 | 16,667 | 1,572 (8.6%) |
| Classification | 14,400 | 9,056 | 9,054 | 8,557 | 8,557 | 499 (5.5%) |
| Regression | 7,950 | 5,243 | 5,241 | 5,049 | 5,049 | 194 (3.7%) |
| Clustering (three targets) | 10,320 | 3,940 | 3,958 | 3,061 | 3,061 | 879 (22.3%) |

All BH-passing cells are outside the band (`nonband_but_bh = 0`), so the 0.139 criterion and significance point in the same direction. Removal concentrates in clustering because many clustering cells have |rho| just above 0.139; cells share their 200 subsets and objective vectors, so independence fails and BH is conservative there.

## 4. Conclusion and actions

**Keep 0.139 unchanged.** The median empirical band is 0.1385 versus analytic 0.13895; realised level has median 0.050; deviation is uncorrelated with tie fraction (rho=0.004); cell scatter contracts under a ten-fold larger permutation budget; switching bands changes only 0.84% of calls.

Three additions were made to the manuscript/SI:
1. Add the tie and permutation calibration paragraph to Methods.
2. Add the SI table (`out/si_table_null_band.csv`) and figure (`out/perm_null_band.png`).
3. Report permutation p-values in the SI alongside `spearman_p` (agreement 99.2% at alpha=0.05).

Engineering note: in `analysis/threshold_v4.py`, `NULL = 0.139` is hard-coded; deriving it as `1.96 / np.sqrt(q - 1)` avoids silent mismatch when q changes across the 25-200 sensitivity grid.

## 5. Ready-to-use English text

### 5.1 Methods addition

Because the task objective is discrete in two of the three task families, the null distribution of a rank correlation is not exactly the no-tie normal approximation behind 1.96/sqrt(q-1). Classification accuracy takes at most n_test + 1 distinct values over the q = 200 subsets, and on the smallest test sets the 200 subsets collapse to as few as 22 distinct values (tie fraction 0.89); clustering accuracy, ARI and NMI are likewise coarse. We therefore verified the band by permutation rather than assuming it. For each of the 33,390 cells (24 datasets x 9 subset sizes x 5 models x criteria, with clustering evaluated against accuracy, ARI and NMI) the objective vector was permuted against the criterion vector 1,000 times, with a seed derived independently of the experiment seed, and rho was recomputed exactly as in the pipeline, on average ranks, so that ties are handled as in the reported CAC. The empirical 95% critical value has median 0.1385 (5th-95th percentile over cells: 0.1318-0.1455) against the analytic 0.13895, and the realised size of the analytic band has median 0.050 (90th percentile 0.059, maximum 0.081). Neither quantity depends on the tie fraction of the objective (rho_s = 0.004) or on the test-set size. On a 300-cell subsample, a ten-fold permutation budget moves the mean critical value to 0.1388 in every task and reduces its standard deviation from 0.0040 to 0.0013, identifying the residual cell-to-cell variation as Monte Carlo error rather than tie-induced structure. Substituting the per-cell empirical band for the analytic one changes 274 of 18,239 out-of-band declarations (0.8%). The band is therefore retained at 0.139 as a calibrated rather than an assumed value.

### 5.2 Multiplicity addition

Multiplicity is controlled with Benjamini-Hochberg at FDR 0.05 within each task family. Of the 18,239 out-of-band declarations, 16,667 (91.4%) also pass the permutation test after correction, and every corrected-significant cell lies outside the band, so the magnitude criterion and the significance criterion never disagree in direction. Retention is lowest for clustering (77.7% of 3,940), where out-of-band cells cluster near the band edge and where cells share their 200 subsets and therefore are not independent; the correction is conservative there. We report the band and the corrected count side by side and draw no conclusion from their difference. The permutation p-values are reported in the supplementary table alongside the analytic ones, with which they agree in 99.2% of cells at alpha = 0.05.

## 6. Deliverables and reproduction

| File | Content |
|---|---|
| `out/tie_inventory_cells.csv`, `out/tie_inventory_summary.csv` | Per-cell tie inventory (1,005 objective vectors) |
| `out/perm_null_cells.csv` | Cell-level null band, realised level, permutation p and difference from published CAC |
| `out/perm_null_summary.csv` | Summary by task x objective |
| `out/perm_precision.csv`, `out/perm_precision_summary.csv` | B=1,000 versus B=10,000 comparison (300 cells) |
| `out/fdr_*.csv` | Band validation, drivers, p-value gap, multiplicity, per-dataset and per-cell details |
| `out/si_table_null_band.csv` | SI table with English headers (6 rows, published grid) |
| `out/perm_null_band.png` | 180 mm full-width figure at 300 dpi |
| `out/objvec/*.npy` | ARI/NMI objective vectors rebuilt from `rawclust` (215 cells, aligned with ACC) |

Script order (`config.yaml` sets B, seed and alpha):

```
tie_inventory.py       # tie inventory
cluster_objectives.py  # rebuild ARI/NMI objectives from partitions
permutation_null_band.py      # per-cell permutation null band (35 s on 18 threads)
fdr_calibration.py     # validation, p-value comparison, BH
permutation_precision.py      # B precision comparison
make_figure.py              # figure
make_supplementary_table.py            # SI table
```

## 7. Consistency reminders

1. Yeast clustering has no entry in `results/clustering_metrics/all_unit.csv` (which covers only Bankruptcy, COIL20, Ionosphere, Obesity and Parkinson's across ACC/ARI/NMI). Yeast accounts for 720 of the 33,390 cells, leaving 32,670 aligned with the published grid. Confirm whether the manuscript clustering section reports five or six datasets; Table 1 and SI must agree.
2. `analysis/threshold_v4.py` uses an independent hard-coded `NULL = 0.139`; see the engineering note above.
3. ARI and NMI have lower tie fractions than accuracy (median 0.125-0.140), so discussing ties only through ACC would overstate the issue in clustering; the SI text should report all three targets separately.