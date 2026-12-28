# Supplementary experiment index (V4)

Numbered in the order of SI-V4 sections S1-S12. Each package contains code entry points, result paths and a `README.md`; the machine-readable registry is `registry.yaml`.

| ID | SI section | Topic | Paper output | Package |
|---|---|---|---|---|
| SI-E01 | S1 | Validation of CAC against geometric separability of feature subsets | Supplementary Fig. 1 | `SI-E01_geometric_separability/` |
| SI-E02 | S2 | Statistical comparison of supervised and unsupervised criteria | Supplementary Table 1 | `SI-E02_statistical_comparison/` |
| SI-E03 | S3 | Validation on simulated data | Supplementary Fig. 2 | `SI-E03_simulated_validation/` |
| SI-E04 | S4 | Stability across evaluation conditions | Supplementary Figs. 3-4; ED Fig. 4 source | `SI-E04_stability_across_conditions/` |
| SI-E05 | S5 | Robustness to the CAC evaluation protocol | Supplementary Figs. 5-9; Supplementary Table 2 | `SI-E05_protocol_robustness/` |
| SI-E06 | S6 | Sensitivity analysis of parameter settings in clustering tasks | Supplementary Figs. 10-12 | `SI-E06_cluster_parameter_robustness/` |
| SI-E07 | S7 | Stability under resampling | Supplementary Fig. 13 | `SI-E07_resampling_stability/` |
| SI-E08 | S8 | Permutation null of the method-linked share | Supplementary Fig. 14 | `SI-E08_permutation_null/` |
| SI-E09 | S9 | Variance decomposition of rank-transformed accuracy | Supplementary Fig. 15 | `SI-E09_variance_decomposition/` |
| SI-E10 | S10 | Guiding hyperparameter settings | Supplementary Fig. 16 | `SI-E10_hyperparameter_guidance/` |
| SI-E11 | S11 | Wrapper and embedded criteria evaluation | Supplementary Fig. 17; Supplementary Table 3 | `SI-E11_wrapper_embedded/` |
| SI-E12 | S12 | Calibration of the null band | Supplementary Fig. 18; Supplementary Table 4 | `SI-E12_null_band_calibration/` |

## Main-experiment code locations

- Main pipeline entry: `run.py`, `gen_synthetic.py`
- Main result rebuild: `analysis/rebuild.py` (see `AGGREGATORS`)
- Paper asset builder: `paper/final_assets/build.py` (Main Fig. 1-6, ED Fig. 1-4, SI Fig. 1-18, Supplementary Table 1-4)
- Archived tests, diagnostics and backups: `_ARCHIVE_TRASH_20261223/` (see `manifest.csv`)
