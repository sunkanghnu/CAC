# SI-E05_protocol_robustness

- V4 supplementary section: **S5**
- Paper output: Supplementary Figs. 5-9; Supplementary Table 2
- Title: Robustness to the CAC evaluation protocol

## Entry points and results

**Code entry points**

- `supplementary/SI-E05_protocol_robustness/metric_cac/`
- `supplementary/SI-E05_protocol_robustness/clustering_metrics/`
- `supplementary/SI-E05_protocol_robustness/tuned_cac.py`

**Result paths**

- `supplementary/SI-E05_protocol_robustness/results/metric_cac/`
- `supplementary/SI-E05_protocol_robustness/results/clustering_metrics/`
- `supplementary/SI-E05_protocol_robustness/results/tuned_cac/`

**final_assets registry items**

- `si-fig5, si-fig6, si-fig7, si-fig8, si-fig9, Supplementary-Table 2`

## Notes

Covers Spearman/Kendall, q, bACC/macro-F1, clustering ACC/ARI/NMI and downstream tuning; metric_cac and cluster_metrics are independent code/result pairs.

## Run convention

Use a virtual environment at `.venv` in the repository root. If a script does not resolve paths itself, launch it from the repository root. All formal figures are built through `paper/final_assets/build.py <item>`; historical dated output folders are not used directly.
