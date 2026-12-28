# SI-E06_cluster_parameter_robustness

- V4 supplementary section: **S6**
- Paper output: Supplementary Figs. 10-12
- Title: Sensitivity analysis of parameter settings in clustering tasks

## Entry points and results

**Code entry points**

- `supplementary/SI-E06_cluster_parameter_robustness/scripts/scaling_sensitivity.py`
- `supplementary/SI-E06_cluster_parameter_robustness/scripts/graph_k_sensitivity.py`
- `supplementary/SI-E06_cluster_parameter_robustness/scripts/cluster_k_and_model_sensitivity.py`
- `supplementary/SI-E06_cluster_parameter_robustness/scripts/reorganize_summary.py`
- `supplementary/SI-E06_cluster_parameter_robustness/export_final_assets.py`

**Result paths**

- `supplementary/SI-E06_cluster_parameter_robustness/final_summary/`

**final_assets registry items**

- `si-fig10, si-fig11, si-fig12`

## Notes

Former SI-E04 package, renamed SI-E06; the three figures are exported from final_summary/figures to final_assets/figures.

## Run convention

Use a virtual environment at `.venv` in the repository root. If a script does not resolve paths itself, launch it from the repository root. All formal figures are built through `paper/final_assets/build.py <item>`; historical dated output folders are not used directly.

## Reproduce the three SI figures

```powershell
cd experiment
& '.\.venv\Scripts\python.exe' -X utf8 .\supplementary\SI-E06_cluster_parameter_robustness\scripts\reorganize_summary.py
& '.\.venv\Scripts\python.exe' -X utf8 .\supplementary\SI-E06_cluster_parameter_robustness\export_final_assets.py
```

Formal outputs: `final_summary/figures/fig1_scaling_sensitivity.*`, `fig2_graph_k_sensitivity.*`, `fig3_k_and_model_sensitivity.*`, exported to `final_assets/figures/si-fig10..12.*` (paper Supplementary Figs. 10-12).
