# SI-E01_geometric_separability

- V4 supplementary section: **S1**
- Paper output: Supplementary Fig. 1
- Title: Validation of CAC against geometric separability of feature subsets

## Entry points and results

**Code entry points**

- `supplementary/SI-E01_geometric_separability/geometry_analysis/geometry_cac_band.py`

**Result paths**

- `supplementary/SI-E01_geometric_separability/results/geometry_analysis/`

**final_assets registry items**

- `si-fig1`

## Notes

Geometric separability diagnostics. geometry_cac_band.py is the final-figure entry point; geo_metrics.py and the other modules perform the calculations.

## Run convention

Use a virtual environment at `.venv` in the repository root. If a script does not resolve paths itself, launch it from the repository root. All formal figures are built through `paper/final_assets/build.py <item>`; historical dated output folders are not used directly.
