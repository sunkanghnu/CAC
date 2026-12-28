# SI-E10_hyperparameter_guidance

- V4 supplementary section: **S10**
- Paper output: Supplementary Fig. 16
- Title: Guiding hyperparameter settings

## Entry points and results

**Code entry points**

- `supplementary/SI-E10_hyperparameter_guidance/code/`

**Result paths**

- `supplementary/SI-E10_hyperparameter_guidance/results/param_tuning_cross_k.csv`
- `supplementary/SI-E10_hyperparameter_guidance/results/cmim_bins/`
- `supplementary/SI-E10_hyperparameter_guidance/results/mrmr_alpha/`

**final_assets registry items**

- `si-fig16`

## Notes

Central mRMR alpha / CMIM bin experiments; active data were consolidated from the earlier scratch analysis.

## Run convention

Use a virtual environment at `.venv` in the repository root. If a script does not resolve paths itself, launch it from the repository root. All formal figures are built through `paper/final_assets/build.py <item>`; historical dated output folders are not used directly.
