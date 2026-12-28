# SI-E02_statistical_comparison

- V4 supplementary section: **S2**
- Paper output: Supplementary Table 1
- Title: Statistical comparison of supervised and unsupervised criteria

## Entry points and results

**Code entry points**

- `supplementary/SI-E02_statistical_comparison/statistical_comparison.py`

**Result paths**

- `supplementary/SI-E02_statistical_comparison/results/s1_*.csv`

**final_assets registry items**

- `Supplementary-Table 1`

## Notes

Two-stage Friedman and Nemenyi tests. s1_ranks.csv and s1_friedman.csv are read by the figure and table builders.

## Run convention

Use a virtual environment at `.venv` in the repository root. If a script does not resolve paths itself, launch it from the repository root. All formal figures are built through `paper/final_assets/build.py <item>`; historical dated output folders are not used directly.
