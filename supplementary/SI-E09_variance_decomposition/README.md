# SI-E09_variance_decomposition

- V4 supplementary section: **S9**
- Paper output: Supplementary Fig. 15
- Title: Variance decomposition of rank-transformed accuracy

## Entry points and results

**Code entry points**

- `analysis/vardecomp.py`
- `analysis/vardecomp_rigor.py`
- `analysis/vardecomp_mech.py`

**Result paths**

- `results/vardecomp_2way.csv`
- `results/vardecomp_4way.csv`
- `results/vardecomp_mech_pairs_full.csv`

**final_assets registry items**

- `si-fig15`

## Notes

The main and mechanism variance decompositions are produced by the same rebuild aggregators; outputs stay in results.

## Run convention

Use a virtual environment at `.venv` in the repository root. If a script does not resolve paths itself, launch it from the repository root. All formal figures are built through `paper/final_assets/build.py <item>`; historical dated output folders are not used directly.
