# SI-E12_null_band_calibration

- V4 supplementary section: **S12**
- Paper output: Supplementary Fig. 18; Supplementary Table 4
- Title: Calibration of the null band

## Entry points and results

**Code entry points**

- `supplementary/SI-E12_null_band_calibration/null_band_analysis/assemble_assets.py`
- `supplementary/SI-E12_null_band_calibration/null_band_analysis/null_band_lib.py`

**Result paths**

- `supplementary/SI-E12_null_band_calibration/null_band_analysis/out/`

**final_assets registry items**

- `si-fig18, Supplementary-Table 4`

## Notes

null_band_lib.py resolves the project root and cache; assemble_assets.py builds SI Fig. 18 and Supplementary Table 4.

## Run convention

Use a virtual environment at `.venv` in the repository root. If a script does not resolve paths itself, launch it from the repository root. All formal figures are built through `paper/final_assets/build.py <item>`; historical dated output folders are not used directly.
