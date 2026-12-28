# SI-E11_wrapper_embedded

- V4 supplementary section: **S11**
- Paper output: Supplementary Fig. 17; Supplementary Table 3
- Title: Wrapper and embedded criteria evaluation

## Entry points and results

**Code entry points**

- `supplementary/SI-E11_wrapper_embedded/wrapper_embedded_analysis/wrapper_criteria.py`
- `supplementary/SI-E11_wrapper_embedded/wrapper_embedded_analysis/embedded_criteria.py`
- `supplementary/SI-E11_wrapper_embedded/wrapper_embedded_analysis/assemble_cac.py`
- `supplementary/SI-E11_wrapper_embedded/wrapper_embedded_analysis/matrix_figure.py`

**Result paths**

- `supplementary/SI-E11_wrapper_embedded/wrapper_embedded_analysis/out/`

**final_assets registry items**

- `si-fig17, Supplementary-Table 3`

## Notes

wrapper_embedded_lib.py handles paths and cache reads; matrix_figure.py builds SI Fig. 17 and Supplementary Table 3.

## Run convention

Use a virtual environment at `.venv` in the repository root. If a script does not resolve paths itself, launch it from the repository root. All formal figures are built through `paper/final_assets/build.py <item>`; historical dated output folders are not used directly.
