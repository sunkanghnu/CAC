# Supplementary experiments

This tree contains the supplementary experiments for the V4 manuscript. Package and section numbering follows supplementary sections S1-S12 in `SI-V4.docx`; final figure filenames use the paper figure number directly, for example `si-fig6` is Supplementary Fig. 6.

- Each `SI-EXX_*` package has a `README.md` describing its code entry points, result paths and paper outputs.
- `registry.yaml` is the machine-readable registry; `INDEX.md` is a quick index; `asset_inventory.csv` lists packages and assets.
- Final figures are built through `paper/final_assets/build.py`. Items `si-fig1`, `si-fig8`, `si-fig10..12`, `si-fig17` and `si-fig18` are generated or exported by the corresponding supplementary packages; the remaining figures read main-experiment results in `results`.
- The former package name `SI-E04_cluster_parameter_robustness` was migrated to `SI-E06_cluster_parameter_robustness` and is no longer used.
