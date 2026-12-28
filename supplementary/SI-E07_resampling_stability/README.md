# SI-E07_resampling_stability

- V4 supplementary section: **S7**
- Paper output: Supplementary Fig. 13
- Title: Stability under resampling

## Entry points and results

**Code entry points**

- `supplementary/SI-E07_resampling_stability/resampling_campaign/code/run_resampling_campaign.py`
- `supplementary/SI-E07_resampling_stability/resampling_campaign/code/analyze_resampling.py`
- `supplementary/SI-E07_resampling_stability/resampling_campaign/code/engine/`

**Result paths**

- `supplementary/SI-E07_resampling_stability/resampling_campaign/data/`
- `supplementary/SI-E07_resampling_stability/resampling_campaign/logs/`

**final_assets registry items**

- `si-fig13`

## Notes

Sixteen split/pool resampling replicates; the queue script points to resampling_campaign by default.

## Run convention

Use a virtual environment at `.venv` in the repository root. If a script does not resolve paths itself, launch it from the repository root. All formal figures are built through `paper/final_assets/build.py <item>`; historical dated output folders are not used directly.

## Queue entry point

`resampling_campaign/code/run_resampling_campaign.py` requires an explicit `--root`; the formal result root is `supplementary/SI-E07_resampling_stability/resampling_campaign`. Analysis reads the `data/` subdirectory of that root. Historical execution notes were archived under `_ARCHIVE_TRASH_20261223/experiment_legacy_docs/`.
