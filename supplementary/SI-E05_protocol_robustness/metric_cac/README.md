# CAC multi-metric recomputation (2026-12-06)

Task accuracy for CAC is expanded from OA alone to five targets: OA, bACC, F1, macro-F1 and AUROC, across all 11 classification datasets. **No model is refitted**: per-subset classification outputs are read from `cache/<dataset>/rawpred/*.npz`.

## Definitions

- bACC: arithmetic mean of recall over classes actually present in the test set (for binary tasks, mean recall of the two classes).
- macro-F1: arithmetic mean of F1 over classes actually present in the test set, **without support weighting**; for binary tasks, mean F1 of the two classes.
- F1: kept as a separate column; for binary tasks, positive-class F1; for multiclass tasks, identical to macro-F1.
- AUROC: defined only for binary tasks with positive-class scores; NaN otherwise.

## Pipeline and checks

1. Reconstruct `y_true/pred/score` from `rawpred` for each model, recompute OA, and compare elementwise with `baseline/<...>_<model>.npy` at 1e-12. Any mismatch aborts without writing tables.
2. Criterion columns are read from the `metrics/metric_<method>_<hash>_<task>_k<k>_q<q>_s42.npy` files actually present on disk. The parameter hash was written when the file was generated and may differ from the current configuration; each method x k has one file, so files are located with glob rather than reconstructed from the current hash.
3. CAC reuses `fseval.evaluation.compute_cac`; direction comes from `build_selectors`' `descending` flag, identical to the main pipeline.
4. Validation: OA-based CAC in this directory matches `results/<ds>/cac_classification.csv` elementwise for all 11 datasets (maximum difference 0.0).

## Relationship to the 2026-12-01 archive

In `results/supplementary_analysis/metric_cac/cac_metrics_unit.csv`, the `F1` column actually equalled macro-F1 on binary tasks (the recomputed macro-F1 matches it to 5e-7). From this run onward, positive-class F1 and macro-F1 are separate.
- bACC matches the archive to 5e-7 on 8 datasets; prostate differs by 4.6e-4; gisette has a maximum difference of 7.5e-3 (379/1350 cells, all below 0.01). The archive-generation script was not kept, so its bACC aggregation cannot be reproduced exactly; macro-F1 and OA match elementwise.
- `creditcard` archive values came from an old 3:7 split and are obsolete; this run uses the new 4:6 split.

## Files

| File | Content |
| --- | --- |
| `_unit/<ds>__unit.csv` | Per-dataset long table: dataset, method, k, q, model, metric, cac, p |
| `<ds>/cac_{oa,bacc,f1,macrof1,auroc}_classification.csv` | Per-dataset cell-level CAC long table |
| `<ds>/metric_sensitivity_summary.csv` | Per-dataset cell-level wide table with `CAC_*`, `p_*`, `diff_*` |
| `<ds>/metric_method_summary.csv` | Per-dataset method-level summary (averaged over k x model) |
| `<ds>/metric_rank_agreement.csv` | Rank correlation of OA with other targets (cell and method levels) |
| `cac_metrics_unit.csv` | Combined 11-dataset long table, 74,250 rows = 11 x 30 x 9 x 5 x 5 |
| `cac_metrics_gap.csv` | Method-level dataset, method, CAC for five targets and two gaps |
| `cac_metrics_dataset.csv` | Dataset-level means, gaps and Spearman correlations with OA |
| `metric_agreement_summary.csv` | Overall rank-correlation summary |

## Main results

Cell-level (14,850 cells) Spearman: OA-bACC 0.992, OA-macro-F1 0.992, OA-F1 0.985, OA-AUROC 0.943; method-level (330 points): 0.999, 0.999, 0.997 and 0.988, respectively.

Dataset-level OA minus macro-F1 gap: largest for `creditcard` at -0.031 (bACC -0.033); `newsgroups20` +0.015 and `student_success` +0.010; all others have |gap| <= 0.003.

Mean CAC for `creditcard` (4:6 split): OA 0.286, bACC 0.320, positive-class F1 0.321, macro-F1 0.317; the old 3:7 archive reported OA 0.296, bACC 0.335, F1 0.333.

## Reproduce

Run from the `experiment` directory:

```
.\.venv\Scripts\python.exe -X utf8 supplementary\SI-E05_protocol_robustness\metric_cac\run_macrof1_cac.py
.\.venv\Scripts\python.exe -X utf8 supplementary\SI-E05_protocol_robustness\metric_cac\check_results.py
.\.venv\Scripts\python.exe -X utf8 supplementary\SI-E05_protocol_robustness\metric_cac\aggregate.py
```