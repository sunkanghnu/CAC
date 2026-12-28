# Clustering multi-metric CAC (2026-12-06)

Purpose: extend the CAC target in clustering tasks from a single clustering accuracy to three targets, **ACC / ARI / NMI**, and save each clustering partition so that any later metric can be computed without refitting the clustering models.

## Why the clustering runs were repeated

The existing cache stores only accuracy on each random subset (`cache/<ds>/baseline/*.npy`) and does not store partition labels, so ARI and NMI cannot be recovered from the old cache. Each random subset is therefore clustered once more and the `labels` are written to a new directory without overwriting any existing cache.

Scale: random-subset baseline only (not the full 30-criteria x 200-subset grid).
6 datasets x 9 k values x 5 clustering models x 200 subsets is about 54,000 fits, roughly 1/80 of the full grid.

## Three groups of files

1. `dump_partitions.py` refits random subsets, writes partitions and verifies them:
   ```
   cache/<dataset>/rawclust/<task>_k<k>_q<q>_s<seed>_<mh>_<model>.npz
       labels (q, n) int16     one row per subset, values include -1 (DBSCAN noise)
       acc    (q,)  float64    clustering accuracy recomputed from labels
   cache/<dataset>/rawclust/_meta.npz       y, multi (one file per dataset)
   ```
   Strong pre-write check: recomputed `acc` must match `baseline/*.npy` elementwise to 1e-12. Any mismatch raises an error and writes nothing, preventing stale cache values from entering CAC.

2. `compute_cac.py` reads partitions and criterion scores and computes ACC / ARI / NMI CAC:
   ```
   results/clustering_metrics/<dataset>/cac_{acc,ari,nmi}_clustering.csv
   results/clustering_metrics/<dataset>/metric_{sensitivity_summary,method_summary,rank_agreement}.csv
   results/clustering_metrics/_unit/<dataset>__unit.csv
   ```

3. `check.py` / `aggregate.py` verify and aggregate results:
   ```
   check_summary.csv                 maximum ACC difference from published CAC per dataset
   all_unit.csv                      complete unit-level table
   metric_means_by_{dataset,method,k}.csv
   friedman_clustering_metrics.csv   Friedman test of 16 criteria per dataset and target
   ```

## Acceptance criteria

- **ACC reproduction**: `cac_acc_clustering.csv` matches `results/<ds>/cac_clustering.csv` cell by cell to 1e-12. This requires identical partitions, recomputation paths, and model parameters.
- ARI/NMI share the same `(k, method, model)` grid as ACC, with no NaN and values in [-1, 1].
- `yeast` has multi-label targets (2417 x 14). ARI/NMI assume a single partition per sample, so this dataset reports ACC only; this needs to be stated in the main text and supplementary information.

## Run order

```powershell
cd experiment
$env:PYTHONIOENCODING='utf-8'
# Smoke test: parkinsons, k=3 only, 5 processes
& '.\.venv\Scripts\python.exe' -X utf8 .\supplementary\SI-E05_protocol_robustness\clustering_metrics\dump_partitions.py --datasets parkinsons --ks 3 --jobs 5
& '.\.venv\Scripts\python.exe' -X utf8 .\supplementary\SI-E05_protocol_robustness\clustering_metrics\compute_cac.py --datasets parkinsons --ks 3
# Full run
& '.\.venv\Scripts\python.exe' -X utf8 .\supplementary\SI-E05_protocol_robustness\clustering_metrics\dump_partitions.py --jobs 18
& '.\.venv\Scripts\python.exe' -X utf8 .\supplementary\SI-E05_protocol_robustness\clustering_metrics\compute_cac.py
& '.\.venv\Scripts\python.exe' -X utf8 .\supplementary\SI-E05_protocol_robustness\clustering_metrics\check.py
& '.\.venv\Scripts\python.exe' -X utf8 .\supplementary\SI-E05_protocol_robustness\clustering_metrics\aggregate.py
```

`dump_partitions.py` supports resuming: verified existing units are skipped. `--verify-only` only verifies and does not recompute.

**Block parallelism**: units (k x model x 200 subsets) are split into blocks of `--block` (default 25) before dispatch. Clustering cost varies strongly with k and sample size: on `bankruptcy`, one SPC fit at k=84 takes about 49 s, so 200 fits take about 2.7 h; without blocks one core would be pinned while the rest idle. With blocks each block takes about 20 min and 18 processes can stay busy.

## Notes

- NMI uses the sklearn default `average_method="arithmetic"`; geometric averaging is slightly lower overall but does not change the ordering.
- ARI/NMI are **external** clustering metrics and still require true labels. They are not strictly unsupervised objectives; the main text should say that conclusions are unchanged under external clustering targets, not that criteria were evaluated by unsupervised objectives. Internal metrics such as silhouette are not included because their construct differs and they would need to be recomputed inside each subset's feature subspace.
- The 0.139 null band is derived for continuous ranks at q=200; ARI/NMI are discrete with many ties, so Spearman's null distribution differs. The 0.139 threshold should not be applied directly to ARI/NMI without recalibrating the null band under the tie structure (for example with a permutation null in the SI).