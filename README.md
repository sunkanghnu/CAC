# Feature-selection evaluation: CAC, task accuracy and RBP

Code for the manuscript Evaluating Feature-Selection Criteria by Their Concordance with Task Performance. 
Thirty supervised and unsupervised selectors are run over 24 datasets
(classification, regression, clustering) at nine subset sizes; each run yields
the criterion–accuracy correlation (CAC), downstream task accuracy (TA), the
random-baseline percentile (RBP) and inter-model agreement (Kendall W).
Every stage is cached, so a full experiment is resumable and a figure can be
rebuilt without recomputing anything.

## Repository layout

```
run.py                  four-stage experiment CLI (baseline, metrics, methods, evaluate)
gen_synthetic.py        deterministic generator for the two synthetic datasets
archive_cache.py        method-level cache archive utility
manage.py               install / test / run / data / figures wrappers
configs/                experiment, dataset, method and model registries (YAML)
fseval/                 core package
  config.py             YAML loading, relative path resolution
  datasets.py           the 24 loaders and their preprocessing
  models.py             task models (15 classifiers / regressors / clusterers)
  pipeline.py           per-dataset flow: baseline -> metrics -> methods -> evaluate
  evaluation.py         CAC / RBP / Kendall W
  stats.py              per-subset criterion statistics
  cache.py              content-addressed cache (see below)
  methods/              one file per selector, uniform interface
analysis/               main-experiment statistics and canonical table rebuilders
  rebuild.py            main single-table rebuild entry (AGGREGATORS registry)
  common.py             dataset registry view, k grids, shared helpers
  plot_style.py         journal geometry, palettes, method order
  overview.py, rbp.py, stability.py, stability_ci.py, vardecomp*.py, fsr_*.py,
  synthetic.py, separation.py, pool_perturb.py, variance_units.py
supplementary/          S1-S12 packages (SI-E01..SI-E12)
  registry.yaml         machine-readable package registry
  INDEX.md              package -> manuscript figure/table index
  README.md             supplementary experiment overview
  SI-E01..SI-E12/       package scripts, notes and output-directory skeleton
paper/final_assets/     V4 figure/table pipeline for all main / ED / SI items
  prep.py               one function per figure: results -> plot-ready CSV
  draw.py               one function per figure: plot-ready CSV -> PDF/PNG/SVG
  tables.py             one function per table: results -> CSV
  build.py              registry, single-item rebuild, --verify
  style.py, palette.py, format.csv, inventory.csv, provenance.csv
  data/, figures/, tables/   generated outputs (not tracked)
data/                   bundled datasets at loader-ready paths + preparation code
results/                result tables: per-dataset summaries and cross-dataset tables
cache/                  empty; created on the first run
tests/                  static checks and a small end-to-end run
```

Supplementary experiments S1-S12 live under `supplementary/` and are registered
in `supplementary/registry.yaml`; `supplementary/INDEX.md` maps each package to
its manuscript figure/table numbers. Final asset names follow the V4 manuscript
numbering directly, for example `si-fig6` is Supplementary Fig. 6.

## Install

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python manage.py install           # pip install -r requirements.txt
python manage.py install --optional  # torch, HSIC-Lasso, HITON-PC backends
```

`install.sh` / `install.ps1` do the same non-interactively.

## Data

All 24 datasets are redistributed under `data/` at the exact paths read by
`fseval/datasets.py`, so a fresh clone can run without downloading or editing
paths. `configs/data_sources.yaml` records the canonical public source of each
dataset and `data/README.md` gives the same list. Only loader-ready data files
are tracked: archives, PDFs, raw conversion intermediates and downloaded
duplicates are excluded. The two simulated datasets (`syn_cls`, `syn_reg`) are
shipped as `data.npz` and can also be regenerated deterministically.

```bash
python manage.py data --status                 # should report 24/24 ready
python manage.py data --synthetic              # regenerate syn_cls, syn_reg
python manage.py data --dataset spambase       # replace one dataset
python manage.py data --all                    # re-fetch everything
```

Dataset source links are listed in Extended Data Table 1 of the manuscript.
Upstream dataset licences and attribution requirements remain with their
original providers.

## Test

```bash
python manage.py test          # static: configs, registries, imports, shipped files
python manage.py test --e2e    # plus one dataset, two selectors, all four stages
```

The end-to-end run writes into a temporary directory; `results/` is untouched.
On two cores it takes about ten minutes, most of it in the criterion stage,
which fills a column for every ranking-mode selector that has a criterion.

## Run

```bash
python run.py --dataset sonar --methods variance mrmr      # one dataset
python run.py --task classification --jobs 4               # one task
python run.py --stages metrics --dataset spambase --force  # recompute a stage
python run.py                                               # everything
```

Stages are `baseline`, `metrics`, `methods`, `evaluate` (default `all`).
`--dataset` accepts several names, `--params` overrides a method's parameters
as JSON, `--force` ignores the cache, `--purge-methods` drops the caches of a
method after an implementation change. `--methods` restricts the expensive
subset selection and the TA/RBP summaries to those selectors; the CAC summary
still lists every ranking-mode method, because CAC reads the criterion columns
and the baseline accuracy alone. Omit `--methods` to rebuild everything.

Results land in `results/<dataset>/`: `summary_<dataset>_cac.csv`,
`summary_<dataset>_rbp.csv`, the long CAC / RBP tables, per-model accuracy and
the agreement statistics. Main canonical aggregators are registered in
`analysis/rebuild.py`:

```bash
python analysis/rebuild.py --list
python analysis/rebuild.py --keys overview rbp_summary stability_summary
```

## Figures and tables

```bash
python manage.py figures --list                     # every item with its layout
python manage.py figures main-fig2 si-fig13         # rebuild two items
python manage.py figures --data-only si-fig5        # refresh plot-ready CSVs
python manage.py figures --draw-only si-fig5        # redraw only
python manage.py figures --verify                   # check widths of rendered PNGs
```

`manage.py figures` delegates to `paper/final_assets/build.py`.
`prep.py` turns result tables into tidy CSVs in `paper/final_assets/data/`;
`draw.py` only reads those CSVs. Every item is one prep plus one draw function,
so a single figure can be changed and regenerated without touching the others.
Canvas widths are fixed at 180 mm (full) or 86 mm (one column) and recorded in
`paper/final_assets/format.csv`; `--verify` re-reads the rendered PNGs, so run
it after a build (a fresh clone has no rendered outputs yet) and it compares
each width with that declaration.

Special-purpose figures and tables are delegated to their canonical package
under `supplementary/`; the mapping is recorded in `paper/final_assets/build.py`
(`SPECIAL_SCRIPTS`) and `supplementary/INDEX.md`. Main Fig. 6 is produced by
`paper/final_assets/threshold_calibration.py`.

## Cache design

One directory per dataset under `cache/<dataset>/`, split by what the entry
depends on:

| sub-directory | content | key | reused by |
| --- | --- | --- | --- |
| `splits.pkl`, `subsets/` | train/test split and the q random subsets | dataset + seed + q | baseline, criteria, selection |
| `shared/`, `rawpred/`, `baseline/`, `fsacc/` | shared statistics, per-model predictions and accuracies | model config + subset hash | any method |
| `metrics/` | per-method criterion values on the subsets | method + param hash + subset hash | every k level |
| `ranking/` | full-feature ranking of a ranking-mode selector | method + param hash | every k level |
| `selection/` | selected subset of a search-mode selector | method + param hash + k | repeated runs |

The hashes are built from the input matrix, the labels, the subset indices and
the method parameters (`fseval/cache.py::compose_hash`), so a change in a
selector invalidates only its own entries. Interrupted runs resume from the last
completed cell; `--force` and `--purge-methods` are the only ways to drop an
entry on purpose.

All cache and result paths come from `configs/experiment.yaml` and are resolved
against the repository root, so the whole tree can be moved or copied. Caches
and generated result tables are not tracked by git: they are large and fully
reproducible.

## Reproducibility and experimental settings

- **Seeds.** Global seed 42 (`configs/experiment.yaml`); splits, subsets and model fits draw from it. The two synthetic datasets use seed 43.
- **Splits.** Classification and regression datasets use a 40/60 train/test split (`test_size: 0.6`, `random_state: 42`) unless marked `pre_split`, in which case the supplied split is kept. Clustering uses all samples. No cross-validation is used in the main analysis. Rows are not shuffled before the declared split, and scaling is fitted on training rows only.
- **Task models.** Five downstream models per task use the fixed settings in `configs/models.yaml`, with any per-dataset overrides in `configs/datasets.yaml`. No per-subset hyperparameter tuning is performed in the main analysis.
- **Clustering.** KMS, AGC and SPC take the dataset's `num_clusters`; SPC uses `n_neighbors: 10`; DBC is HDBSCAN, with per-dataset `min_cluster_size` and `min_samples`; BIR is BIRCH with default settings. Cluster labels are matched to ground-truth classes by optimal assignment.
- **Tuning check.** The separate downstream-model tuning robustness check uses three-fold grid search for SVM (`C`) and random forest (`max_depth`, `min_samples_leaf`) on the training side, implemented in `supplementary/SI-E05_protocol_robustness/tuned_cac.py`.
- **Release scope.** The repository tracks code, configuration, documentation, registered supplementary packages, the V4 figure/table builders, and the loader-ready dataset files under `data/`. Caches (`cache/`), generated result tables (`results/`), logs and rendered figures/tables remain excluded by `.gitignore`.

## License

Apache-2.0; see `LICENSE`. Third-party selector backends keep their own
licenses (`skfeature`, `skrebate`, `mrmr-selection`, `pyHSICLasso`,
`pyCausalFS`, `hdbscan`, `torch`).
