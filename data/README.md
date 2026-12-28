# Datasets

All 24 datasets are bundled in this repository under `data/` at the paths read
by `fseval/datasets.py`, so the experiment runs from a fresh clone without
downloading data or editing paths. Only loader-ready files are tracked; archives,
PDFs, duplicate downloads and raw conversion intermediates are excluded by
`.gitignore`. `configs/data_sources.yaml` records the canonical public source
and `configs/datasets.yaml` records the path and loader for each dataset.

## Bundled files

| dataset | loader file(s) under `data/` |
| --- | --- |
| Heart Disease | `Heart Disease/processed.cleveland.data` |
| Sonar | `sonar/sonar.csv` |
| Spambase | `spambase/spambase.data` |
| Student Success | `student success/data.csv` |
| Creditcard | `creditcard/creditcard.csv` |
| Automobile | `automobile/imports-85.data` |
| Communities Crime | `communities and crime/communities.data` |
| Wine Quality | `wine quality/winequality-white.txt` |
| Water Quality | `water quality/water_dataset.mat` |
| Traffic | `traffic/traffic_dataset.mat` |
| Bankruptcy | `bankruptcy/bankruptcy.csv` |
| Obesity | `obesity/ObesityDataSet_raw_and_data_sinthetic.csv` |
| Parkinsons | `parkinsons/parkinsons.data` |
| Ionosphere | `ionosphere/ionosphere.data` |
| Yeast | `yeast/yeast.arff` |
| TOX 171 | `TOX_171/TOX_171.mat` |
| Gisette | `gisette/GISETTE/gisette_train.data`, `gisette_valid.data`, `gisette_train.labels`, `gisette/gisette_valid.labels` |
| Ovarian Cancer | `ovarian/ovarian.npz` |
| Prostate | `prostate/prostate.npz` |
| 20 Newsgroups | `newsgroups20/20news-bydate_py3.pkz`, `newsgroups20/20newsgroup_vectorized_py3.pkl` |
| COIL20 | `coil20/COIL20.mat` |
| Riboflavin | `riboflavin/riboflavin.RData` |
| Synthetic classification | `syn_cls/data.npz` |
| Synthetic regression | `syn_reg/data.npz` |

The two synthetic datasets (p = 100, n = 500, seed = 43) can also be regenerated
deterministically:

```bash
python data/prepare.py --synthetic --force
```

## Checking and refreshing

From the repository root, after installing dependencies:

```bash
python manage.py data --status                 # should report 24/24 ready
python manage.py data --dataset spambase       # re-fetch one dataset
python manage.py data --dataset ovarian yeast riboflavin
python manage.py data --all                    # re-fetch all datasets
```

Existing datasets are skipped by default; add `--force` to replace them. The
preparation script (`prepare.py`) downloads from the URLs in
`configs/data_sources.yaml` and converts them into the same loader-ready paths.
A local archive can still be unpacked explicitly:

```bash
python manage.py data --archive /path/to/archive.zip --dataset gisette
```

## Provenance and attribution

Canonical pages and direct URLs are recorded in `configs/data_sources.yaml` and
summarised in Extended Data Table 1 of the manuscript. Dataset licences and
citation requirements remain with the original providers; users should cite the
sources listed in `configs/data_sources.yaml`. Bundled data files are tracked by
Git; runtime caches and generated result tables are ignored by `.gitignore`.
