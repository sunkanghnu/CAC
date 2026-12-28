"""Unified data-loading interface.

Each dataset names a loader (a same-named function here) in configs/datasets.yaml;
loaders mirror the original scripts loading/preprocessing (incl. historical
header behavior) for reproducibility. Returns a unified Dataset.

Convention:
    X      -- raw features as loaded (no dataset-level standardization)
    X_org  -- the same raw features, retained for methods that require original scale
    y      -- labels; multi-label matrix for multi_label datasets (e.g. Yeast)

Preprocessing is deliberately not performed here.  The train/test split is made
on the raw matrix; the pipeline keeps a fixed global StandardScaler view for the
model side and exposes raw side-specific matrices to feature-selection methods
that declare raw input.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.io import arff, loadmat
from sklearn.preprocessing import StandardScaler, LabelEncoder


class Dataset:
    """Unified dataset container."""

    def __init__(self, name, display, task, file,
                 X=None, y=None, X_org=None,
                 pre_split=False,
                 X_train=None, y_train=None, X_test=None, y_test=None,
                 X_org_train=None, X_org_test=None,
                 multi_label=False, multi_lbl_true=None,
                 num_clusters=None, standardize=True):
        self.name = name
        self.display = display
        self.task = task
        self.file = file
        self.X = X
        self.y = y
        self.X_org = X_org
        self.pre_split = pre_split
        self.X_train, self.y_train = X_train, y_train
        self.X_test, self.y_test = X_test, y_test
        self.X_org_train, self.X_org_test = X_org_train, X_org_test
        self.multi_label = multi_label
        self.multi_lbl_true = multi_lbl_true
        self.num_clusters = num_clusters
        self.standardize = standardize

    @property
    def n_features(self):
        m = self.X if self.X is not None else self.X_train
        return m.shape[1]

    def __repr__(self):
        return (f"Dataset({self.name}, task={self.task}, "
                f"shape={self.X.shape if self.X is not None else (self.X_train.shape, self.X_test.shape)})")


# ----------------------------------------------------------------------
# Classification datasets (match classification_*.py load_* behavior)
# ----------------------------------------------------------------------
def heartdisease(file):
    columns = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
               'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target']
    df = pd.read_csv(file, names=columns, na_values='?')
    df['target'] = df['target'].apply(lambda x: 1 if x > 0 else 0)
    df.replace('?', np.nan, inplace=True)
    df = df.dropna(axis=0)
    X = df.drop('target', axis=1).values
    y = df['target'].values
    return Dataset("heart_disease", "Heart Disease", "classification", file,
                   X=X, y=y, X_org=X)


def sonar(file):
    # sonar.csv is headerless: the first line is the first sample (UCI MLR #151).
    df = pd.read_csv(file, header=None)
    le = LabelEncoder()
    y = le.fit_transform(df.iloc[:, -1])
    X = df.iloc[:, :-1].values.astype(float)
    return Dataset("sonar", "Sonar", "classification", file,
                   X=X, y=y, X_org=X)


def spambase(file):
    # spambase.data is headerless: the first line is the first sample (UCI MLR #94).
    df = pd.read_csv(file, header=None, na_values='?')
    df.replace('?', np.nan, inplace=True)
    df = df.dropna(axis=0)
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values
    return Dataset("spambase", "Spambase", "classification", file,
                   X=X, y=y, X_org=X)


def studentsuccess(file):
    df = pd.read_csv(file, sep=';')
    df.replace('?', np.nan, inplace=True)
    df = df.dropna(axis=0)
    X = df.iloc[:, :-1].values.astype(float)
    le = LabelEncoder()
    y = le.fit_transform(df['Target'])
    return Dataset("student_success", "Student Success", "classification", file,
                   X=X, y=y, X_org=X)


def creditcard(file):
    df = pd.read_csv(file)
    df.replace('?', np.nan, inplace=True)
    df = df.dropna(axis=0)
    X = df.iloc[:, :-1].values.astype(int)
    y = df['default payment next month'].values
    return Dataset("creditcard", "Creditcard", "classification", file,
                   X=X, y=y, X_org=X)


# ----------------------------------------------------------------------
# Regression datasets
# ----------------------------------------------------------------------
def automobile(file):
    df = pd.read_csv(file, sep=',', header=None)
    df.replace('?', np.nan, inplace=True)
    df = df.dropna(axis=0)
    str_cols = df.iloc[:, [2, 3, 4, 5, 6, 7, 8, 14, 15, 17]]
    le = LabelEncoder()
    for col in str_cols:
        df[col] = le.fit_transform(df[col])
    df = df.loc[:, df.nunique() > 1]            # drop columns with a single value
    X = df.iloc[:, :-1].values.astype(float)
    y = df.iloc[:, -1].values.astype(float)
    return Dataset("automobile", "Automobile", "regression", file,
                   X=X, y=y, X_org=X)


def communities(file):
    # local communities data is tab-separated, headerless; try comma first, then auto-detect delimiter on failure/single column
    try:
        df = pd.read_csv(file, header=None, index_col=None, na_values=["?"])
        if df.shape[1] <= 1:
            raise ValueError("single column, need delimiter detection")
    except Exception:
        df = pd.read_csv(file, header=None, index_col=None, na_values=["?"],
                         sep=None, engine="python")
    missing_threshold = 0.3
    df = df.loc[:, df.isnull().mean(axis=0) < missing_threshold]
    # string columns (state/county/community names) -> NaN; drop all-NaN columns,
    # then fill with numeric-column medians (pandas 3.0 df.median() errors on object cols).
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.loc[:, df.notna().any(axis=0)]
    df.fillna(df.median(), inplace=True)
    X = df.iloc[:, :-1].values.astype(float)
    y = df.iloc[:, -1].values.astype(float)
    return Dataset("communities_crime", "Communities Crime", "regression", file,
                   X=X, y=y, X_org=X)


def winequality(file):
    df = pd.read_csv(file, sep=';')
    X = df.iloc[:, :-1].values.astype(float)
    y = df['quality'].values.astype(float)
    return Dataset("wine_quality", "Wine Quality", "regression", file,
                   X=X, y=y, X_org=X)


def waterquality(file):
    data = loadmat(file, squeeze_me=True)
    X_tr_full = data["X_tr"]
    X_te_full = data["X_te"]
    y_tr_full = data["Y_tr"]
    y_te_full = data["Y_te"]
    n_samples, n_features, location_id = 423, 11, 5
    X_train = np.zeros((n_samples, n_features))
    X_test = np.zeros((282, n_features))
    y_train = y_tr_full[location_id]
    y_test = y_te_full[location_id]
    for i in range(n_samples):
        X_train[i, :] = X_tr_full[i][location_id, :]
    for i in range(282):
        X_test[i, :] = X_te_full[i][location_id, :]
    # 2026-11-25: same protocol as every other dataset -- the scaler is fitted on
    # the TRAINING rows only and applied to both sides (was: not standardized).
    X_train_s, X_test_s, _ = _scale_split(X_train, X_test)
    return Dataset("water_quality", "Water Quality", "regression", file,
                   pre_split=True,
                   X_train=X_train_s, y_train=y_train, X_test=X_test_s, y_test=y_test,
                   X_org_train=X_train, X_org_test=X_test)


def traffic(file):
    data = loadmat(file, squeeze_me=True)
    X_tr_full = data["tra_X_tr"]
    X_te_full = data["tra_X_te"]
    y_tr_full = data["tra_Y_tr"]
    y_te_full = data["tra_Y_te"]
    n_samples, n_features, n_tests, location_id = 1261, 48, 840, 7
    X_train = np.zeros((n_samples, n_features))
    X_test = np.zeros((n_tests, n_features))
    y_train = y_tr_full[location_id]
    y_test = y_te_full[location_id]
    for i in range(n_samples):
        X_train[i, :] = X_tr_full[i].todense()[location_id, :]
    for i in range(n_tests):
        X_test[i, :] = X_te_full[i].todense()[location_id, :]
    df_xtr = pd.DataFrame(X_train)
    df_xtr = df_xtr.loc[:, df_xtr.nunique() > 1]
    df_xte = pd.DataFrame(X_test)
    df_xte = df_xte.loc[:, df_xte.nunique() > 1]
    X_train = df_xtr.values.astype(float)
    X_test = df_xte.values.astype(float)
    # 2026-11-25: same protocol as every other dataset -- the scaler is fitted on
    # the TRAINING rows only and applied to both sides (was: not standardized).
    X_train_s, X_test_s, _ = _scale_split(X_train, X_test)
    return Dataset("traffic", "Traffic", "regression", file,
                   pre_split=True,
                   X_train=X_train_s, y_train=y_train, X_test=X_test_s, y_test=y_test,
                   X_org_train=X_train, X_org_test=X_test)


# ----------------------------------------------------------------------
# Clustering datasets
# ----------------------------------------------------------------------
def bankruptcy(file):
    df = pd.read_csv(file)
    X = df.iloc[:, 1:].values.astype(float)
    y = df.iloc[:, 0].values.astype(int)
    return Dataset("bankruptcy", "Bankruptcy", "clustering", file,
                   X=X, y=y, X_org=X)


def obesity(file):
    df = pd.read_csv(file)
    X = df.iloc[:, :-1].values.astype(float)
    y = df.iloc[:, -1].values.astype(int)
    return Dataset("obesity", "Obesity", "clustering", file,
                   X=X, y=y, X_org=X)


def parkinsons(file):
    # local parkinsons.data is tab-separated with a header (incl. 'status'; first 'name' col as index);
    # try comma first, then auto-detect the delimiter on failure/single column.
    try:
        df = pd.read_csv(file, index_col=0, header=0)
        if df.shape[1] <= 1:  # index_col=0 may consume the only column, leaving 0 columns
            raise ValueError("single column, need delimiter detection")
    except Exception:
        df = pd.read_csv(file, index_col=0, header=0, sep=None, engine="python")
    X = df.iloc[:, :-1].values.astype(float)
    y = df['status'].values.astype(int)
    return Dataset("parkinsons", "Parkinsons", "clustering", file,
                   X=X, y=y, X_org=X)


def ionosphere(file):
    # ionosphere.data is headerless tab-separated: the first line is the first sample (UCI MLR #52).
    # try comma first, then auto-detect delimiter on failure
    try:
        df = pd.read_csv(file, header=None)
        if df.shape[1] == 1:
            raise ValueError("single column, need delimiter detection")
    except Exception:
        df = pd.read_csv(file, header=None, sep=None, engine="python")
    X = df.iloc[:, :-1].values.astype(float)
    y_raw = df.iloc[:, -1]
    if y_raw.dtype.kind in "OUS":  # original UCI labels are g/b chars; map to 0/1
        codes, _ = pd.factorize(y_raw)
        y = codes.astype(int)
    else:
        y = y_raw.values.astype(int)
    return Dataset("ionosphere", "Ionosphere", "clustering", file,
                   X=X, y=y, X_org=X)


def yeast(file):
    data, meta = arff.loadarff(file)
    df = pd.DataFrame(data)
    features = df.iloc[:, :-14]
    labels = df.iloc[:, -14:].map(lambda x: 1 if x == b'1' else 0)  # pandas>=3.0: applymap removed, use map
    features = features.fillna(features.mean())
    X = features.values.astype(float)
    multilabels = df.iloc[:, -14:].values.astype(int)
    y_true = np.argmax(multilabels, axis=1)
    return Dataset("yeast", "Yeast", "clustering", file,
                   X=X, y=y_true, X_org=features.values.astype(float),
                   multi_label=True, multi_lbl_true=multilabels)


# ----------------------------------------------------------------------
# Added high-dimensional/synthetic datasets (reviewer additions).
# NIPS2003 (Arcene/Gisette/Dorothea) official test labels are unpublished;
# use train for training and valid for testing (see README).
# ----------------------------------------------------------------------
def _nips_labels_to_01(raw):
    """Map NIPS2003 labels +1/-1 -> 0/1."""
    return (np.asarray(raw, dtype=float) > 0).astype(int)


def smk_can_187(file):
    data = loadmat(file)
    X = data["X"].astype(float)
    Y = data["Y"].ravel().astype(int)
    y = (Y - 1).astype(int)                       # {1,2} -> {0,1}
    return Dataset("smk_can_187", "SMK CAN 187", "classification", file,
                   X=X, y=y, X_org=X)


def gli_85(file):
    """GLI-85: 85 glioma samples, 22,283 genes; MAT v7.3 stores p x n."""
    import h5py
    with h5py.File(file, "r") as h:
        X = np.asarray(h["data"][()], dtype=float).T
        Y = np.asarray(h["labels"][()]).ravel()
    y = (Y - 1).astype(int)                       # {1,2} -> {0,1}
    return Dataset("gli_85", "GLI 85", "classification", file,
                   X=X, y=y, X_org=X)


def tox_171(file):
    """TOX-171: 171 toxicogenomics samples, 5,748 genes, four classes."""
    data = loadmat(file)
    X = np.asarray(data["X"], dtype=float)
    Y = np.asarray(data["Y"]).ravel().astype(int)
    y = (Y - 1).astype(int)                       # {1..4} -> {0..3}
    return Dataset("tox_171", "TOX 171", "classification", file,
                   X=X, y=y, X_org=X)


def _scale_split(X_train, X_test):
    """Fit scaler on train; return (X_train_s, X_test_s, scaler)."""
    sc = StandardScaler().fit(X_train)
    return sc.transform(X_train), sc.transform(X_test), sc


def arcene(file):
    base = file                                      # points to the data/arcene directory
    X_tr = np.loadtxt(os.path.join(base, "ARCENE", "arcene_train.data"))
    X_te = np.loadtxt(os.path.join(base, "ARCENE", "arcene_valid.data"))
    y_tr = _nips_labels_to_01(np.loadtxt(os.path.join(base, "ARCENE", "arcene_train.labels")))
    y_te = _nips_labels_to_01(np.loadtxt(os.path.join(base, "arcene_valid.labels")))
    X_tr_s, X_te_s, _ = _scale_split(X_tr, X_te)
    return Dataset("arcene", "Arcene", "classification", file, pre_split=True,
                   X_train=X_tr_s, y_train=y_tr, X_test=X_te_s, y_test=y_te,
                   X_org_train=X_tr, X_org_test=X_te)


def gisette(file):
    base = file
    X_tr = np.loadtxt(os.path.join(base, "GISETTE", "gisette_train.data"))
    X_va = np.loadtxt(os.path.join(base, "GISETTE", "gisette_valid.data"))
    y_tr = _nips_labels_to_01(np.loadtxt(os.path.join(base, "GISETTE", "gisette_train.labels")))
    y_va = _nips_labels_to_01(np.loadtxt(os.path.join(base, "gisette_valid.labels")))
    # size control: sample 1500 train with fixed seed (orig 6000), full 1000 valid as test
    rng = np.random.default_rng(42)
    tr_idx = rng.choice(X_tr.shape[0], 1500, replace=False)
    X_tr, y_tr = X_tr[tr_idx], y_tr[tr_idx]
    X_tr_s, X_te_s, _ = _scale_split(X_tr, X_va)
    return Dataset("gisette", "Gisette", "classification", file, pre_split=True,
                   X_train=X_tr_s, y_train=y_tr, X_test=X_te_s, y_test=y_va,
                   X_org_train=X_tr, X_org_test=X_va)


def _load_dorothea(path):
    """LIBSVM sparse binary: space-separated 1-based feature indices per row (values all 1)."""
    from scipy.sparse import csr_matrix
    rows, cols = [], []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            for t in line.split():
                if ":" in t:
                    idx, val = t.split(":")
                    if float(val) != 0:
                        rows.append(i)
                        cols.append(int(idx) - 1)
                else:
                    rows.append(i)
                    cols.append(int(t) - 1)
    n_rows = max(rows) + 1 if rows else 0
    data = np.ones(len(rows))
    return csr_matrix((data, (rows, cols)), shape=(n_rows, 100000))


def dorothea(file):
    base = file
    X_tr = _load_dorothea(os.path.join(base, "DOROTHEA", "dorothea_train.data"))
    X_te = _load_dorothea(os.path.join(base, "DOROTHEA", "dorothea_valid.data"))
    y_tr = _nips_labels_to_01(np.loadtxt(os.path.join(base, "DOROTHEA", "dorothea_train.labels")))
    y_te = _nips_labels_to_01(np.loadtxt(os.path.join(base, "dorothea_valid.labels")))
    return Dataset("dorothea", "Dorothea", "classification", file, pre_split=True,
                   X_train=X_tr, y_train=y_tr, X_test=X_te, y_test=y_te,
                   X_org_train=X_tr, X_org_test=X_te)


def ovarian(file):
    """Ovarian cancer: mass-spec M/Z intensities, 15154 continuous features, 253 samples, 2 classes.
    
    Public ELVIRA DBCRepository release (Ovarian Cancer, NCI-PBSII), parsed to ovarian.npz: X (253, 15154)
    intensities in [0,1], y 0=Cancer / 1=Normal, remapped here to 0=Normal /
    1=Cancer (disease = positive). Split and train-side scaling are handled by
    the pipeline; the loader returns raw intensities.
    """
    d = np.load(os.path.join(file, "ovarian.npz"))
    X = d["X"].astype(float)
    y = (1 - d["y"]).astype(int)
    return Dataset("ovarian", "Ovarian Cancer", "classification", file,
                   X=X, y=y, X_org=X)


def prostate(file):
    """Singh prostate cancer: 136 samples x 12600 genes, binary (normal/tumor).

    The official 102/34 train/test boundary is discarded; all 136 samples are
    concatenated and split by the global experiment config (4:6 train/test).
    The loader returns raw expression values; the pipeline's fixed global
    StandardScaler view is used for the model side, while raw train/test sides
    are exposed to selectors that declare raw input.
    """
    d = np.load(os.path.join(file, "prostate.npz"))
    X = d["X"].astype(float)
    y = d["y"].astype(int)
    return Dataset("prostate", "Prostate", "classification", file,
                   X=X, y=y, X_org=X)


def newsgroups20(file):
    from sklearn.datasets import fetch_20newsgroups_vectorized
    from sklearn.preprocessing import normalize
    from scipy.sparse import csr_matrix
    tr = fetch_20newsgroups_vectorized(subset="train", data_home=file)
    te = fetch_20newsgroups_vectorized(subset="test", data_home=file)
    X_tr, y_tr = tr.data, tr.target
    X_te, y_te = te.data, te.target
    # size control: sample 2000 train/test each with fixed seed (orig 11314/7532)
    rng = np.random.default_rng(42)
    n_tr, n_te = 2000, 2000
    tr_idx = rng.choice(X_tr.shape[0], n_tr, replace=False)
    te_idx = rng.choice(X_te.shape[0], n_te, replace=False)
    X_tr = csr_matrix(X_tr[tr_idx])
    X_te = csr_matrix(X_te[te_idx])
    y_tr, y_te = y_tr[tr_idx], y_te[te_idx]
    # Vocabulary filter: keep train features with document frequency >= 5, then
    # re-normalize L2. Many of the 130107 raw dims are all-zero under the fixed-seed
    # 2000-doc sample, collapsing subset accuracy (OA ~0.20 at k=1800, only 1-2
    # predicted classes). After screening to p=7759, OA ~0.48 and all 20 classes
    # appear. This only changes the feature pool, not the FSR base or k grid.
    df_tr = np.asarray((X_tr > 0).sum(axis=0)).ravel()
    keep = np.where(df_tr >= 5)[0]
    X_tr = normalize(csr_matrix(X_tr[:, keep]))
    X_te = normalize(csr_matrix(X_te[:, keep]))
    return Dataset("newsgroups20", "20 Newsgroups", "classification", file, pre_split=True,
                   X_train=X_tr, y_train=y_tr, X_test=X_te, y_test=y_te,
                   X_org_train=X_tr, X_org_test=X_te)


def newsgroups20_tfidf(file):
    """20NG with train-fitted TF-IDF; isolated namespace for the TF-IDF pipeline."""
    from sklearn.feature_extraction.text import TfidfTransformer

    base = newsgroups20(file)
    tfidf = TfidfTransformer().fit(base.X_train)
    Xtr = tfidf.transform(base.X_train)
    Xte = tfidf.transform(base.X_test)
    return Dataset("newsgroups20_tfidf", "20 Newsgroups", "classification",
                   file, pre_split=True,
                   X_train=Xtr, y_train=base.y_train, X_test=Xte, y_test=base.y_test,
                   X_org_train=Xtr, X_org_test=Xte)


def coil20(file):
    data = loadmat(file)
    X = data["X"].astype(float)
    Y = data["Y"].ravel().astype(int)
    y = (Y - 1).astype(int)                        # {1..20} -> {0..19}
    return Dataset("coil20", "COIL20", "clustering", file,
                   X=X, y=y, X_org=X)


def riboflavin(file):
    # file points to the data/riboflavin dir; read riboflavin.RData from the hdi package
    # R object is list(x=71x4088 matrix [column-flattened], y=71 response vector)
    import tarfile
    import rdata
    rdata_path = os.path.join(file, "riboflavin.RData")
    if not os.path.exists(rdata_path):
        with tarfile.open(os.path.join(file, "hdi_0.1-7.tar.gz"), "r:gz") as tf:
            tf.extract("hdi/data/riboflavin.RData", path=file)
            rdata_path = os.path.join(file, "hdi", "data", "riboflavin.RData")
    parsed = rdata.parser.parse_file(rdata_path)
    items = list(parsed.object.value)
    subs = list(items[0].value)                     # list(x, y): x column-flattened, y vector
    y = np.asarray(subs[0].value, dtype=float)      # (71,)
    x_flat = np.asarray(subs[1].value, dtype=float) # (71*4088,)
    n = y.shape[0]
    p = x_flat.shape[0] // n if n else 0
    X = x_flat.reshape((n, p), order="F") if n else np.zeros((0, 0))
    return Dataset("riboflavin", "Riboflavin", "regression", file,
                   X=X, y=y, X_org=X)


def syn_cls(file):
    """Current synthetic classification dataset (p=100, n=500, seed=43, 75% informative)."""
    d = np.load(file, allow_pickle=True)
    X = d["X"]; y = d["y"].astype(int)
    return Dataset("syn_cls", "Synthetic classification (p=100)", "classification", file,
                   X=X, y=y, X_org=X)


def syn_reg(file):
    """Current synthetic regression dataset (p=100, n=500, seed=43, 75% informative, 5% relative signal noise)."""
    d = np.load(file, allow_pickle=True)
    X = d["X"]; y = d["y"].astype(float)
    return Dataset("syn_reg", "Synthetic regression (p=100)", "regression", file,
                   X=X, y=y, X_org=X)


# ----------------------------------------------------------------------
# Registry
# ----------------------------------------------------------------------
LOADERS = {
    "heartdisease": heartdisease,
    "sonar": sonar,
    "spambase": spambase,
    "studentsuccess": studentsuccess,
    "creditcard": creditcard,
    "automobile": automobile,
    "communities": communities,
    "winequality": winequality,
    "waterquality": waterquality,
    "traffic": traffic,
    "bankruptcy": bankruptcy,
    "obesity": obesity,
    "parkinsons": parkinsons,
    "ionosphere": ionosphere,
    "yeast": yeast,
    "smk_can_187": smk_can_187,
    "gli_85": gli_85,
    "tox_171": tox_171,
    "arcene": arcene,
    "gisette": gisette,
    "dorothea": dorothea,
    "newsgroups20": newsgroups20,
    "newsgroups20_tfidf": newsgroups20_tfidf,
    "ovarian": ovarian,
    "prostate": prostate,
    "coil20": coil20,
    "riboflavin": riboflavin,
    "syn_cls": syn_cls,
    "syn_reg": syn_reg,
}


def load_dataset(name: str, file: str, cfg: dict) -> Dataset:
    """Unified entry: load via the dataset YAML loader and fill split/clustering config."""
    loader = LOADERS[cfg["loader"]]
    ds = loader(file)
    ds.num_clusters = cfg.get("num_clusters")
    ds.multi_label = cfg.get("multi_label", False) or ds.multi_label
    ds.standardize = cfg.get("standardize", ds.standardize)
    return ds
