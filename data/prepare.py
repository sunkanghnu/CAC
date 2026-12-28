"""Dataset preparation for the feature-selection experiments.

Loader-ready datasets are bundled under ``data/`` in this repository.  This
script can refresh or repair them: it fetches each public dataset from the URL
declared in ``configs/data_sources.yaml``, unpacks and converts it into the
file/directory layout expected by ``fseval/datasets.py``, and regenerates the
two simulated datasets.  Existing files are skipped unless ``--force`` is given.

Usage (from the repository root):
    python data/prepare.py --status                 # what is present / missing
    python data/prepare.py --dataset spambase       # fetch one dataset
    python data/prepare.py --dataset ovarian yeast  # fetch several datasets
    python data/prepare.py --all                    # fetch all 24 datasets
    python data/prepare.py --synthetic              # regenerate syn_cls, syn_reg
    python data/prepare.py --archive FILE --dataset gisette  # unpack local archive
"""
from __future__ import annotations

import argparse
import bz2
import io
import os
import shutil
import ssl
import sys
import tarfile
import tempfile
import urllib.parse
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import yaml  # noqa: E402

DATASETS_YAML = os.path.join(ROOT, "configs", "datasets.yaml")
SOURCES_YAML = os.path.join(ROOT, "configs", "data_sources.yaml")
USER_AGENT = "fs-cac-release/1.0 (dataset preparation; +https://github.com/)"


def _load(path):
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def registry():
    return _load(DATASETS_YAML).get("datasets", {})


def sources():
    return _load(SOURCES_YAML).get("datasets", {})


def _entry_path(name, entry):
    """Path the loader reads, resolved against the repository root."""
    file_field = (entry.get("file") or "").strip()
    if not file_field:
        return None
    return os.path.join(ROOT, file_field)


_REQUIRED_FILES = {
    "ovarian": ("ovarian.npz",),
    "prostate": ("prostate.npz",),
    "riboflavin": ("riboflavin.RData",),
    "gisette": (
        os.path.join("GISETTE", "gisette_train.data"),
        os.path.join("GISETTE", "gisette_valid.data"),
        os.path.join("GISETTE", "gisette_train.labels"),
        "gisette_valid.labels",
    ),
}


def _is_present(name, entry, src=None):
    target = _entry_path(name, entry)
    if target is None:
        return False
    requirements = _REQUIRED_FILES.get(name)
    if requirements:
        return all(os.path.exists(os.path.join(target, rel))
                   for rel in requirements)
    if name == "newsgroups20_tfidf":
        if not os.path.isdir(target):
            return False
        return any(f.startswith("20news") for f in os.listdir(target))
    return os.path.exists(target)


def status():
    rows = []
    for name, entry in registry().items():
        p = _entry_path(name, entry)
        src = sources().get(name, {})
        if _is_present(name, entry, src):
            state = "present"
            size = ""
            if p and os.path.isfile(p):
                size = "%.1f KB" % (os.path.getsize(p) / 1024.0)
        elif p is None:
            state = "no file entry"
            size = ""
        else:
            state = "missing"
            size = ""
        rows.append((name, entry.get("task", ""), state, size))
    width = max(len(r[0]) for r in rows)
    print("%-*s  %-14s  %-20s %s" % (width, "dataset", "task", "state", "size"))
    for name, task, state, size in rows:
        print("%-*s  %-14s  %-20s %s" % (width, name, task, state, size))
    missing = [r[0] for r in rows if r[2] != "present"]
    print("\n%d/%d ready; missing: %s" % (
        len(rows) - len(missing), len(rows),
        ", ".join(missing) if missing else "none"))


# ----------------------------------------------------------------------
# Download / archive helpers
# ----------------------------------------------------------------------
def _download(url, dest, verify_ssl=True):
    """Download one URL to *dest* with a browser-like User-Agent."""
    headers = {"User-Agent": USER_AGENT}
    context = None if verify_ssl else ssl._create_unverified_context()
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=180, context=context) as resp:
        with open(dest, "wb") as out:
            shutil.copyfileobj(resp, out, length=1 << 20)


def _download_temp(src, suffix=""):
    """Download src['url'] into a temporary file and return its path."""
    url = (src.get("url") or "").strip()
    if not url:
        raise ValueError("no direct URL in configs/data_sources.yaml")
    if not suffix:
        suffix = os.path.splitext(urllib.parse.urlparse(url).path)[1]
    fd, path = tempfile.mkstemp(prefix="fsdata_", suffix=suffix)
    os.close(fd)
    try:
        print("[get] %s" % url)
        _download(url, path, verify_ssl=src.get("verify_ssl", True))
        print("[ok] downloaded %.1f KB" % (os.path.getsize(path) / 1024.0))
        return path
    except Exception:
        try:
            os.remove(path)
        except OSError:
            pass
        raise


def _save_bytes(target, data):
    os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
    with open(target, "wb") as fh:
        fh.write(data)


def _safe_join(base, member):
    base_real = os.path.realpath(base)
    dest = os.path.realpath(os.path.join(base, member))
    if dest != base_real and not dest.startswith(base_real + os.sep):
        raise ValueError("archive member escapes target directory: %s" % member)
    return dest


def _extract_zip(archive, target_dir):
    os.makedirs(target_dir, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            name = info.filename.replace("\\", "/")
            if name.startswith("__MACOSX/") or os.path.basename(name).startswith("._"):
                continue
            dest = _safe_join(target_dir, name)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with z.open(info) as fsrc, open(dest, "wb") as fdst:
                shutil.copyfileobj(fsrc, fdst, length=1 << 20)


def _extract_tar(archive, target_dir):
    os.makedirs(target_dir, exist_ok=True)
    with tarfile.open(archive) as t:
        for member in t.getmembers():
            if not member.isfile():
                continue
            dest = _safe_join(target_dir, member.name)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            fsrc = t.extractfile(member)
            if fsrc is None:
                continue
            with fsrc, open(dest, "wb") as fdst:
                shutil.copyfileobj(fsrc, fdst, length=1 << 20)


def _extract(archive, target_dir):
    if zipfile.is_zipfile(archive):
        _extract_zip(archive, target_dir)
    elif tarfile.is_tarfile(archive):
        _extract_tar(archive, target_dir)
    else:
        raise ValueError("unsupported archive format: %s" % archive)


def _zip_read(archive, member):
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        if member in names:
            return z.read(member)
        # Allow an unambiguous basename match for archives that wrap a folder.
        hits = [n for n in names
                if n.replace("\\", "/").rstrip("/").split("/")[-1] == member]
        if len(hits) == 1:
            return z.read(hits[0])
    raise KeyError("%s not found in %s" % (member, os.path.basename(archive)))


def _clear_target_if_forced(target, force):
    if force and os.path.exists(target):
        if os.path.isdir(target):
            shutil.rmtree(target)
        else:
            os.remove(target)


# ----------------------------------------------------------------------
# Dataset-specific post-processors
# ----------------------------------------------------------------------
def _handler_zip_member(name, src, entry, target, force):
    member = src.get("member")
    if not member:
        raise ValueError("%s needs a 'member' field in data_sources.yaml" % name)
    tmp = _download_temp(src, ".zip")
    try:
        _save_bytes(target, _zip_read(tmp, member))
    finally:
        os.remove(tmp)


def _handler_sonar(name, src, entry, target, force):
    tmp = _download_temp(src, ".zip")
    try:
        raw = _zip_read(tmp, "sonar.all-data").replace(b"\r\n", b"\n")
        _save_bytes(target, raw)
    finally:
        os.remove(tmp)


def _handler_uci350_creditcard(name, src, entry, target, force):
    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Creditcard preparation requires pandas: %s" % exc)
    tmp = _download_temp(src, ".zip")
    try:
        with tempfile.TemporaryDirectory(prefix="fsdata_") as td:
            with zipfile.ZipFile(tmp) as z:
                xls_names = [n for n in z.namelist()
                             if n.lower().endswith((".xls", ".xlsx"))]
                if not xls_names:
                    raise ValueError("no Excel workbook in UCI Creditcard archive")
                z.extract(xls_names[0], td)
                xls_path = os.path.join(td, xls_names[0])
            try:
                df = pd.read_excel(xls_path, header=1)
            except ImportError as exc:
                raise RuntimeError(
                    "Reading the UCI Creditcard .xls needs xlrd "
                    "(install with `pip install xlrd`): %s" % exc)
            # The UCI workbook starts with a row-ID column; the loader and
            # manuscript table use the 23 predictors plus the target column.
            if len(df.columns) > 0 and str(df.columns[0]).strip() == "ID":
                df = df.iloc[:, 1:]
            os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
            df.to_csv(target, index=False)
    finally:
        os.remove(tmp)


def _handler_uci572_bankruptcy(name, src, entry, target, force):
    import pandas as pd

    tmp = _download_temp(src, ".zip")
    try:
        raw = _zip_read(tmp, "data.csv")
        df = pd.read_csv(io.BytesIO(raw))
        df.columns = [str(c).strip() for c in df.columns]
        drop = [c for c in ("Liability-Assets Flag", "Net Income Flag")
                if c in df.columns]
        if drop:
            df = df.drop(columns=drop)
        os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
        df.to_csv(target, index=False)
    finally:
        os.remove(tmp)


def _handler_uci544_obesity(name, src, entry, target, force):
    import pandas as pd

    tmp = _download_temp(src, ".zip")
    try:
        raw = _zip_read(tmp, "ObesityDataSet_raw_and_data_sinthetic.csv")
        df = pd.read_csv(io.BytesIO(raw))
        yes_no = {"no": 0, "yes": 1}
        ord4 = {"no": 0, "Sometimes": 1, "Frequently": 2, "Always": 3}
        mappings = {
            "Gender": {"Male": 1, "Female": 2},
            "family_history_with_overweight": yes_no,
            "FAVC": yes_no,
            "CAEC": ord4,
            "SMOKE": yes_no,
            "SCC": yes_no,
            "CALC": ord4,
            "MTRANS": {
                "Walking": 1,
                "Bike": 2,
                # Keep the encoding used by the manuscript preprocessing.
                "Motorbike": 2,
                "Public_Transportation": 4,
                "Automobile": 5,
            },
        }
        for col, mapping in mappings.items():
            if col not in df.columns:
                raise ValueError("Obesity dataset lacks column %s" % col)
            converted = df[col].map(mapping)
            if converted.isna().any():
                bad = sorted(set(df.loc[converted.isna(), col].astype(str)))
                raise ValueError("unmapped Obesity category in %s: %s" % (col, bad))
            df[col] = converted.astype(int)
        target_map = {
            "Insufficient_Weight": 1,
            "Normal_Weight": 2,
            "Overweight_Level_I": 3,
            "Overweight_Level_II": 3,
            "Obesity_Type_I": 4,
            "Obesity_Type_II": 4,
            "Obesity_Type_III": 4,
        }
        if "NObeyesdad" not in df.columns:
            raise ValueError("Obesity dataset lacks NObeyesdad target column")
        y = df["NObeyesdad"].map(target_map)
        if y.isna().any():
            raise ValueError("unmapped Obesity target labels")
        df["NObeyesdad"] = y.astype(int)
        df = df.rename(columns={"NObeyesdad": "obesity_class"})
        os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
        df.to_csv(target, index=False)
    finally:
        os.remove(tmp)


def _handler_parkinsons_status_last(name, src, entry, target, force):
    """Preserve UCI values but move the status column to the last position."""
    import csv

    tmp = _download_temp(src, ".data")
    try:
        with open(tmp, newline="", encoding="utf-8") as fh:
            rows = list(csv.reader(fh))
        if not rows or "status" not in rows[0]:
            raise ValueError("Parkinsons file lacks a status column")
        idx = rows[0].index("status")
        if idx == len(rows[0]) - 1:
            payload_rows = rows
        else:
            out = []
            header = rows[0]
            out.append([v for i, v in enumerate(header) if i != idx] + ["status"])
            for row in rows[1:]:
                if not row:
                    continue
                if len(row) != len(header):
                    raise ValueError("unexpected Parkinsons row width")
                out.append([v for i, v in enumerate(row) if i != idx] + [row[idx]])
            payload_rows = out
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerows(payload_rows)
        _save_bytes(target, buf.getvalue().encode("utf-8"))
    finally:
        os.remove(tmp)


def _handler_uci170_gisette(name, src, entry, target, force):
    tmp = _download_temp(src, ".zip")
    try:
        _clear_target_if_forced(target, force)
        os.makedirs(target, exist_ok=True)
        _extract_zip(tmp, target)
    finally:
        os.remove(tmp)


def _handler_elvira_ovarian(name, src, entry, target, force):
    import numpy as np

    tmp = _download_temp(src, ".zip")
    try:
        raw = _zip_read(tmp, "ovarian_61902.dbc").decode("latin-1")
        labels = {"Cancer": 0, "Normal": 1}
        rows, ys = [], []
        for line in raw.splitlines():
            s = line.strip()
            if not (s.startswith("[") and s.endswith("]")):
                continue
            parts = [x.strip() for x in s[1:-1].split(",")]
            if len(parts) != 15154 + 1 or parts[0] not in labels:
                continue
            rows.append([float(x) for x in parts[1:]])
            ys.append(labels[parts[0]])
        if len(rows) != 253:
            raise ValueError("expected 253 Ovarian rows, found %d" % len(rows))
        os.makedirs(target, exist_ok=True)
        np.savez_compressed(
            os.path.join(target, "ovarian.npz"),
            X=np.asarray(rows, dtype=np.float64),
            y=np.asarray(ys, dtype=np.int32),
        )
    finally:
        os.remove(tmp)


def _handler_uwo_prostate(name, src, entry, target, force):
    import numpy as np
    import rdata

    tmp = _download_temp(src, ".rda")
    try:
        if hasattr(rdata, "read_rda"):
            obj = rdata.read_rda(tmp)["Singh"]
        else:  # older rdata releases expose parser + converter separately
            parsed = rdata.parser.parse_file(tmp)
            obj = rdata.conversion.convert(parsed.object)["Singh"]
        x_train = np.asarray(obj["XTrain"], dtype=np.float64).T
        x_test = np.asarray(obj["XTest"], dtype=np.float64).T
        y_train = np.asarray(obj["yTrain"], dtype=np.int64).ravel()
        y_test = np.asarray(obj["yTest"], dtype=np.int64).ravel()
        if x_train.shape != (102, 12600) or x_test.shape != (34, 12600):
            raise ValueError("unexpected Singh shapes: %s / %s" %
                             (x_train.shape, x_test.shape))
        X = np.vstack([x_train, x_test]).astype(np.float32)
        y = (np.concatenate([y_train, y_test]) - 1).astype(np.int8)
        os.makedirs(target, exist_ok=True)
        np.savez_compressed(os.path.join(target, "prostate.npz"), X=X, y=y)
    finally:
        os.remove(tmp)


def _handler_meka_yeast(name, src, entry, target, force):
    tmp = _download_temp(src, ".bz2")
    try:
        raw = bz2.decompress(open(tmp, "rb").read()).decode("utf-8")
    finally:
        os.remove(tmp)
    lines = raw.splitlines()
    try:
        data_idx = next(i for i, line in enumerate(lines)
                        if line.strip().lower().startswith("@data"))
    except StopIteration:
        raise ValueError("no @data section in Yeast ARFF")
    data_rows = [line.strip() for line in lines[data_idx + 1:] if line.strip()]
    if len(data_rows) != 2417:
        raise ValueError("expected 2417 Yeast rows, found %d" % len(data_rows))
    # MEKA writes labels first and stores the test split before the train
    # split; rotate and reorder to match the Mulan union release used in the
    # manuscript (features first, then 14 labels).
    rotated = data_rows[1500:] + data_rows[:1500]
    out_rows = []
    for row in rotated:
        vals = [v.strip() for v in row.split(",")]
        if len(vals) != 117:
            raise ValueError("unexpected Yeast row width %d" % len(vals))
        out_rows.append(",".join(vals[14:] + vals[:14]))
    header = ["@relation MultiLabelData", ""]
    header += ["@attribute Att%d numeric" % i for i in range(1, 104)]
    header += ["@attribute Class%d {0,1}" % i for i in range(1, 15)]
    header += ["", "@data"]
    payload = "\n".join(header + out_rows) + "\n"
    _save_bytes(target, payload.encode("utf-8"))


def _handler_cran_hdi(name, src, entry, target, force):
    tmp = _download_temp(src, ".tar.gz")
    try:
        member = "hdi/data/riboflavin.RData"
        with tarfile.open(tmp) as tf:
            try:
                member_obj = tf.getmember(member)
            except KeyError:
                hits = [m for m in tf.getmembers()
                        if m.name.endswith("riboflavin.RData")]
                if not hits:
                    raise ValueError("riboflavin.RData not found in hdi archive")
                member_obj = hits[0]
            fsrc = tf.extractfile(member_obj)
            if fsrc is None:
                raise ValueError("cannot read riboflavin.RData from archive")
            with fsrc:
                payload = fsrc.read()
        os.makedirs(target, exist_ok=True)
        _save_bytes(os.path.join(target, "riboflavin.RData"), payload)
    finally:
        os.remove(tmp)


def _handler_sklearn_20news(name, src, entry, target, force):
    from sklearn.datasets import fetch_20newsgroups_vectorized

    os.makedirs(target, exist_ok=True)
    for subset in ("train", "test"):
        print("[get] scikit-learn 20 Newsgroups (%s) -> %s" % (subset, target))
        fetch_20newsgroups_vectorized(
            subset=subset, data_home=target, download_if_missing=True)


def generate_synthetic(force=False):
    """Regenerate data/syn_cls/data.npz and data/syn_reg/data.npz."""
    gen = os.path.join(ROOT, "data", "make_synthetic.py")
    import importlib.util
    spec = importlib.util.spec_from_file_location("make_synthetic", gen)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    import numpy as np
    for task, sub in (("classification", "syn_cls"), ("regression", "syn_reg")):
        out = os.path.join(ROOT, "data", sub, "data.npz")
        if os.path.exists(out) and not force:
            print("[skip] %s exists" % out)
            continue
        data = mod.gen_synthetic(task, p=100, n=500, seed=43)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.savez(out, X=data["X"], y=data["y"], r=data["r"], w=data["w"],
                 meta=data["meta"])
        print("[ok] %s  X=%s" % (sub, data["X"].shape))


def _handler_synthetic(name, src, entry, target, force):
    generate_synthetic(force=force)


def _handler_direct(name, src, entry, target, force):
    url = (src.get("url") or "").strip()
    suffix = os.path.splitext(urllib.parse.urlparse(url).path)[1] or ".tmp"
    tmp = _download_temp(src, suffix)
    try:
        _clear_target_if_forced(target, force)
        os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
        shutil.move(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


HANDLERS = {
    "sonar_zip": _handler_sonar,
    "zip_member": _handler_zip_member,
    "uci350_creditcard": _handler_uci350_creditcard,
    "uci572_bankruptcy": _handler_uci572_bankruptcy,
    "uci544_obesity": _handler_uci544_obesity,
    "parkinsons_status_last": _handler_parkinsons_status_last,
    "uci170_gisette": _handler_uci170_gisette,
    "elvira_ovarian": _handler_elvira_ovarian,
    "uwo_prostate": _handler_uwo_prostate,
    "meka_yeast": _handler_meka_yeast,
    "cran_hdi": _handler_cran_hdi,
    "sklearn_20news": _handler_sklearn_20news,
    "synthetic": _handler_synthetic,
}


# ----------------------------------------------------------------------
# Fetch driver
# ----------------------------------------------------------------------
def fetch(name, archive=None, force=False):
    """Download/convert one dataset; returns 'ok', 'skip', or 'manual'."""
    entry = registry().get(name)
    src = sources().get(name, {})
    if entry is None:
        raise SystemExit("unknown dataset: %s (see configs/datasets.yaml)" % name)
    target = _entry_path(name, entry)
    if target is None:
        raise ValueError("dataset %s has no file entry" % name)

    if archive:
        is_dir_target = os.path.isdir(target) or not os.path.splitext(
            entry.get("file", ""))[1]
        target_dir = target if is_dir_target else os.path.dirname(target)
        if force and os.path.isdir(target_dir):
            _clear_target_if_forced(target_dir, force)
        _extract(archive, target_dir)
        print("[ok] unpacked %s -> %s" % (archive, target_dir))
        return "ok"

    if _is_present(name, entry, src) and not force:
        print("[skip] %s already present" % name)
        return "skip"

    handler_name = (src.get("handler") or "").strip()
    if handler_name:
        handler = HANDLERS.get(handler_name)
        if handler is None:
            raise ValueError("unknown handler '%s' for dataset %s" %
                             (handler_name, name))
        print("[prepare] %s (%s)" % (name, handler_name))
        handler(name, src, entry, target, force)
        if not _is_present(name, entry, src):
            raise RuntimeError("handler %s finished but %s is still incomplete" %
                               (handler_name, name))
        print("[ok] %s ready at %s" % (name, target))
        return "ok"

    url = (src.get("url") or "").strip()
    if url:
        print("[prepare] %s (direct)" % name)
        _handler_direct(name, src, entry, target, force)
        if not _is_present(name, entry, src):
            raise RuntimeError("%s finished but %s is missing" % (name, target))
        print("[ok] %s saved to %s" % (name, target))
        return "ok"

    print("[manual] %s: %s" % (name, src.get("note", "no source recorded")))
    page = (src.get("page") or "").strip()
    if page:
        print("         page: %s" % page)
    print("         expected at: %s" % target)
    return "manual"


def fetch_all(names=None, force=False):
    todo = list(names) if names else list(registry())
    ok, skipped, manual, failed = [], [], [], []
    for name in todo:
        try:
            result = fetch(name, force=force)
            if result == "ok":
                ok.append(name)
            elif result == "skip":
                skipped.append(name)
            else:
                manual.append(name)
        except Exception as exc:            # network / layout / missing package
            print("[fail] %s: %s" % (name, exc))
            failed.append(name)
    print("\nSummary: %d prepared, %d already present, %d manual, %d failed"
          % (len(ok), len(skipped), len(manual), len(failed)))
    if manual:
        print("Need manual placement: %s" % ", ".join(manual))
        print("See data/README.md and the pages printed above.")
    if failed:
        print("Failed downloads: %s" % ", ".join(failed))
        print("Retry the failed names with --dataset NAME; check network access.")
    return not failed and not manual


def main(argv=None):
    ap = argparse.ArgumentParser(description="Prepare the dataset files")
    ap.add_argument("--status", action="store_true", help="report what is present")
    ap.add_argument("--synthetic", action="store_true", help="regenerate the simulated sets")
    ap.add_argument("--force", action="store_true", help="overwrite existing files")
    ap.add_argument("--dataset", nargs="+", default=None, help="dataset key(s) to fetch")
    ap.add_argument("--all", action="store_true", help="fetch every dataset")
    ap.add_argument("--archive", default=None, help="local archive to unpack instead of downloading")
    args = ap.parse_args(argv)

    if args.synthetic:
        generate_synthetic(force=args.force)
    if args.archive:
        if not args.dataset or len(args.dataset) != 1:
            raise SystemExit("--archive needs exactly one --dataset")
        fetch(args.dataset[0], archive=args.archive, force=args.force)
    elif args.dataset:
        result = fetch_all(args.dataset, force=args.force)
        if not result:
            sys.exit(1)
    if args.all:
        if not fetch_all(force=args.force):
            sys.exit(1)
    if args.status or not (args.synthetic or args.dataset or args.all):
        status()


if __name__ == "__main__":
    main()