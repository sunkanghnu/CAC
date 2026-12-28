"""Static checks: configuration, registries, imports, relative paths.

These run without touching the experiment pipeline and finish in seconds.
"""
from __future__ import annotations

import os
import pathlib
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import yaml

from fseval.config import Config

CONFIGS = os.path.join(ROOT, "configs")
TASKS = {"classification", "regression", "clustering"}


def load_yaml(name):
    with open(os.path.join(CONFIGS, name), encoding="utf-8") as fh:
        return yaml.safe_load(fh)


class TestConfig(unittest.TestCase):
    def setUp(self):
        self.cfg = Config()

    def test_registry_has_24_datasets(self):
        names = self.cfg.dataset_names
        self.assertEqual(len(names), 24)
        self.assertEqual(len(set(names)), 24)

    def test_every_dataset_is_well_formed(self):
        for name in self.cfg.dataset_names:
            entry = self.cfg.dataset(name)
            self.assertIn(entry["task"], TASKS, name)
            self.assertTrue(entry["loader"], name)
            self.assertTrue(entry["file"], name)
            self.assertFalse(os.path.isabs(entry["file"]), name)

    def test_paths_are_relative_to_repository_root(self):
        paths = self.cfg.experiment["paths"]
        for key in ("data_dir", "cache_dir", "result_dir"):
            self.assertFalse(os.path.isabs(str(paths[key])), key)

    def test_data_sources_cover_the_registry(self):
        sources = load_yaml("data_sources.yaml")["datasets"]
        self.assertEqual(set(sources), set(self.cfg.dataset_names))

    def test_no_absolute_paths_in_configs(self):
        for name in os.listdir(CONFIGS):
            if not name.endswith(".yaml"):
                continue
            text = pathlib.Path(CONFIGS, name).read_text(encoding="utf-8")
            self.assertNotIn(":\\", text, name)
            self.assertNotIn("/home/", text, name)

    def test_data_sources_declare_an_automatic_path(self):
        sources = load_yaml("data_sources.yaml")["datasets"]
        for name, src in sources.items():
            entry = self.cfg.dataset(name)
            self.assertEqual(src.get("expected"), entry["file"], name)
            url = (src.get("url") or "").strip()
            handler = (src.get("handler") or "").strip()
            self.assertTrue(url.startswith(("http://", "https://")) or
                            bool(handler), name)
            if name not in {"syn_cls", "syn_reg"}:
                self.assertTrue((src.get("page") or "").startswith(
                    ("http://", "https://")), name)

    def test_prepare_handlers_are_registered(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "prepare_data", os.path.join(ROOT, "data", "prepare.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sources = load_yaml("data_sources.yaml")["datasets"]
        for name, src in sources.items():
            handler = (src.get("handler") or "").strip()
            if handler:
                self.assertIn(handler, mod.HANDLERS, name)
                self.assertTrue(callable(mod.HANDLERS[handler]), name)


class TestMethodRegistry(unittest.TestCase):
    def setUp(self):
        self.cfg = Config()

    def test_methods_are_importable(self):
        import importlib
        methods = load_yaml("methods.yaml")["methods"]
        for mid, spec in methods.items():
            mod = importlib.import_module(spec["module"])
            self.assertTrue(hasattr(mod, spec["class"]), mid)
            self.assertIn(spec["mode"], {"ranking", "search"}, mid)
            self.assertTrue(set(spec["task_types"]) <= TASKS, mid)

    def test_task_registries_are_non_empty(self):
        for task in TASKS:
            self.assertGreater(len(self.cfg.method_registry(task)), 0, task)


class TestFigureRegistry(unittest.TestCase):
    def setUp(self):
        # final_assets scripts import sibling modules from their own directory.
        sys.path.insert(0, os.path.join(ROOT, "paper", "final_assets"))
        import build
        self.build = build
        import prep
        import draw
        import tables
        self.prep, self.draw, self.tables = prep, draw, tables

    def test_items_have_builders(self):
        special = getattr(self.build, "SPECIAL_SCRIPTS", {})
        for item, spec in self.build.ITEMS.items():
            if item in special:
                continue
            kind = spec[0]
            if kind == "figure":
                self.assertIn(item, self.prep.PREP_FUNCS, item)
                self.assertIn(item, self.draw.DRAW_FUNCS, item)
            else:
                self.assertIn(item, self.tables.TABLE_FUNCS, item)

    def test_registries_agree(self):
        self.assertEqual(set(self.prep.PREP_FUNCS), set(self.draw.DRAW_FUNCS))
        self.assertTrue(set(self.prep.PREP_FUNCS) <= set(self.build.ITEMS))

    def test_format_csv_covers_figure_items(self):
        import csv
        path = os.path.join(ROOT, "paper", "final_assets", "format.csv")
        with open(path, encoding="utf-8") as fh:
            rows = {r["item"] for r in csv.DictReader(fh)}
        figures = {k for k, v in self.build.ITEMS.items() if v[0] == "figure"}
        self.assertEqual(rows, figures)


class TestShippedInputs(unittest.TestCase):
    def test_all_datasets_are_shipped_ready(self):
        # Every dataset is redistributed at the path read by its loader.
        cfg = Config()
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "prepare_data", os.path.join(ROOT, "data", "prepare.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for name in cfg.dataset_names:
            self.assertTrue(mod._is_present(name, cfg.dataset(name)), name)
        for rel in ("data/prepare.py", "data/make_synthetic.py",
                    "configs/data_sources.yaml"):
            self.assertTrue(os.path.exists(os.path.join(ROOT, rel)), rel)

    def test_only_caches_and_outputs_are_gitignored(self):
        ignore = pathlib.Path(ROOT, ".gitignore").read_text(
            encoding="utf-8").splitlines()
        for pattern in ("/cache/", "/results/", "/logs/",
                        "paper/final_assets/figures/*"):
            self.assertIn(pattern, ignore)
        # Datasets must not be ignored wholesale.
        cfg = Config()
        for name in cfg.dataset_names:
            rel = cfg.dataset(name)["file"].replace("\\", "/")
            prefix = "/".join(rel.split("/")[:2]) + "/"
            self.assertNotIn(prefix, ignore, name)
        # Binary dataset payloads must stay unignored despite global *.npz/*.pkl.
        for pattern in ("!data/ovarian/ovarian.npz",
                        "!data/prostate/prostate.npz",
                        "!data/syn_cls/data.npz",
                        "!data/syn_reg/data.npz",
                        "!data/newsgroups20/20newsgroup_vectorized_py3.pkl"):
            self.assertIn(pattern, ignore)

    def test_supplementary_registry_is_present(self):
        for rel in ("supplementary/registry.yaml",
                    "supplementary/INDEX.md",
                    "supplementary/README.md",
                    "supplementary/SI-E01_geometric_separability/geometry_analysis/geometry_cac_band.py"):
            self.assertTrue(os.path.exists(os.path.join(ROOT, rel)), rel)

    def test_final_asset_builder_is_present(self):
        for rel in ("paper/final_assets/build.py",
                    "paper/final_assets/prep.py",
                    "paper/final_assets/draw.py",
                    "paper/final_assets/tables.py",
                    "paper/final_assets/format.csv"):
            self.assertTrue(os.path.exists(os.path.join(ROOT, rel)), rel)

    def test_output_directories_exist(self):
        for rel in ("paper/final_assets/figures",
                    "paper/final_assets/tables",
                    "paper/final_assets/data"):
            self.assertTrue(os.path.isdir(os.path.join(ROOT, rel)), rel)


if __name__ == "__main__":
    unittest.main()
