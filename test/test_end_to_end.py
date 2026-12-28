"""Small end-to-end run: one dataset, two selectors, all four stages.

Set RUN_E2E=1 (or `python manage.py test --e2e`) to execute; otherwise the test
is skipped so that a plain `manage.py test` stays fast.  The run writes into a
temporary cache/result tree, never into results/.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET = "sonar"
METHODS = ["variance", "mrmr"]


@unittest.skipUnless(os.environ.get("RUN_E2E") == "1",
                     "set RUN_E2E=1 to run the end-to-end experiment")
class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import yaml
        cls.tmp = tempfile.mkdtemp(prefix="fseval_e2e_")
        cfg_dir = os.path.join(cls.tmp, "configs")
        os.makedirs(cfg_dir)
        src_cfg = os.path.join(ROOT, "configs")
        for name in os.listdir(src_cfg):
            shutil.copy(os.path.join(src_cfg, name), os.path.join(cfg_dir, name))
        exp_path = os.path.join(cfg_dir, "experiment.yaml")
        with open(exp_path, encoding="utf-8") as fh:
            exp = yaml.safe_load(fh)
        # absolute paths to the temporary tree and to the shipped data
        exp["paths"]["data_dir"] = ROOT
        exp["paths"]["cache_dir"] = os.path.join(cls.tmp, "cache")
        exp["paths"]["result_dir"] = os.path.join(cls.tmp, "results")
        exp["parallel"]["jobs"] = 2
        with open(exp_path, "w", encoding="utf-8") as fh:
            yaml.safe_dump(exp, fh, allow_unicode=True, sort_keys=False)
        cls.result_dir = exp["paths"]["result_dir"]
        cmd = [sys.executable, os.path.join(ROOT, "run.py"),
               "--config-dir", cfg_dir, "--dataset", DATASET,
               "--methods"] + METHODS + ["--stages", "all"]
        cls.proc = subprocess.run(cmd, cwd=ROOT, capture_output=True,
                                  text=True, encoding="utf-8", timeout=1800)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_run_succeeds(self):
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr[-2000:])

    def test_summary_tables_exist(self):
        import pandas as pd
        for suffix in ("cac", "rbp"):
            path = os.path.join(self.result_dir, DATASET,
                                "summary_%s_%s.csv" % (DATASET, suffix))
            self.assertTrue(os.path.exists(path), path)
            df = pd.read_csv(path, encoding="utf-8-sig")
            self.assertGreater(len(df), 0)
            self.assertTrue("k" in df.columns)
            self.assertTrue("metric" in df.columns or "method" in df.columns)

    def test_cac_is_bounded(self):
        import pandas as pd
        path = os.path.join(self.result_dir, DATASET,
                            "summary_%s_cac.csv" % DATASET)
        df = pd.read_csv(path, encoding="utf-8-sig")
        col = [c for c in df.columns if "CAC" in c][0]
        self.assertGreaterEqual(df[col].min(), -1.0001)
        self.assertLessEqual(df[col].max(), 1.0001)


if __name__ == "__main__":
    unittest.main()
