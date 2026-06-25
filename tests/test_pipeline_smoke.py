from __future__ import annotations

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from observatory.workflows import run_pipeline


class PipelineSmokeTest(unittest.TestCase):
    def test_pipeline_runs_without_api_key(self) -> None:
        with TemporaryDirectory() as temporary:
            result = run_pipeline(
                video_registry=ROOT / "config/video_registry.yml",
                taxonomy_path=ROOT / "config/discourse_taxonomy.example.json",
                output_dir=temporary,
                mock=True,
                max_comments_per_video=2,
            )
            report_path = Path(result["run_report"]["report_markdown"])
            annotations_path = Path(result["annotation"]["annotations_csv"])
            latest_path = Path(temporary) / "dashboard" / "latest_run.json"
            self.assertTrue(report_path.exists())
            self.assertTrue(latest_path.exists())
            annotations = pd.read_csv(annotations_path)
            self.assertIn("comment_id", annotations.columns)
            self.assertIn("stance", annotations.columns)
            self.assertEqual(len(annotations), 4)
            self.assertTrue(annotations["comment_id"].str.startswith("mock_").all())


if __name__ == "__main__":
    unittest.main()
