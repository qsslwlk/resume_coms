from __future__ import annotations

import sys
from pathlib import Path
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from observatory.aggregation import summarize_annotations_by_day


class DailySummaryTest(unittest.TestCase):
    def test_daily_summary_groups_by_date(self) -> None:
        annotations = pd.DataFrame(
            [
                {
                    "run_id": "r1",
                    "comment_id": "c1",
                    "video_id": "v1",
                    "source_actor": "LFI",
                    "topic": "pouvoir_achat",
                    "published_at": "2026-06-25T10:00:00Z",
                    "main_claim": "claim",
                    "frame_primary": "purchasing_power",
                    "representative_quote": "quote",
                    "confidence": 0.8,
                    "needs_human_review": False,
                    "is_attack": False,
                }
            ]
        )
        records = summarize_annotations_by_day(annotations)
        self.assertEqual(records[0]["date"], "2026-06-25")
        self.assertEqual(records[0]["source_distribution"], {"LFI": 1})


if __name__ == "__main__":
    unittest.main()
