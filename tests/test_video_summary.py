from __future__ import annotations

import sys
from pathlib import Path
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from observatory.aggregation import summarize_annotations_by_video


class VideoSummaryTest(unittest.TestCase):
    def test_video_summary_keeps_comment_ids_in_quotes(self) -> None:
        annotations = pd.DataFrame(
            [
                {
                    "run_id": "r1",
                    "comment_id": "c1",
                    "video_id": "v1",
                    "source_actor": "LFI",
                    "topic": "pouvoir_achat",
                    "sequence": "seq",
                    "video_label": "Video",
                    "main_claim": "claim",
                    "frame_primary": "purchasing_power",
                    "tone": "approving",
                    "target": "none",
                    "reception_type": "adhesion",
                    "stance": "supportive",
                    "representative_quote": "quote",
                    "confidence": 0.9,
                    "needs_human_review": False,
                    "is_attack": False,
                }
            ]
        )
        records = summarize_annotations_by_video(annotations, pd.DataFrame())
        self.assertEqual(records[0]["representative_quotes"][0]["comment_id"], "c1")
        self.assertEqual(records[0]["n_comments"], 1)


if __name__ == "__main__":
    unittest.main()
