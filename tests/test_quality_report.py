from __future__ import annotations

import sys
from pathlib import Path
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from observatory.quality import compute_quality_report


class QualityReportTest(unittest.TestCase):
    def test_quality_report_contains_other_and_unclear_rates(self) -> None:
        annotations = pd.DataFrame(
            [
                {
                    "reformulated_comment": "x",
                    "stance": "unclear",
                    "macro_frame": "other",
                    "frame_primary": "other",
                    "argument_family": "unclear",
                    "tone": "critical",
                    "rhetorical_register": "argumentative",
                    "reception_type": "rejection",
                    "source_actor": "RN",
                    "video_id": "v1",
                    "needs_human_review": True,
                    "main_claim": "claim",
                    "target": "none",
                }
            ]
        )
        report = compute_quality_report(annotations)
        self.assertIn("stance", report["unclear_rates"])
        self.assertIn("frame_primary", report["other_rates"])
        self.assertEqual(report["needs_human_review_count"], 1)


if __name__ == "__main__":
    unittest.main()
