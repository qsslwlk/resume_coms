from __future__ import annotations

import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from observatory.llm_client import mock_annotate_comment
from observatory.taxonomy import DiscourseTaxonomy


class MockAnnotationTest(unittest.TestCase):
    def test_mock_annotation_preserves_core_fields(self) -> None:
        taxonomy = DiscourseTaxonomy.load(ROOT / "config/discourse_taxonomy.example.json")
        annotation = mock_annotate_comment(
            {
                "comment_id": "c1",
                "text_clean": "Bravo, enfin une mesure concrete sur les salaires.",
                "video_id": "v1",
            },
            taxonomy,
        )
        self.assertEqual(annotation["stance"], "supportive")
        self.assertEqual(annotation["macro_frame"], "purchasing_power")
        self.assertGreater(annotation["confidence"], 0.0)


if __name__ == "__main__":
    unittest.main()
