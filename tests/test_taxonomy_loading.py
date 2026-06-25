from __future__ import annotations

import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from observatory.taxonomy import DiscourseTaxonomy


class TaxonomyLoadingTest(unittest.TestCase):
    def test_taxonomy_loads_allowed_values(self) -> None:
        taxonomy = DiscourseTaxonomy.load(ROOT / "config/discourse_taxonomy.example.json")
        self.assertIn("supportive", taxonomy.allowed("stance"))
        self.assertIn("purchasing_power", taxonomy.allowed("frame_primary"))


if __name__ == "__main__":
    unittest.main()
