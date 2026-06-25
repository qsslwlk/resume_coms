from __future__ import annotations

import json
import sys
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from observatory.llm_client import annotate_comment
from observatory.taxonomy import DiscourseTaxonomy


class OllamaAnnotationTest(unittest.TestCase):
    def test_ollama_v2_response_maps_to_existing_fields(self) -> None:
        taxonomy = DiscourseTaxonomy.load(ROOT / "config/discourse_taxonomy.example.json")
        response = {
            "comment_id": "c1",
            "video_id": "v1",
            "date": "2026-06-25",
            "source_actor": "LFI",
            "clean_text": "Enfin une mesure concrete sur les salaires.",
            "reformulated_comment": "Le commentaire soutient une mesure sur les salaires.",
            "summary": "Appui a une proposition liee aux salaires.",
            "main_claim": "La mesure sur les salaires est concrete.",
            "target": "proposal",
            "stance": "supportive",
            "tone": "approving",
            "frame": "purchasing_power",
            "evidence_quote": "mesure concrete sur les salaires",
        }
        with patch("observatory.llm_client.call_ollama", return_value=json.dumps(response)):
            result = annotate_comment(
                row={
                    "comment_id": "c1",
                    "video_id": "v1",
                    "published_at": "2026-06-25T10:00:00Z",
                    "source_actor": "LFI",
                    "topic": "pouvoir_achat",
                    "sequence": "pouvoir_achat",
                    "text_clean": "Enfin une mesure concrete sur les salaires.",
                },
                taxonomy=taxonomy,
                prompt_template="Commentaire: {{clean_text}}",
                model="llama3.1",
                provider="ollama",
                prompt_version="comment_annotation_v2",
            )
        self.assertEqual(result.annotation["summary"], response["summary"])
        self.assertEqual(result.annotation["frame_primary"], "purchasing_power")
        self.assertEqual(result.annotation["representative_quote"], response["evidence_quote"])
        self.assertEqual(result.annotation["reception_type"], "adhesion")
        self.assertFalse(result.annotation["needs_human_review"])


if __name__ == "__main__":
    unittest.main()
