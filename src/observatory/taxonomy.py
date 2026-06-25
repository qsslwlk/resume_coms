from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class DiscourseTaxonomy:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    @classmethod
    def load(cls, path: str | Path) -> "DiscourseTaxonomy":
        with Path(path).open("r", encoding="utf-8") as handle:
            return cls(json.load(handle))

    def as_json(self) -> str:
        return json.dumps(self.payload, ensure_ascii=False, sort_keys=True)

    def allowed(self, field: str) -> list[str]:
        if field == "macro_frame":
            values = self.payload.get("macro_frames", [])
        elif field == "frame_primary":
            values = self.payload.get("macro_frames", [])
        else:
            values = self.payload.get(field, {}).get("allowed", [])
        return [str(value) for value in values]

    def aliases(self, field: str) -> dict[str, str]:
        if field in {"macro_frame", "frame_primary"}:
            return {str(k): str(v) for k, v in self.payload.get("frame_aliases", {}).items()}
        return {str(k): str(v) for k, v in self.payload.get(field, {}).get("aliases", {}).items()}

    def normalize(self, field: str, value: Any, fallback: str = "unclear") -> str:
        if value is None:
            return fallback
        normalized = str(value).strip().lower()
        if normalized == "":
            return fallback
        aliases = self.aliases(field)
        normalized = aliases.get(normalized, normalized)
        allowed = self.allowed(field)
        if allowed and normalized not in allowed:
            return "other" if "other" in allowed else fallback
        return normalized

    def normalize_annotation(self, annotation: dict[str, Any]) -> dict[str, Any]:
        fields = [
            "stance",
            "macro_frame",
            "frame_primary",
            "argument_family",
            "tone",
            "rhetorical_register",
            "reception_type",
        ]
        output = dict(annotation)
        for field in fields:
            output[field] = self.normalize(field, output.get(field))
        return output
