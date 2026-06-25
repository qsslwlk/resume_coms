from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .io import ensure_dir, write_json


FIELDS_FOR_RATES = [
    "stance",
    "macro_frame",
    "frame_primary",
    "argument_family",
    "tone",
    "rhetorical_register",
    "reception_type",
]


def _distribution(dataframe: pd.DataFrame, column: str, limit: int | None = None) -> dict[str, int]:
    if column not in dataframe.columns:
        return {}
    counts = dataframe[column].fillna("unclear").astype(str).value_counts()
    if limit:
        counts = counts.head(limit)
    return {str(key): int(value) for key, value in counts.to_dict().items()}


def _rate(dataframe: pd.DataFrame, column: str, value: str) -> float:
    if column not in dataframe.columns or dataframe.empty:
        return 0.0
    normalized = dataframe[column].fillna("").astype(str).str.lower()
    return float((normalized == value).mean())


def compute_quality_report(annotations: pd.DataFrame) -> dict[str, Any]:
    total = int(len(annotations))
    annotated = int(annotations.get("reformulated_comment", pd.Series(dtype=str)).fillna("").astype(str).ne("").sum())
    return {
        "total_comments": total,
        "annotated_comments": annotated,
        "annotation_rate": annotated / total if total else 0.0,
        "unclear_rates": {field: _rate(annotations, field, "unclear") for field in FIELDS_FOR_RATES},
        "other_rates": {field: _rate(annotations, field, "other") for field in FIELDS_FOR_RATES},
        "source_actor_distribution": _distribution(annotations, "source_actor"),
        "video_distribution": _distribution(annotations, "video_id"),
        "needs_human_review_count": int(
            annotations.get("needs_human_review", pd.Series(dtype=bool)).fillna(False).astype(bool).sum()
        ),
        "top_claims": _distribution(annotations, "main_claim", limit=10),
        "top_frames": _distribution(annotations, "frame_primary", limit=10),
        "top_targets": _distribution(annotations, "target", limit=10),
        "top_tones": _distribution(annotations, "tone", limit=10),
    }


def render_quality_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Quality report",
        "",
        f"- Total comments: {report.get('total_comments', 0)}",
        f"- Annotated comments: {report.get('annotated_comments', 0)}",
        f"- Annotation rate: {report.get('annotation_rate', 0.0):.2%}",
        f"- Needs human review: {report.get('needs_human_review_count', 0)}",
        "",
        "## Unclear rates",
    ]
    for field, rate in report.get("unclear_rates", {}).items():
        lines.append(f"- {field}: {rate:.2%}")
    lines.append("")
    lines.append("## Other rates")
    for field, rate in report.get("other_rates", {}).items():
        lines.append(f"- {field}: {rate:.2%}")
    lines.append("")
    lines.append("## Top claims")
    for claim, count in report.get("top_claims", {}).items():
        lines.append(f"- {claim}: {count}")
    lines.append("")
    return "\n".join(lines)


def write_quality_report(annotations: pd.DataFrame, output_dir: str | Path) -> dict[str, Path]:
    target_dir = ensure_dir(output_dir)
    report = compute_quality_report(annotations)
    json_path = write_json(target_dir / "quality_report.json", report)
    markdown_path = target_dir / "quality_report.md"
    markdown_path.write_text(render_quality_markdown(report), encoding="utf-8")
    return {"quality_json": json_path, "quality_markdown": markdown_path}
