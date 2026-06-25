from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .io import ensure_dir, write_json, write_parquet_or_csv


def _format_count_items(items: list[dict[str, Any]]) -> str:
    if not items:
        return "- unclear"
    return "\n".join(f"- {item.get('value')}: {item.get('count')}" for item in items)


def _format_distribution(distribution: dict[str, int]) -> str:
    if not distribution:
        return "- none"
    return "\n".join(f"- {key}: {value}" for key, value in distribution.items())


def render_weekly_report(run_summary: dict[str, Any]) -> str:
    run_id = run_summary.get("run_id", "")
    corpus = run_summary.get("corpus", {})
    dominant = run_summary.get("dominant", {})
    emerging = run_summary.get("emerging_or_visible", {})
    video_summaries = run_summary.get("video_summaries", [])
    quotes = run_summary.get("representative_quotes", [])
    review_points = run_summary.get("human_review_points", [])
    limits = run_summary.get("limits", [])

    lines = [
        f"# Observatoire de reception discursive - Run {run_id}",
        "",
        "## 1. Corpus analyse",
        f"- Nombre de videos: {corpus.get('n_videos', 0)}",
        f"- Nombre de commentaires: {corpus.get('n_comments', 0)}",
        "- Repartition par source_actor:",
        _format_distribution(corpus.get("source_actor_distribution", {})),
        "- Repartition par topic:",
        _format_distribution(corpus.get("topic_distribution", {})),
        "- Repartition par sequence:",
        _format_distribution(corpus.get("sequence_distribution", {})),
        "",
        "## 2. Synthese executive",
        run_summary.get("executive_summary", ""),
        "",
        "## 3. Ce qui domine",
        "Frames:",
        _format_count_items(dominant.get("frames", [])),
        "",
        "Claims:",
        _format_count_items(dominant.get("claims", [])),
        "",
        "Tones:",
        _format_count_items(dominant.get("tones", [])),
        "",
        "Cibles:",
        _format_count_items(dominant.get("targets", [])),
        "",
        "## 4. Ce qui change ou emerge",
        "Signaux minoritaires visibles:",
        _format_count_items(emerging.get("minority_frames", [])),
        "",
        "Attaques ou patterns negatifs:",
        _format_count_items(emerging.get("attacks", [])),
        "",
        "Claims incertains a verifier:",
        _format_count_items(emerging.get("uncertain_claims", [])),
        "",
        "## 5. Reception par video",
    ]
    for summary in video_summaries:
        lines.extend(
            [
                f"### {summary.get('video_label') or summary.get('video_id')}",
                f"- video_id: {summary.get('video_id')}",
                f"- source_actor: {summary.get('source_actor')}",
                f"- commentaires: {summary.get('n_comments')}",
                f"- reception dominante: {summary.get('dominant_reception')}",
                f"- synthese: {summary.get('summary')}",
                "- citations representatives:",
            ]
        )
        for quote in summary.get("representative_quotes", [])[:3]:
            lines.append(
                f"  - {quote.get('comment_id')} ({quote.get('video_id')}, {quote.get('source_actor')}): "
                f"\"{quote.get('quote')}\""
            )
    lines.extend(
        [
            "",
            "## 6. Reception par source",
            _format_distribution(corpus.get("source_actor_distribution", {})),
            "",
            "## 7. Arguments repris, rejetes ou deplaces",
            _format_count_items(dominant.get("claims", [])),
            "",
            "## 8. Citations representatives",
        ]
    )
    for quote in quotes:
        lines.append(
            f"- {quote.get('comment_id')} ({quote.get('video_id')}, {quote.get('source_actor')}): "
            f"\"{quote.get('quote')}\""
        )
    lines.extend(["", "## 9. Limites"])
    for limit in limits:
        lines.append(f"- {limit}")
    lines.extend(["", "## 10. Points a verifier humainement"])
    if not review_points:
        lines.append("- Aucun point prioritaire detecte par les heuristiques.")
    for point in review_points:
        lines.append(
            f"- {point.get('comment_id')} ({point.get('video_id')}): {point.get('claim')} "
            f"[{point.get('reason')}]"
        )
    lines.append("")
    return "\n".join(lines)


def write_run_report(output_dir: str | Path, run_summary: dict[str, Any]) -> dict[str, Path]:
    target_dir = ensure_dir(output_dir)
    summary_path = write_json(target_dir / "run_summary.json", run_summary)
    markdown = render_weekly_report(run_summary)
    markdown_path = target_dir / "weekly_discursive_report.md"
    markdown_path.write_text(markdown, encoding="utf-8")
    return {"summary_json": summary_path, "report_markdown": markdown_path}


def build_dashboard_tables(
    annotations: pd.DataFrame,
    video_summaries: pd.DataFrame,
    daily_summaries: pd.DataFrame,
    output_dir: str | Path,
    report_path: str | Path | None = None,
) -> dict[str, Any]:
    target_dir = ensure_dir(output_dir)
    manifest: dict[str, Any] = {"dashboard_dir": str(target_dir), "tables": []}
    write_parquet_or_csv(annotations, target_dir / "comments.parquet", manifest)
    write_parquet_or_csv(video_summaries, target_dir / "video_summary.parquet", manifest)
    write_parquet_or_csv(daily_summaries, target_dir / "daily_summary.parquet", manifest)

    def counts(frame: pd.DataFrame, column: str, count_name: str) -> pd.DataFrame:
        if column not in frame.columns:
            return pd.DataFrame(columns=[column, count_name])
        return frame[column].fillna("unclear").value_counts().reset_index(name=count_name).rename(columns={"index": column})

    write_parquet_or_csv(counts(annotations, "frame_primary", "n_comments"), target_dir / "frame_counts.parquet", manifest)
    write_parquet_or_csv(counts(annotations, "main_claim", "n_comments"), target_dir / "claim_counts.parquet", manifest)
    write_parquet_or_csv(counts(annotations, "source_actor", "n_comments"), target_dir / "source_actor_counts.parquet", manifest)

    quality_rows = []
    for column in ["stance", "frame_primary", "tone", "rhetorical_register", "reception_type"]:
        if column in annotations.columns and len(annotations):
            values = annotations[column].fillna("").astype(str).str.lower()
            quality_rows.append(
                {
                    "field": column,
                    "unclear_rate": float((values == "unclear").mean()),
                    "other_rate": float((values == "other").mean()),
                }
            )
    write_parquet_or_csv(pd.DataFrame(quality_rows), target_dir / "quality_metrics.parquet", manifest)

    latest = {
        "latest_run_id": target_dir.name,
        "dashboard_dir": str(target_dir),
        "report_path": str(report_path or ""),
        "table_manifest": manifest,
    }
    latest_path = target_dir.parent / "latest_run.json"
    latest_path.write_text(json.dumps(latest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest_path = target_dir / "dashboard_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return latest
