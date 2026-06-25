from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .aggregation import (
    build_run_summary,
    compare_annotation_runs,
    summarize_annotations_by_day,
    summarize_annotations_by_video,
)
from .config import load_video_registry
from .io import (
    ensure_dir,
    file_fingerprint,
    infer_run_id_from_path,
    make_run_id,
    read_jsonl,
    read_table,
    utc_now_iso,
    write_csv,
    write_json,
    write_jsonl,
)
from .llm_client import LLMCache, annotate_comment
from .quality import write_quality_report
from .reporting import build_dashboard_tables, render_weekly_report, write_run_report
from .schemas import ANNOTATION_FIELDS
from .taxonomy import DiscourseTaxonomy
from .youtube import collect_comments


DEFAULT_PROMPT_PATH = Path("config/llm_prompts/comment_annotation_prompt.txt")
STRUCTURED_SUMMARY_PROMPT_PATH = Path("config/llm_prompts/comment_structured_summary_prompt.txt")


def collect_to_output(
    video_registry: str | Path,
    output_dir: str | Path,
    max_comments_per_video: int = 100,
    mock: bool = False,
    include_replies: bool = False,
    run_id: str | None = None,
) -> dict[str, Any]:
    registry_path = Path(video_registry)
    videos = load_video_registry(registry_path)
    actual_run_id = run_id or make_run_id(file_fingerprint(registry_path))
    target_dir = ensure_dir(Path(output_dir) / actual_run_id)
    comments, metadata = collect_comments(
        videos,
        run_id=actual_run_id,
        max_comments_per_video=max_comments_per_video,
        mock=mock,
        include_replies=include_replies,
    )
    raw_path = write_csv(target_dir / "youtube_comments_raw.csv", comments)
    anonymized_path = write_csv(target_dir / "youtube_comments_raw_anonymized.csv", comments)
    metadata_path = write_csv(target_dir / "video_metadata.csv", metadata)
    manifest = {
        "run_id": actual_run_id,
        "created_at_utc": utc_now_iso(),
        "collector": "mock_youtube_comments" if mock else "youtube_data_api_v3",
        "video_registry_file": str(registry_path),
        "requested_video_ids": [video.video_id for video in videos],
        "max_comments_per_video": max_comments_per_video,
        "include_replies": include_replies,
        "stats": {
            "comments_rows": int(len(comments)),
            "metadata_rows": int(len(metadata)),
        },
        "fingerprint": file_fingerprint(registry_path),
    }
    manifest_path = write_json(target_dir / "raw_collection_manifest.json", manifest)
    return {
        "run_id": actual_run_id,
        "raw_dir": target_dir,
        "raw_comments": raw_path,
        "anonymized_comments": anonymized_path,
        "video_metadata": metadata_path,
        "manifest": manifest_path,
    }


def _metadata_from_row(row: dict[str, Any]) -> dict[str, Any]:
    published_at = str(row.get("published_at", ""))
    date = published_at[:10] if len(published_at) >= 10 else str(row.get("date", ""))
    return {
        "run_id": row.get("run_id", ""),
        "comment_id": row.get("comment_id", ""),
        "video_id": row.get("video_id", ""),
        "date": date,
        "source_actor": row.get("source_actor", ""),
        "topic": row.get("topic", ""),
        "sequence": row.get("sequence", ""),
        "video_label": row.get("video_label", ""),
        "published_at": row.get("published_at", ""),
        "like_count": row.get("like_count", 0),
        "text_original": row.get("text_original", ""),
        "text_clean": row.get("text_clean", ""),
        "clean_text": row.get("text_clean", ""),
    }


def annotate_to_output(
    input_path: str | Path,
    taxonomy_path: str | Path,
    output_dir: str | Path,
    llm_provider: str = "openai",
    model: str = "gpt-4.1-mini",
    mock: bool = False,
    force_refresh: bool = False,
    prompt_path: str | Path | None = None,
    cache_path: str | Path = "outputs/cache/llm_cache.sqlite",
    annotation_schema: str = "v1",
) -> dict[str, Any]:
    input_file = Path(input_path)
    target_dir = ensure_dir(output_dir)
    annotations_df = pd.read_csv(input_file)
    effective_model = "llama3.1" if llm_provider == "ollama" and model == "gpt-4.1-mini" else model
    effective_prompt_path = Path(
        prompt_path
        or (STRUCTURED_SUMMARY_PROMPT_PATH if annotation_schema == "v2" else DEFAULT_PROMPT_PATH)
    )
    run_id = (
        str(annotations_df["run_id"].dropna().iloc[0])
        if "run_id" in annotations_df.columns and not annotations_df.empty
        else infer_run_id_from_path(input_file)
    )
    taxonomy = DiscourseTaxonomy.load(taxonomy_path)
    prompt_template = effective_prompt_path.read_text(encoding="utf-8")
    cache = None if mock else LLMCache(cache_path)
    records: list[dict[str, Any]] = []
    logs: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    try:
        for row in annotations_df.to_dict("records"):
            row["run_id"] = row.get("run_id") or run_id
            result = annotate_comment(
                row=row,
                taxonomy=taxonomy,
                prompt_template=prompt_template,
                model=effective_model,
                provider=llm_provider,
                mock=mock,
                cache=cache,
                force_refresh=force_refresh,
                prompt_version=f"comment_annotation_{annotation_schema}",
            )
            record = _metadata_from_row(row)
            record.update(result.annotation)
            for field in ANNOTATION_FIELDS:
                record.setdefault(field, "")
            records.append(record)
            logs.append(result.log)
            if result.error:
                errors.append(result.error)
    finally:
        if cache:
            cache.close()

    jsonl_path = write_jsonl(target_dir / "comment_annotations.jsonl", records)
    csv_path = write_csv(target_dir / "comment_annotations.csv", records)
    logs_path = write_jsonl(target_dir / "annotation_logs.jsonl", logs)
    errors_path = write_jsonl(target_dir / "llm_errors.jsonl", errors)
    manifest = {
        "run_id": run_id,
        "created_at_utc": utc_now_iso(),
        "input_file": str(input_file),
        "taxonomy_file": str(taxonomy_path),
        "prompt_file": str(effective_prompt_path),
        "annotation_schema": annotation_schema,
        "llm_provider": "mock" if mock else llm_provider,
        "model": effective_model,
        "force_refresh": force_refresh,
        "n_input_rows": int(len(annotations_df)),
        "n_annotations": len(records),
        "n_errors": len(errors),
        "cache_path": "" if mock else str(cache_path),
    }
    manifest_path = write_json(target_dir / "annotation_manifest.json", manifest)
    quality_paths = write_quality_report(pd.DataFrame(records), target_dir)
    return {
        "run_id": run_id,
        "processed_dir": target_dir,
        "annotations_jsonl": jsonl_path,
        "annotations_csv": csv_path,
        "logs": logs_path,
        "errors": errors_path,
        "manifest": manifest_path,
        **quality_paths,
    }


def summarize_video_to_output(
    annotations_path: str | Path,
    video_metadata_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    target_dir = ensure_dir(output_dir)
    annotations = read_table(annotations_path)
    metadata = read_table(video_metadata_path) if Path(video_metadata_path).exists() else pd.DataFrame()
    records = summarize_annotations_by_video(annotations, metadata)
    jsonl_path = write_jsonl(target_dir / "video_summaries.jsonl", records)
    csv_path = write_csv(target_dir / "video_summaries.csv", records)
    return {"video_summaries_jsonl": jsonl_path, "video_summaries_csv": csv_path, "records": records}


def summarize_day_to_output(annotations_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    target_dir = ensure_dir(output_dir)
    annotations = read_table(annotations_path)
    records = summarize_annotations_by_day(annotations)
    jsonl_path = write_jsonl(target_dir / "daily_summaries.jsonl", records)
    csv_path = write_csv(target_dir / "daily_summaries.csv", records)
    return {"daily_summaries_jsonl": jsonl_path, "daily_summaries_csv": csv_path, "records": records}


def summarize_run_to_output(
    annotations_path: str | Path,
    video_summaries_path: str | Path,
    daily_summaries_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    annotations = read_table(annotations_path)
    video_summaries = read_jsonl(video_summaries_path)
    daily_summaries = read_jsonl(daily_summaries_path)
    run_summary = build_run_summary(annotations, video_summaries, daily_summaries)
    report_paths = write_run_report(output_dir, run_summary)
    return {"run_summary": run_summary, **report_paths}


def dashboard_to_output(
    annotations_csv: str | Path,
    video_summaries_csv: str | Path,
    daily_summaries_csv: str | Path,
    output_dir: str | Path,
    report_path: str | Path | None = None,
) -> dict[str, Any]:
    annotations = pd.read_csv(annotations_csv)
    video_summaries = pd.read_csv(video_summaries_csv)
    daily_summaries = pd.read_csv(daily_summaries_csv)
    return build_dashboard_tables(annotations, video_summaries, daily_summaries, output_dir, report_path)


def compare_runs_to_output(
    current_run_path: str | Path,
    previous_run_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    target_dir = ensure_dir(output_dir)
    current = read_table(current_run_path)
    previous = read_table(previous_run_path)
    comparison = compare_annotation_runs(current, previous)
    json_path = write_json(target_dir / "run_comparison.json", comparison)
    lines = ["# Run comparison", ""]
    for metric, rows in comparison["metrics"].items():
        lines.extend([f"## {metric}", ""])
        for row in sorted(rows, key=lambda item: abs(item["delta"]), reverse=True)[:10]:
            lines.append(
                f"- {row['value']}: current={row['current']}, previous={row['previous']}, delta={row['delta']}"
            )
        lines.append("")
    lines.extend(["## New claims", ""])
    lines.extend(f"- {claim}" for claim in comparison.get("new_claims", [])[:20])
    lines.extend(["", "## Disappeared claims", ""])
    lines.extend(f"- {claim}" for claim in comparison.get("disappeared_claims", [])[:20])
    markdown_path = target_dir / "run_comparison.md"
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"comparison_json": json_path, "comparison_markdown": markdown_path, "comparison": comparison}


def run_pipeline(
    video_registry: str | Path,
    taxonomy_path: str | Path,
    output_dir: str | Path,
    llm_provider: str = "openai",
    model: str = "gpt-4.1-mini",
    max_comments_per_video: int = 100,
    mock: bool = False,
    skip_collection: bool = False,
    raw_comments: str | Path | None = None,
    force_refresh: bool = False,
    annotation_schema: str = "v1",
) -> dict[str, Any]:
    output_root = Path(output_dir)
    if skip_collection:
        if raw_comments is None:
            raise ValueError("--raw-comments is required with --skip-collection")
        raw_comments_path = Path(raw_comments)
        raw_frame = pd.read_csv(raw_comments_path)
        run_id = (
            str(raw_frame["run_id"].dropna().iloc[0])
            if "run_id" in raw_frame.columns and not raw_frame.empty
            else infer_run_id_from_path(raw_comments_path) or make_run_id()
        )
        raw_dir = raw_comments_path.parent
        metadata_path = raw_dir / "video_metadata.csv"
        if not metadata_path.exists():
            videos = load_video_registry(video_registry)
            metadata = pd.DataFrame([video.as_metadata_row() for video in videos])
            metadata["run_id"] = run_id
            metadata_path = write_csv(raw_dir / "video_metadata.csv", metadata)
        collection = {
            "run_id": run_id,
            "raw_dir": raw_dir,
            "anonymized_comments": raw_comments_path,
            "video_metadata": metadata_path,
        }
    else:
        collection = collect_to_output(
            video_registry=video_registry,
            output_dir=output_root / "raw",
            max_comments_per_video=max_comments_per_video,
            mock=mock,
        )
        run_id = collection["run_id"]

    processed_dir = output_root / "processed" / run_id
    summaries_dir = output_root / "summaries" / run_id
    reports_dir = output_root / "reports" / run_id
    dashboard_dir = output_root / "dashboard" / run_id
    annotation = annotate_to_output(
        input_path=collection["anonymized_comments"],
        taxonomy_path=taxonomy_path,
        output_dir=processed_dir,
        llm_provider=llm_provider,
        model=model,
        mock=mock,
        force_refresh=force_refresh,
        cache_path=output_root / "cache" / "llm_cache.sqlite",
        annotation_schema=annotation_schema,
    )
    video_summary = summarize_video_to_output(
        annotations_path=annotation["annotations_jsonl"],
        video_metadata_path=collection["video_metadata"],
        output_dir=summaries_dir,
    )
    daily_summary = summarize_day_to_output(annotation["annotations_jsonl"], summaries_dir)
    run_report = summarize_run_to_output(
        annotations_path=annotation["annotations_jsonl"],
        video_summaries_path=video_summary["video_summaries_jsonl"],
        daily_summaries_path=daily_summary["daily_summaries_jsonl"],
        output_dir=reports_dir,
    )
    dashboard = dashboard_to_output(
        annotations_csv=annotation["annotations_csv"],
        video_summaries_csv=video_summary["video_summaries_csv"],
        daily_summaries_csv=daily_summary["daily_summaries_csv"],
        output_dir=dashboard_dir,
        report_path=run_report["report_markdown"],
    )
    return {
        "run_id": run_id,
        "collection": collection,
        "annotation": annotation,
        "video_summary": video_summary,
        "daily_summary": daily_summary,
        "run_report": run_report,
        "dashboard": dashboard,
    }
