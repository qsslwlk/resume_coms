from __future__ import annotations

from collections import Counter
from typing import Any

import pandas as pd

from .schemas import UNCERTAIN_VALUES


def _safe_str(value: Any) -> str:
    if value is None:
        return ""
    if pd.isna(value):
        return ""
    return str(value)


def _value_counts(dataframe: pd.DataFrame, column: str, limit: int = 5, keep_uncertain: bool = False) -> list[dict[str, Any]]:
    if column not in dataframe.columns or dataframe.empty:
        return []
    values = [_safe_str(value).strip() for value in dataframe[column].tolist()]
    if not keep_uncertain:
        values = [value for value in values if value.lower() not in UNCERTAIN_VALUES]
    counts = Counter(value for value in values if value)
    return [{"value": value, "count": count} for value, count in counts.most_common(limit)]


def _mode(dataframe: pd.DataFrame, column: str, default: str = "unclear") -> str:
    counts = _value_counts(dataframe, column, limit=1, keep_uncertain=True)
    return counts[0]["value"] if counts else default


def _representative_quotes(dataframe: pd.DataFrame, limit: int = 5) -> list[dict[str, str]]:
    if dataframe.empty:
        return []
    ranked = dataframe.copy()
    if "confidence" in ranked.columns:
        ranked["_confidence_sort"] = pd.to_numeric(ranked["confidence"], errors="coerce").fillna(0.0)
    else:
        ranked["_confidence_sort"] = 0.0
    if "like_count" in ranked.columns:
        ranked["_like_sort"] = pd.to_numeric(ranked["like_count"], errors="coerce").fillna(0.0)
    else:
        ranked["_like_sort"] = 0.0
    ranked = ranked.sort_values(["_confidence_sort", "_like_sort"], ascending=False)
    quotes: list[dict[str, str]] = []
    for _, row in ranked.head(limit).iterrows():
        quote = _safe_str(row.get("representative_quote")) or _safe_str(row.get("text_original"))
        quotes.append(
            {
                "comment_id": _safe_str(row.get("comment_id")),
                "video_id": _safe_str(row.get("video_id")),
                "source_actor": _safe_str(row.get("source_actor")),
                "quote": quote[:280],
                "why_representative": "High-confidence example selected from the dominant annotated patterns.",
            }
        )
    return quotes


def _patterns_for_stance(dataframe: pd.DataFrame, stance: str) -> list[dict[str, Any]]:
    subset = dataframe[dataframe.get("stance", "") == stance] if "stance" in dataframe.columns else dataframe.iloc[0:0]
    patterns: list[dict[str, Any]] = []
    for item in _value_counts(subset, "main_claim", limit=5):
        patterns.append({"claim": item["value"], "count": item["count"]})
    return patterns


def _minority_signals(dataframe: pd.DataFrame, column: str, limit: int = 5) -> list[dict[str, Any]]:
    if dataframe.empty or column not in dataframe.columns:
        return []
    n_comments = len(dataframe)
    signals = []
    for item in _value_counts(dataframe, column, limit=20):
        ratio = item["count"] / max(n_comments, 1)
        if 0 < ratio <= 0.35:
            signals.append({"value": item["value"], "count": item["count"], "share": round(ratio, 3)})
    return signals[:limit]


def summarize_annotations_by_video(annotations: pd.DataFrame, video_metadata: pd.DataFrame | None = None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if annotations.empty:
        return records
    metadata = video_metadata.set_index("video_id").to_dict("index") if video_metadata is not None and not video_metadata.empty else {}
    for video_id, group in annotations.groupby("video_id", dropna=False):
        meta = metadata.get(video_id, {})
        n_comments = int(len(group))
        top_frames = _value_counts(group, "frame_primary", limit=5)
        top_claims = _value_counts(group, "main_claim", limit=5)
        top_targets = _value_counts(group, "target", limit=5)
        top_tones = _value_counts(group, "tone", limit=5)
        dominant_reception = _mode(group, "reception_type")
        attack_subset = group[group.get("is_attack", False).astype(bool)] if "is_attack" in group.columns else group.iloc[0:0]
        uncertainties = group[group.get("needs_human_review", False).astype(bool)] if "needs_human_review" in group.columns else group.iloc[0:0]
        summary = (
            f"{n_comments} comments analyzed. Dominant reception: {dominant_reception}. "
            f"Top frame: {top_frames[0]['value'] if top_frames else 'unclear'}. "
            f"Top tone: {top_tones[0]['value'] if top_tones else 'unclear'}."
        )
        records.append(
            {
                "run_id": _mode(group, "run_id", ""),
                "video_id": video_id,
                "source_actor": _safe_str(group["source_actor"].iloc[0]) if "source_actor" in group else _safe_str(meta.get("source_actor")),
                "topic": _safe_str(group["topic"].iloc[0]) if "topic" in group else _safe_str(meta.get("topic")),
                "sequence": _safe_str(group["sequence"].iloc[0]) if "sequence" in group else _safe_str(meta.get("sequence")),
                "video_label": _safe_str(group["video_label"].iloc[0]) if "video_label" in group else _safe_str(meta.get("label")),
                "n_comments": n_comments,
                "dominant_reception": dominant_reception,
                "summary": summary,
                "top_claims": top_claims,
                "top_frames": top_frames,
                "top_targets": top_targets,
                "top_tones": top_tones,
                "main_supportive_patterns": _patterns_for_stance(group, "supportive"),
                "main_hostile_patterns": _patterns_for_stance(group, "hostile"),
                "minority_views": _minority_signals(group, "main_claim"),
                "unexpected_reactions": _minority_signals(group, "reception_type"),
                "emerging_attacks": _value_counts(attack_subset, "target", limit=5),
                "representative_quotes": _representative_quotes(group, limit=5),
                "uncertainties": [
                    {
                        "comment_id": _safe_str(row.get("comment_id")),
                        "reason": _safe_str(row.get("rationale_short")) or "needs_human_review",
                    }
                    for _, row in uncertainties.head(10).iterrows()
                ],
                "risk_of_overinterpretation": (
                    "This video-level summary describes public YouTube comments only; it is not representative "
                    "of the electorate or general public opinion."
                ),
            }
        )
    return records


def summarize_annotations_by_day(annotations: pd.DataFrame) -> list[dict[str, Any]]:
    if annotations.empty:
        return []
    data = annotations.copy()
    data["date"] = pd.to_datetime(data["published_at"], errors="coerce", utc=True).dt.strftime("%Y-%m-%d")
    data["date"] = data["date"].fillna("unknown")
    records: list[dict[str, Any]] = []
    for date, group in data.groupby("date", dropna=False):
        n_comments = int(len(group))
        source_distribution = {
            key: int(value) for key, value in group["source_actor"].value_counts(dropna=False).to_dict().items()
        } if "source_actor" in group else {}
        top_frames = _value_counts(group, "frame_primary", limit=5)
        top_claims = _value_counts(group, "main_claim", limit=5)
        attacks = group[group.get("is_attack", False).astype(bool)] if "is_attack" in group.columns else group.iloc[0:0]
        records.append(
            {
                "run_id": _mode(group, "run_id", ""),
                "date": date,
                "n_comments": n_comments,
                "source_distribution": source_distribution,
                "summary": (
                    f"{n_comments} comments observed on {date}. "
                    f"Dominant frame: {top_frames[0]['value'] if top_frames else 'unclear'}."
                ),
                "dominant_topics": _value_counts(group, "topic", limit=5),
                "dominant_frames": top_frames,
                "rising_or_visible_claims": top_claims,
                "attacks_or_negative_patterns": _value_counts(attacks, "target", limit=5),
                "cross_source_patterns": _value_counts(group, "main_claim", limit=5),
                "minority_signals": _minority_signals(group, "frame_primary"),
                "representative_quotes": _representative_quotes(group, limit=5),
                "uncertainties": _value_counts(group[group.get("needs_human_review", False).astype(bool)], "rationale_short", limit=5)
                if "needs_human_review" in group.columns
                else [],
            }
        )
    return records


def build_run_summary(
    annotations: pd.DataFrame,
    video_summaries: list[dict[str, Any]],
    daily_summaries: list[dict[str, Any]],
) -> dict[str, Any]:
    run_id = _mode(annotations, "run_id", "")
    n_comments = int(len(annotations))
    n_videos = int(annotations["video_id"].nunique()) if "video_id" in annotations else 0
    return {
        "run_id": run_id,
        "corpus": {
            "n_videos": n_videos,
            "n_comments": n_comments,
            "source_actor_distribution": {
                str(key): int(value)
                for key, value in annotations.get("source_actor", pd.Series(dtype=str)).value_counts().to_dict().items()
            },
            "topic_distribution": {
                str(key): int(value)
                for key, value in annotations.get("topic", pd.Series(dtype=str)).value_counts().to_dict().items()
            },
            "sequence_distribution": {
                str(key): int(value)
                for key, value in annotations.get("sequence", pd.Series(dtype=str)).value_counts().to_dict().items()
            },
        },
        "executive_summary": (
            f"The run analyzes {n_comments} public YouTube comments across {n_videos} videos. "
            f"Dominant frames include {', '.join(item['value'] for item in _value_counts(annotations, 'frame_primary', 3)) or 'unclear'}. "
            f"Dominant tones include {', '.join(item['value'] for item in _value_counts(annotations, 'tone', 3)) or 'unclear'}. "
            "Findings are descriptive, traceable, and require human validation."
        ),
        "dominant": {
            "frames": _value_counts(annotations, "frame_primary", limit=8),
            "claims": _value_counts(annotations, "main_claim", limit=8),
            "tones": _value_counts(annotations, "tone", limit=8),
            "targets": _value_counts(annotations, "target", limit=8),
        },
        "emerging_or_visible": {
            "minority_frames": _minority_signals(annotations, "frame_primary", limit=8),
            "attacks": _value_counts(
                annotations[annotations.get("is_attack", False).astype(bool)]
                if "is_attack" in annotations.columns
                else annotations.iloc[0:0],
                "target",
                limit=8,
            ),
            "uncertain_claims": _value_counts(
                annotations[annotations.get("needs_human_review", False).astype(bool)]
                if "needs_human_review" in annotations.columns
                else annotations.iloc[0:0],
                "main_claim",
                limit=8,
            ),
        },
        "video_summaries": video_summaries,
        "daily_summaries": daily_summaries,
        "representative_quotes": _representative_quotes(annotations, limit=10),
        "human_review_points": [
            {
                "comment_id": _safe_str(row.get("comment_id")),
                "video_id": _safe_str(row.get("video_id")),
                "claim": _safe_str(row.get("main_claim")),
                "reason": _safe_str(row.get("rationale_short")) or "needs_human_review",
            }
            for _, row in (
                annotations[annotations.get("needs_human_review", False).astype(bool)]
                if "needs_human_review" in annotations.columns
                else annotations.iloc[0:0]
            ).head(20).iterrows()
        ],
        "limits": [
            "YouTube comments are not representative of the electorate.",
            "The system analyzes public reception traces, not general public opinion.",
            "The system must not be used for individual scoring.",
            "The system must not infer sensitive attributes.",
            "The system must not produce personalized persuasion recommendations.",
            "The results require human reading and validation.",
            "LLM categories are uncertain interpretation aids, not causal proof.",
        ],
    }


def compare_annotation_runs(current: pd.DataFrame, previous: pd.DataFrame) -> dict[str, Any]:
    def count_map(frame: pd.DataFrame, column: str) -> dict[str, int]:
        return {str(k): int(v) for k, v in frame.get(column, pd.Series(dtype=str)).value_counts().to_dict().items()}

    comparison: dict[str, Any] = {"metrics": {}}
    for column in ["frame_primary", "main_claim", "tone", "source_actor", "video_id"]:
        current_counts = count_map(current, column)
        previous_counts = count_map(previous, column)
        all_values = sorted(set(current_counts) | set(previous_counts))
        comparison["metrics"][column] = [
            {
                "value": value,
                "current": current_counts.get(value, 0),
                "previous": previous_counts.get(value, 0),
                "delta": current_counts.get(value, 0) - previous_counts.get(value, 0),
            }
            for value in all_values
        ]
    current_claims = set(count_map(current, "main_claim"))
    previous_claims = set(count_map(previous, "main_claim"))
    comparison["new_claims"] = sorted(current_claims - previous_claims)
    comparison["disappeared_claims"] = sorted(previous_claims - current_claims)
    return comparison
