from __future__ import annotations

import os
from collections.abc import Iterable
from typing import Any

import pandas as pd
import requests

from .anonymization import anonymize_comments, clean_text, hash_author
from .config import VideoConfig


MOCK_COMMENT_TEMPLATES = [
    "Enfin quelqu'un parle des prix et des salaires, c'est concret.",
    "Promesse impossible a financer, on a deja entendu ca.",
    "La journaliste coupe toujours la parole, le cadrage media est biaise.",
    "Je veux voir les details sur le SMIC et les retraites avant d'y croire.",
    "Bravo pour cette sequence, ca remet le pouvoir d'achat au centre.",
    "Encore des slogans, aucune solution credible.",
    "Question simple: comment vous financez cette mesure ?",
    "Le sujet des courses et du carburant parle a tout le monde.",
    "Attaquer l'adversaire ne suffit pas, il faut un programme.",
    "On sent surtout une operation de communication.",
]


def build_mock_comments(
    videos: Iterable[VideoConfig],
    run_id: str,
    max_comments_per_video: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for video in videos:
        limit = video.max_comments_per_run or max_comments_per_video
        limit = min(limit, max_comments_per_video)
        for index in range(limit):
            template = MOCK_COMMENT_TEMPLATES[index % len(MOCK_COMMENT_TEMPLATES)]
            comment_id = f"mock_{video.video_id}_{index + 1:04d}"
            author_seed = f"{video.video_id}:{index % 7}"
            rows.append(
                {
                    "run_id": run_id,
                    "comment_id": comment_id,
                    "video_id": video.video_id,
                    "source_actor": video.source_actor,
                    "topic": video.topic,
                    "sequence": video.sequence,
                    "video_label": video.label,
                    "published_at": f"2026-06-{(index % 3) + 23:02d}T12:{index % 60:02d}:00Z",
                    "like_count": index % 11,
                    "author_hash": hash_author(author_seed),
                    "text_original": template,
                    "text_clean": clean_text(template),
                }
            )
    return anonymize_comments(pd.DataFrame(rows))


def fetch_youtube_comments_for_video(
    video: VideoConfig,
    run_id: str,
    max_comments: int,
    api_key: str | None = None,
    include_replies: bool = False,
) -> pd.DataFrame:
    key = api_key or os.getenv("YOUTUBE_API_KEY")
    if not key:
        raise RuntimeError("YOUTUBE_API_KEY is required unless --mock is used")

    endpoint = "https://www.googleapis.com/youtube/v3/commentThreads"
    remaining = max_comments
    page_token: str | None = None
    rows: list[dict[str, Any]] = []
    while remaining > 0:
        params: dict[str, Any] = {
            "part": "snippet,replies" if include_replies else "snippet",
            "videoId": video.video_id,
            "maxResults": min(100, remaining),
            "textFormat": "plainText",
            "order": "relevance",
            "key": key,
        }
        if page_token:
            params["pageToken"] = page_token
        response = requests.get(endpoint, params=params, timeout=30)
        response.raise_for_status()
        payload = response.json()
        for item in payload.get("items", []):
            snippet = item.get("snippet", {}).get("topLevelComment", {}).get("snippet", {})
            text = snippet.get("textDisplay") or snippet.get("textOriginal") or ""
            author = snippet.get("authorChannelId", {}).get("value") or snippet.get("authorDisplayName", "")
            rows.append(
                {
                    "run_id": run_id,
                    "comment_id": item.get("snippet", {}).get("topLevelComment", {}).get("id", item.get("id", "")),
                    "video_id": video.video_id,
                    "source_actor": video.source_actor,
                    "topic": video.topic,
                    "sequence": video.sequence,
                    "video_label": video.label,
                    "published_at": snippet.get("publishedAt", ""),
                    "like_count": snippet.get("likeCount", 0),
                    "author_hash": hash_author(author),
                    "text_original": clean_text(text),
                    "text_clean": clean_text(text),
                }
            )
            remaining -= 1
            if remaining <= 0:
                break
        page_token = payload.get("nextPageToken")
        if not page_token:
            break
    return anonymize_comments(pd.DataFrame(rows))


def collect_comments(
    videos: Iterable[VideoConfig],
    run_id: str,
    max_comments_per_video: int,
    mock: bool = False,
    include_replies: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    video_list = list(videos)
    if mock:
        comments = build_mock_comments(video_list, run_id, max_comments_per_video)
    else:
        frames = [
            fetch_youtube_comments_for_video(
                video,
                run_id=run_id,
                max_comments=min(video.max_comments_per_run or max_comments_per_video, max_comments_per_video),
                include_replies=include_replies,
            )
            for video in video_list
        ]
        comments = anonymize_comments(pd.concat(frames, ignore_index=True) if frames else pd.DataFrame())
    metadata = pd.DataFrame([video.as_metadata_row() for video in video_list])
    metadata["run_id"] = run_id
    metadata["n_comments_collected"] = metadata["video_id"].map(comments["video_id"].value_counts()).fillna(0).astype(int)
    return comments, metadata
