from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


REQUIRED_VIDEO_FIELDS = {"video_id", "source_actor", "sequence", "topic", "label", "active"}


@dataclass(frozen=True)
class VideoConfig:
    video_id: str
    source_actor: str
    sequence: str
    topic: str
    label: str
    active: bool
    video_url: str | None = None
    channel_label: str | None = None
    max_comments_per_run: int | None = None
    notes: str | None = None

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> "VideoConfig":
        missing = REQUIRED_VIDEO_FIELDS - set(data)
        if missing:
            missing_list = ", ".join(sorted(missing))
            raise ValueError(f"Video registry entry is missing required fields: {missing_list}")
        return cls(
            video_id=str(data["video_id"]),
            source_actor=str(data["source_actor"]),
            sequence=str(data["sequence"]),
            topic=str(data["topic"]),
            label=str(data["label"]),
            active=bool(data["active"]),
            video_url=data.get("video_url"),
            channel_label=data.get("channel_label"),
            max_comments_per_run=int(data["max_comments_per_run"])
            if data.get("max_comments_per_run") is not None
            else None,
            notes=data.get("notes"),
        )

    def as_metadata_row(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "video_url": self.video_url or "",
            "source_actor": self.source_actor,
            "channel_label": self.channel_label or "",
            "sequence": self.sequence,
            "topic": self.topic,
            "label": self.label,
            "active": self.active,
            "max_comments_per_run": self.max_comments_per_run or "",
            "notes": self.notes or "",
        }


def load_video_registry(path: str | Path, active_only: bool = True) -> list[VideoConfig]:
    registry_path = Path(path)
    with registry_path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    videos = payload.get("videos", [])
    if not isinstance(videos, list):
        raise ValueError("video_registry.yml must contain a top-level 'videos' list")
    parsed = [VideoConfig.from_mapping(item) for item in videos]
    if active_only:
        parsed = [video for video in parsed if video.active]
    if not parsed:
        raise ValueError("No active videos found in registry")
    return parsed
