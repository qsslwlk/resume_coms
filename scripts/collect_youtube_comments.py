from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from observatory.workflows import collect_to_output


def _json_default(value: Any) -> str:
    if isinstance(value, Path):
        return str(value)
    return str(value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Collect and anonymize YouTube comments.")
    parser.add_argument("--video-registry", required=True)
    parser.add_argument("--output-dir", default="outputs/raw")
    parser.add_argument("--max-comments-per-video", type=int, default=100)
    parser.add_argument("--include-replies", action="store_true")
    parser.add_argument("--mock", action="store_true", help="Generate deterministic sample comments without YouTube API.")
    parser.add_argument("--run-id", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = collect_to_output(
        video_registry=args.video_registry,
        output_dir=args.output_dir,
        max_comments_per_video=args.max_comments_per_video,
        mock=args.mock,
        include_replies=args.include_replies,
        run_id=args.run_id,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, default=_json_default))


if __name__ == "__main__":
    main()
