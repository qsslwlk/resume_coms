from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from observatory.workflows import run_pipeline


def _json_default(value: Any) -> str:
    if isinstance(value, Path):
        return str(value)
    return str(value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the full text-first observatory POC pipeline.")
    parser.add_argument("--video-registry", required=True)
    parser.add_argument("--taxonomy", required=True)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--llm-provider", default="openai")
    parser.add_argument("--model", default="gpt-4.1-mini")
    parser.add_argument("--annotation-schema", choices=["v1", "v2"], default="v1")
    parser.add_argument("--max-comments-per-video", type=int, default=100)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--skip-collection", action="store_true")
    parser.add_argument("--raw-comments", default=None)
    parser.add_argument("--force-refresh", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = run_pipeline(
        video_registry=args.video_registry,
        taxonomy_path=args.taxonomy,
        output_dir=args.output_dir,
        llm_provider=args.llm_provider,
        model=args.model,
        max_comments_per_video=args.max_comments_per_video,
        mock=args.mock,
        skip_collection=args.skip_collection,
        raw_comments=args.raw_comments,
        force_refresh=args.force_refresh,
        annotation_schema=args.annotation_schema,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, default=_json_default))


if __name__ == "__main__":
    main()
