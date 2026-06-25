from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from observatory.workflows import summarize_run_to_output


def _json_default(value: Any) -> str:
    if isinstance(value, Path):
        return str(value)
    return str(value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create a run summary and Markdown report.")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--video-summaries", required=True)
    parser.add_argument("--daily-summaries", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = summarize_run_to_output(
        annotations_path=args.annotations,
        video_summaries_path=args.video_summaries,
        daily_summaries_path=args.daily_summaries,
        output_dir=args.output_dir,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, default=_json_default))


if __name__ == "__main__":
    main()
