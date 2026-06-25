from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from observatory.workflows import dashboard_to_output


def _json_default(value: Any) -> str:
    if isinstance(value, Path):
        return str(value)
    return str(value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build dashboard-ready tables.")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--video-summaries", required=True)
    parser.add_argument("--daily-summaries", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--report-path", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = dashboard_to_output(
        annotations_csv=args.annotations,
        video_summaries_csv=args.video_summaries,
        daily_summaries_csv=args.daily_summaries,
        output_dir=args.output_dir,
        report_path=args.report_path,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, default=_json_default))


if __name__ == "__main__":
    main()
