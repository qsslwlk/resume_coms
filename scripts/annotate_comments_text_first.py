from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from observatory.workflows import annotate_to_output


def _json_default(value: Any) -> str:
    if isinstance(value, Path):
        return str(value)
    return str(value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Annotate anonymized comments with text-first fields.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--taxonomy", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--llm-provider", default="openai")
    parser.add_argument("--model", default="gpt-4.1-mini")
    parser.add_argument("--annotation-schema", choices=["v1", "v2"], default="v1")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--force-refresh", action="store_true")
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--cache", default="outputs/cache/llm_cache.sqlite")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = annotate_to_output(
        input_path=args.input,
        taxonomy_path=args.taxonomy,
        output_dir=args.output_dir,
        llm_provider=args.llm_provider,
        model=args.model,
        mock=args.mock,
        force_refresh=args.force_refresh,
        prompt_path=args.prompt,
        cache_path=args.cache,
        annotation_schema=args.annotation_schema,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, default=_json_default))


if __name__ == "__main__":
    main()
