from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


def ensure_dir(path: str | Path) -> Path:
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def short_hash(value: str, size: int = 8) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:size]


def make_run_id(seed: str | None = None) -> str:
    created = utc_now_iso()
    suffix = short_hash(seed or created)
    compact = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"{compact}_{suffix}"


def file_fingerprint(path: str | Path) -> str:
    file_path = Path(path)
    if not file_path.exists():
        return ""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: str | Path, payload: dict[str, Any] | list[Any]) -> Path:
    target = Path(path)
    ensure_dir(target.parent)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return target


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> Path:
    target = Path(path)
    ensure_dir(target.parent)
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            handle.write("\n")
    return target


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def records_to_dataframe(records: list[dict[str, Any]]) -> pd.DataFrame:
    converted: list[dict[str, Any]] = []
    for record in records:
        row: dict[str, Any] = {}
        for key, value in record.items():
            if isinstance(value, (list, dict)):
                row[key] = json.dumps(value, ensure_ascii=False)
            else:
                row[key] = value
        converted.append(row)
    return pd.DataFrame(converted)


def write_csv(path: str | Path, records: list[dict[str, Any]] | pd.DataFrame) -> Path:
    target = Path(path)
    ensure_dir(target.parent)
    if isinstance(records, pd.DataFrame):
        dataframe = records
    else:
        dataframe = records_to_dataframe(records)
    dataframe.to_csv(target, index=False, quoting=csv.QUOTE_MINIMAL)
    return target


def read_table(path: str | Path) -> pd.DataFrame:
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix == ".jsonl":
        return pd.DataFrame(read_jsonl(file_path))
    if suffix == ".json":
        payload = read_json(file_path)
        return pd.DataFrame(payload if isinstance(payload, list) else [payload])
    return pd.read_csv(file_path)


def write_parquet_or_csv(
    dataframe: pd.DataFrame,
    parquet_path: str | Path,
    manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    target = Path(parquet_path)
    ensure_dir(target.parent)
    result: dict[str, Any] = {
        "requested_path": str(target),
        "actual_path": str(target),
        "format": "parquet",
        "rows": int(len(dataframe)),
    }
    try:
        dataframe.to_parquet(target, index=False)
    except Exception as exc:
        csv_path = target.with_suffix(".csv")
        dataframe.to_csv(csv_path, index=False)
        result.update(
            {
                "actual_path": str(csv_path),
                "format": "csv",
                "parquet_error": str(exc),
            }
        )
    if manifest is not None:
        manifest.setdefault("tables", []).append(result)
    return result


def infer_run_id_from_path(path: str | Path) -> str:
    parts = Path(path).parts
    for index, part in enumerate(parts):
        if part in {"raw", "processed", "summaries", "dashboard", "reports"} and index + 1 < len(parts):
            return parts[index + 1]
    return ""
