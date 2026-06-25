from __future__ import annotations

import hashlib
import html
import re
from typing import Any

import pandas as pd

from .schemas import RAW_COMMENT_COLUMNS


WHITESPACE_RE = re.compile(r"\s+")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"@\w+")


def clean_text(value: Any) -> str:
    text = html.unescape("" if value is None else str(value))
    text = URL_RE.sub("[url]", text)
    text = MENTION_RE.sub("[mention]", text)
    return WHITESPACE_RE.sub(" ", text).strip()


def hash_author(author_value: Any, salt: str = "discursive-observatory-poc") -> str:
    if author_value is None or str(author_value).strip() == "":
        return ""
    digest = hashlib.sha256(f"{salt}:{author_value}".encode("utf-8")).hexdigest()[:16]
    return f"author_{digest}"


def anonymize_comments(dataframe: pd.DataFrame) -> pd.DataFrame:
    if dataframe.empty:
        return pd.DataFrame(columns=RAW_COMMENT_COLUMNS)
    output = dataframe.copy()
    if "author_hash" not in output.columns:
        author_source = output.get("author_channel_id", output.get("author_display_name", ""))
        output["author_hash"] = [hash_author(value) for value in author_source]
    if "text_clean" not in output.columns:
        output["text_clean"] = output["text_original"].map(clean_text)
    for forbidden in ["author_display_name", "author_channel_id", "author_profile_image_url"]:
        if forbidden in output.columns:
            output = output.drop(columns=[forbidden])
    output = output.drop_duplicates(subset=["comment_id"], keep="first")
    for column in RAW_COMMENT_COLUMNS:
        if column not in output.columns:
            output[column] = ""
    return output[RAW_COMMENT_COLUMNS]
