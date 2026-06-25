from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from .taxonomy import DiscourseTaxonomy


LLM_OUTPUT_FIELDS = {
    "date": "",
    "clean_text": "",
    "reformulated_comment": "unclear",
    "summary": "unclear",
    "one_sentence_summary": "unclear",
    "main_claim": "unclear",
    "target": "none",
    "stance": "unclear",
    "macro_frame": "unclear",
    "frame": "unclear",
    "frame_primary": "unclear",
    "argument_family": "unclear",
    "tone": "unclear",
    "rhetorical_register": "unclear",
    "reception_type": "unclear",
    "evidence_quote": "",
    "representative_quote": "",
    "is_attack": False,
    "is_question": False,
    "is_ironic": False,
    "is_uncertain": False,
    "confidence": 0.0,
    "needs_human_review": True,
    "rationale_short": "fallback",
}


@dataclass
class AnnotationResult:
    annotation: dict[str, Any]
    log: dict[str, Any]
    error: dict[str, Any] | None = None


class LLMCache:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.execute(
            """
            CREATE TABLE IF NOT EXISTS llm_cache (
                cache_key TEXT PRIMARY KEY,
                model TEXT NOT NULL,
                prompt_version TEXT NOT NULL,
                comment_id TEXT NOT NULL,
                text_hash TEXT NOT NULL,
                response_json TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        self.connection.commit()

    @staticmethod
    def key(model: str, prompt_version: str, comment_id: str, text_clean: str) -> str:
        payload = f"{model}|{prompt_version}|{comment_id}|{text_clean}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, cache_key: str) -> dict[str, Any] | None:
        row = self.connection.execute(
            "SELECT response_json FROM llm_cache WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
        if not row:
            return None
        return json.loads(row[0])

    def set(
        self,
        cache_key: str,
        model: str,
        prompt_version: str,
        comment_id: str,
        text_clean: str,
        response: dict[str, Any],
    ) -> None:
        text_hash = hashlib.sha256(text_clean.encode("utf-8")).hexdigest()
        self.connection.execute(
            """
            INSERT OR REPLACE INTO llm_cache
            (cache_key, model, prompt_version, comment_id, text_hash, response_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                cache_key,
                model,
                prompt_version,
                comment_id,
                text_hash,
                json.dumps(response, ensure_ascii=False, sort_keys=True),
            ),
        )
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()


def render_prompt(template: str, taxonomy: DiscourseTaxonomy, row: dict[str, Any]) -> str:
    published_at = str(row.get("published_at", ""))
    date = published_at[:10] if len(published_at) >= 10 else ""
    replacements = {
        "{{taxonomy_json}}": taxonomy.as_json(),
        "{{comment_text}}": str(row.get("text_clean") or row.get("text_original") or ""),
        "{{clean_text}}": str(row.get("text_clean") or row.get("text_original") or ""),
        "{{comment_id}}": str(row.get("comment_id", "")),
        "{{video_id}}": str(row.get("video_id", "")),
        "{{date}}": date,
        "{{published_at}}": published_at,
        "{{source_actor}}": str(row.get("source_actor", "")),
        "{{topic}}": str(row.get("topic", "")),
        "{{sequence}}": str(row.get("sequence", "")),
    }
    prompt = template
    for needle, value in replacements.items():
        prompt = prompt.replace(needle, value)
    return prompt


def extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start < 0 or end < start:
            raise
        payload = json.loads(cleaned[start : end + 1])
    if not isinstance(payload, dict):
        raise ValueError("LLM response JSON must be an object")
    return payload


def complete_annotation(payload: dict[str, Any], taxonomy: DiscourseTaxonomy) -> dict[str, Any]:
    completed = dict(LLM_OUTPUT_FIELDS)
    completed.update(payload)
    had_confidence = payload.get("confidence") not in {None, ""}
    had_review_flag = "needs_human_review" in payload
    if completed.get("summary") and completed.get("one_sentence_summary") in {"", "unclear"}:
        completed["one_sentence_summary"] = completed["summary"]
    if completed.get("one_sentence_summary") and completed.get("summary") in {"", "unclear"}:
        completed["summary"] = completed["one_sentence_summary"]
    if completed.get("frame") and completed.get("frame_primary") in {"", "unclear"}:
        completed["frame_primary"] = completed["frame"]
    if completed.get("frame_primary") and completed.get("frame") in {"", "unclear"}:
        completed["frame"] = completed["frame_primary"]
    if completed.get("evidence_quote") and completed.get("representative_quote") in {"", "unclear"}:
        completed["representative_quote"] = completed["evidence_quote"]
    if completed.get("representative_quote") and completed.get("evidence_quote") in {"", "unclear"}:
        completed["evidence_quote"] = completed["representative_quote"]
    if not had_confidence:
        completed["confidence"] = 0.6
    completed["confidence"] = max(0.0, min(1.0, float(completed.get("confidence") or 0.0)))
    if completed.get("reception_type") in {"", "unclear"}:
        completed["reception_type"] = {
            "supportive": "adhesion",
            "hostile": "rejection",
            "ambivalent": "displacement",
        }.get(str(completed.get("stance", "")).lower(), "unclear")
    if not had_review_flag:
        completed["needs_human_review"] = False
    for field in ["is_attack", "is_question", "is_ironic", "is_uncertain", "needs_human_review"]:
        completed[field] = bool(completed.get(field))
    completed = taxonomy.normalize_annotation(completed)
    if completed.get("frame_primary") not in {"", "unclear"}:
        completed["macro_frame"] = completed["frame_primary"]
        completed["frame"] = completed["frame_primary"]
    if completed["confidence"] < 0.45:
        completed["needs_human_review"] = True
        completed["is_uncertain"] = True
    return completed


def fallback_annotation(row: dict[str, Any], reason: str) -> dict[str, Any]:
    text = str(row.get("text_clean") or row.get("text_original") or "")
    payload = dict(LLM_OUTPUT_FIELDS)
    payload.update(
        {
            "clean_text": text,
            "reformulated_comment": text[:280] if text else "unclear",
            "summary": text[:180] if text else "unclear",
            "one_sentence_summary": text[:180] if text else "unclear",
            "evidence_quote": text[:240],
            "representative_quote": text[:240],
            "is_question": "?" in text,
            "is_uncertain": True,
            "needs_human_review": True,
            "rationale_short": reason,
        }
    )
    return payload


def mock_annotate_comment(row: dict[str, Any], taxonomy: DiscourseTaxonomy) -> dict[str, Any]:
    text = str(row.get("text_clean") or row.get("text_original") or "")
    lower = text.lower()
    short_text = text[:240]
    supportive_words = ["bravo", "merci", "enfin", "concret", "soutien", "excellent", "centre"]
    hostile_words = ["nul", "mensonge", "honte", "impossible", "slogans", "incapable", "communication"]
    attack_words = ["menteur", "incapable", "vendu", "attaque", "honte", "demago"]
    ironic_words = ["mdr", "lol", "ironie", "bien sur", "bravo les promesses"]
    question = "?" in text or lower.startswith("question")
    is_attack = any(word in lower for word in attack_words)
    is_ironic = any(word in lower for word in ironic_words)

    if len(lower.strip()) < 8:
        stance = "unclear"
        confidence = 0.3
    elif any(word in lower for word in supportive_words) and not any(word in lower for word in hostile_words):
        stance = "supportive"
        confidence = 0.72
    elif any(word in lower for word in hostile_words):
        stance = "hostile"
        confidence = 0.68
    elif question:
        stance = "ambivalent"
        confidence = 0.62
    else:
        stance = "ambivalent"
        confidence = 0.55

    if any(word in lower for word in ["prix", "salaire", "smic", "inflation", "courses", "carburant", "retraites"]):
        macro_frame = "purchasing_power"
        argument_family = "economic_claim"
    elif any(word in lower for word in ["media", "journaliste", "bfm"]):
        macro_frame = "media_legitimacy"
        argument_family = "media_bias_claim"
    elif any(word in lower for word in ["programme", "financer", "financement", "details", "mesure"]):
        macro_frame = "policy_feasibility"
        argument_family = "policy_detail" if question else "competence_claim"
    elif is_attack:
        macro_frame = "personal_credibility"
        argument_family = "personal_attack"
    else:
        macro_frame = "other"
        argument_family = "other"

    if stance == "supportive":
        tone = "approving"
        reception_type = "adhesion"
    elif is_ironic:
        tone = "ironic"
        reception_type = "irony"
    elif stance == "hostile":
        tone = "critical"
        reception_type = "rejection"
    elif question:
        tone = "neutral"
        reception_type = "factual_objection"
    else:
        tone = "neutral"
        reception_type = "unclear"

    if question:
        register = "question"
    elif is_ironic:
        register = "irony"
    elif is_attack:
        register = "insult"
    elif any(word in lower for word in ["je", "on sent", "je veux"]):
        register = "testimonial"
    else:
        register = "argumentative"

    target = "media" if macro_frame == "media_legitimacy" else "proposal" if macro_frame == "policy_feasibility" else "none"
    main_claim = short_text.rstrip(".!?") or "unclear"
    payload = {
        "clean_text": text,
        "reformulated_comment": short_text or "unclear",
        "summary": main_claim,
        "one_sentence_summary": main_claim,
        "main_claim": main_claim,
        "target": target,
        "stance": stance,
        "macro_frame": macro_frame,
        "frame": macro_frame,
        "frame_primary": macro_frame,
        "argument_family": argument_family,
        "tone": tone,
        "rhetorical_register": register,
        "reception_type": reception_type,
        "evidence_quote": short_text,
        "representative_quote": short_text,
        "is_attack": is_attack,
        "is_question": question,
        "is_ironic": is_ironic,
        "is_uncertain": confidence < 0.5,
        "confidence": confidence,
        "needs_human_review": confidence < 0.5 or stance == "unclear",
        "rationale_short": "mock heuristic annotation",
    }
    return complete_annotation(payload, taxonomy)


def call_openai(prompt: str, model: str) -> str:
    from openai import OpenAI

    client = OpenAI()
    try:
        response = client.responses.create(model=model, input=prompt, temperature=0)
        return response.output_text
    except Exception:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return response.choices[0].message.content or ""


def call_ollama(prompt: str, model: str, host: str | None = None) -> str:
    base_url = (host or os.getenv("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
    response = requests.post(
        f"{base_url}/api/generate",
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0},
        },
        timeout=180,
    )
    response.raise_for_status()
    payload = response.json()
    return str(payload.get("response", ""))


def annotate_comment(
    row: dict[str, Any],
    taxonomy: DiscourseTaxonomy,
    prompt_template: str,
    model: str,
    provider: str = "openai",
    mock: bool = False,
    cache: LLMCache | None = None,
    force_refresh: bool = False,
    prompt_version: str = "comment_annotation_v1",
    max_retries: int = 2,
) -> AnnotationResult:
    comment_id = str(row.get("comment_id", ""))
    text_clean = str(row.get("text_clean") or row.get("text_original") or "")
    base_log = {
        "comment_id": comment_id,
        "video_id": row.get("video_id", ""),
        "provider": "mock" if mock else provider,
        "model": model,
        "cache_hit": False,
    }
    if mock:
        annotation = mock_annotate_comment(row, taxonomy)
        return AnnotationResult(annotation=annotation, log={**base_log, "status": "ok"})

    if provider not in {"openai", "ollama"}:
        reason = f"Unsupported llm provider: {provider}"
        return AnnotationResult(
            annotation=complete_annotation(fallback_annotation(row, reason), taxonomy),
            log={**base_log, "status": "fallback", "error": reason},
            error={**base_log, "error": reason, "raw_response": ""},
        )

    cache_key = LLMCache.key(model, prompt_version, comment_id, text_clean)
    if cache and not force_refresh:
        cached = cache.get(cache_key)
        if cached:
            return AnnotationResult(
                annotation=complete_annotation(cached, taxonomy),
                log={**base_log, "cache_hit": True, "status": "ok"},
            )

    prompt = render_prompt(prompt_template, taxonomy, row)
    raw_response = ""
    last_error = ""
    for attempt in range(max_retries + 1):
        try:
            retry_prompt = prompt
            if attempt:
                retry_prompt += "\n\nRappel: retourne uniquement un objet JSON valide."
            raw_response = call_ollama(retry_prompt, model) if provider == "ollama" else call_openai(retry_prompt, model)
            parsed = extract_json_object(raw_response)
            annotation = complete_annotation(parsed, taxonomy)
            if cache:
                cache.set(cache_key, model, prompt_version, comment_id, text_clean, annotation)
            return AnnotationResult(
                annotation=annotation,
                log={**base_log, "status": "ok", "attempt": attempt + 1},
            )
        except Exception as exc:
            last_error = str(exc)
    fallback = complete_annotation(fallback_annotation(row, f"llm_json_failure: {last_error}"), taxonomy)
    error = {
        **base_log,
        "status": "fallback",
        "error": last_error,
        "raw_response": raw_response,
    }
    return AnnotationResult(annotation=fallback, log=error, error=error)
