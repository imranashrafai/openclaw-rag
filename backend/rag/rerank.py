from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timezone
from typing import Any

from backend.rag.query_understanding import classify_query

logger = logging.getLogger(__name__)


def _tokenize(text: str) -> set[str]:
    return {token for token in "".join(ch.lower() if ch.isalnum() else " " for ch in text).split() if token}


def _parse_timestamp(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        if isinstance(value, (int, float)):
            return float(value)
        text = str(value).replace("Z", "+00:00")
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return None


def _doc_fingerprint(doc: dict[str, Any]) -> str:
    payload = doc.get("payload") or {}
    source = str(payload.get("source") or doc.get("source") or "")
    title = str(payload.get("title") or doc.get("title") or "")
    text = str(payload.get("text") or doc.get("text") or "")
    body = str(payload.get("body") or doc.get("body") or "")
    fingerprint = f"{source}|{title}|{body[:200]}|{text[:500]}"
    return hashlib.md5(fingerprint.encode("utf-8")).hexdigest()


def dedupe_results(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen = set()
    deduped = []

    for result in results:
        key = result.get("id") or _doc_fingerprint(result)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(result)

    return deduped


def _source_priority(source: str, query_type: str) -> float:
    source = source.lower()
    if "github" in source:
        return 0.22 if query_type != "general_knowledge" else 0.16
    if "reddit" in source:
        return 0.14 if query_type != "general_knowledge" else 0.12
    return 0.05


def _recency_boost(payload: dict[str, Any]) -> float:
    ts = _parse_timestamp(payload.get("created_at") or payload.get("created_utc"))
    if ts is None:
        return 0.0
    age_days = max((datetime.now(timezone.utc).timestamp() - ts) / 86400.0, 0.0)
    if age_days <= 7:
        return 0.12
    if age_days <= 30:
        return 0.08
    if age_days <= 180:
        return 0.04
    return 0.0


def _keyword_overlap_score(query_tokens: set[str], text: str) -> float:
    if not query_tokens:
        return 0.0
    text_tokens = _tokenize(text)
    if not text_tokens:
        return 0.0
    overlap = len(query_tokens & text_tokens)
    return min(overlap / max(len(query_tokens), 1), 1.0)


def _title_boost(query_tokens: set[str], title: str) -> float:
    if not title:
        return 0.0
    title_tokens = _tokenize(title)
    if not title_tokens:
        return 0.0
    overlap = len(query_tokens & title_tokens)
    if overlap == 0:
        return 0.0
    return min(0.12 + (0.04 * overlap), 0.24)


def score_result(query: str, result: dict[str, Any]) -> float:
    payload = result.get("payload") or {}
    query_type = classify_query(query)
    query_tokens = _tokenize(query)
    text = str(payload.get("text") or result.get("text") or "")
    title = str(payload.get("title") or result.get("title") or "")
    base_score = float(result.get("score", 0.0))

    score = 0.0
    score += min(base_score, 1.0) * 0.5
    score += _keyword_overlap_score(query_tokens, text) * 0.35
    score += _title_boost(query_tokens, title)
    score += _source_priority(str(payload.get("source") or result.get("source") or ""), query_type)
    score += _recency_boost(payload) if query_type != "general_knowledge" else _recency_boost(payload) * 0.7

    if "github" in str(payload.get("source") or result.get("source") or "").lower() and query_type != "general_knowledge":
        score += 0.05

    return round(min(score, 1.0), 6)


def rerank_results(query: str, results: list[dict[str, Any]], rerank_k: int = 5) -> list[dict[str, Any]]:
    ranked = []

    for result in dedupe_results(results):
        copied = dict(result)
        copied["rerank_score"] = score_result(query, copied)
        ranked.append(copied)

    ranked.sort(key=lambda item: item.get("rerank_score", 0.0), reverse=True)
    logger.debug("reranked %s docs to %s", len(results), len(ranked[:rerank_k]))
    return ranked[:rerank_k]


def rerank(query, results, rerank_k: int = 5):
    return rerank_results(query, results, rerank_k=rerank_k)
