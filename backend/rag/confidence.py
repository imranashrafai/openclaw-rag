from __future__ import annotations

import statistics
from typing import Any

from backend.rag.rerank import _tokenize


def compute_confidence(query: str, results: list[dict[str, Any]]) -> float:
    if not results:
        return 0.0

    scores = [min(max(float(result.get("rerank_score", result.get("score", 0.0))), 0.0), 1.0) for result in results]
    if not scores:
        return 0.0

    avg_score = sum(scores) / len(scores)
    max_score = max(scores)
    score_variance = statistics.pvariance(scores) if len(scores) > 1 else 0.0

    total_tokens = 0
    total_chars = 0
    for result in results:
        payload = result.get("payload") or {}
        text = str(payload.get("body") or payload.get("text") or result.get("text") or "")
        total_tokens += len(_tokenize(text))
        total_chars += len(text.strip())

    context_density = min(max(total_tokens / max(len(results) * 120, 1), total_chars / max(len(results) * 600, 1)), 1.0)

    if avg_score < 0.3:
        return round(min(avg_score * 0.9, 0.39), 4)

    confidence = 0.0
    confidence += 0.50 * avg_score
    confidence += 0.25 * max_score
    confidence += 0.25 * context_density

    if score_variance < 0.002 and 0.3 <= avg_score <= 0.7:
        confidence *= 0.8

    if max_score < 0.85:
        confidence = min(confidence, 0.5)

    if max_score > 0.85:
        confidence = min(confidence, 1.0)

    return round(min(max(confidence, 0.0), 1.0), 4)
