from __future__ import annotations

import json
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from backend.embeddings.embedder import embed

logger = logging.getLogger(__name__)

LOCAL_DOC_PATHS = (
    Path("data/github/openclaw_github.jsonl"),
    Path("data/reddit/openclaw_reddit.jsonl"),
)
_LOCAL_DOC_CACHE: list[dict[str, Any]] = []
_LOCAL_DOC_STATE: tuple[tuple[str, int, int], ...] = ()


def _normalize_doc(doc: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": doc.get("id", ""),
        "source": doc.get("source", "unknown"),
        "type": doc.get("type", "discussion"),
        "title": doc.get("title", ""),
        "text": doc.get("text", ""),
        "tags": doc.get("tags", []) or [],
        "repo": doc.get("repo", "OpenClaw/OpenClaw"),
        "url": doc.get("url", ""),
        "severity_score": float(doc.get("severity_score", 0.0) or 0.0),
    }


def searchable_text(doc: dict[str, Any]) -> str:
    tags = " ".join(doc.get("tags", []) or [])
    labels = " ".join(doc.get("labels", []) or [])
    parts = [
        str(doc.get("title", "") or ""),
        str(doc.get("body", "") or ""),
        str(doc.get("text", "") or ""),
        str(doc.get("repo", "") or ""),
        str(doc.get("source", "") or ""),
        str(doc.get("state", "") or ""),
        tags,
        labels,
    ]
    return "\n".join(part for part in parts if part).strip()


def _current_local_state() -> tuple[tuple[str, int, int], ...]:
    state = []
    for path in LOCAL_DOC_PATHS:
        try:
            stat = path.stat()
            state.append((str(path), int(stat.st_mtime_ns), int(stat.st_size)))
        except OSError:
            state.append((str(path), 0, 0))
    return tuple(state)


def _load_local_docs_uncached() -> list[dict[str, Any]]:
    docs: list[dict[str, Any]] = []

    for path in LOCAL_DOC_PATHS:
        if not path.exists():
            continue
        try:
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        docs.append(_normalize_doc(json.loads(line)))
                    except json.JSONDecodeError:
                        continue
        except OSError as exc:
            logger.warning("Failed to load local docs from %s: %s", path, exc)

    return docs


def load_local_docs(force_reload: bool = False) -> list[dict[str, Any]]:
    global _LOCAL_DOC_CACHE, _LOCAL_DOC_STATE

    current_state = _current_local_state()
    if force_reload or current_state != _LOCAL_DOC_STATE:
        _LOCAL_DOC_CACHE = _load_local_docs_uncached()
        _LOCAL_DOC_STATE = current_state
        doc_vector.cache_clear()

    return _LOCAL_DOC_CACHE


def local_store_state() -> tuple[tuple[str, int, int], ...]:
    return _current_local_state()


@lru_cache(maxsize=2048)
def doc_vector(doc_id: str, text: str):
    return tuple(embed(text))


def _cosine_similarity(lhs, rhs) -> float:
    if not lhs or not rhs:
        return 0.0
    dot = sum(a * b for a, b in zip(lhs, rhs))
    lhs_norm = sum(a * a for a in lhs) ** 0.5
    rhs_norm = sum(b * b for b in rhs) ** 0.5
    if lhs_norm <= 0 or rhs_norm <= 0:
        return 0.0
    return dot / (lhs_norm * rhs_norm)


def search_local_docs(query: str, top_k: int = 10) -> list[dict[str, Any]]:
    docs = load_local_docs()
    if not docs:
        return []

    query_vector = tuple(embed(query))
    results: list[dict[str, Any]] = []

    for doc in docs:
        vector = doc_vector(doc["id"], searchable_text(doc))
        score = _cosine_similarity(query_vector, vector)
        if score <= 0.0:
            continue

        payload = dict(doc)
        payload["text"] = doc.get("text", "")
        results.append({
            "id": doc["id"],
            "score": float(score),
            "text": doc.get("text", ""),
            "source": doc.get("source", "unknown"),
            "payload": payload,
        })

    results.sort(key=lambda item: item["score"], reverse=True)
    return results[:top_k]
