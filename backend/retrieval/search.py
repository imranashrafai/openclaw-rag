from __future__ import annotations

import logging
from functools import lru_cache

from backend.config.qdrant_client import COLLECTION_NAME, get_qdrant_client, is_qdrant_alive
from backend.embeddings.embedder import embed, embeddings_are_real
logger = logging.getLogger(__name__)


def _vector_preview(vector, limit: int = 8):
    try:
        return [round(float(value), 4) for value in vector[:limit]]
    except Exception:
        return []


@lru_cache(maxsize=2048)
def _cached_embed(query: str):
    return tuple(embed(query))


def search(query: str, sources=None, top_k: int = 15):
    try:
        vector = list(_cached_embed(query))
        logger.debug(
            "vector search query=%r collection=%s dim=%s preview=%s",
            query,
            COLLECTION_NAME,
            len(vector) if hasattr(vector, "__len__") else "unknown",
            _vector_preview(vector),
        )

        if not embeddings_are_real():
            logger.warning("Vector search disabled because embeddings are not real for %s", COLLECTION_NAME)
            results = []
        elif is_qdrant_alive():
            client = get_qdrant_client()
            results = client.query_points(
                collection_name=COLLECTION_NAME,
                query=vector,
                limit=max(top_k * 3, top_k),
            ).points
        else:
            logger.info("Qdrant unavailable; skipping vector lookup for %s", COLLECTION_NAME)
            results = []
    except Exception as exc:
        logger.warning("Vector search failed for %s: %s", COLLECTION_NAME, exc)
        results = []

    normalized = []

    for r in results:
        payload = getattr(r, "payload", {}) or {}

        normalized.append({
            "id": str(r.id),
            "score": float(getattr(r, "score", 0.0)),
            "text": payload.get("text", ""),
            "source": payload.get("source", "unknown"),
            "payload": payload,
        })

    if sources:
        source_set = {str(s).lower() for s in sources}
        normalized = [
            r for r in normalized
            if any(token in str(r["source"]).lower() for token in source_set)
        ]

    normalized = [r for r in normalized if r["score"] > 0.0]

    logger.debug(
        "vector search results query=%r hits=%s top_sources=%s",
        query,
        len(normalized),
        [r.get("source") for r in normalized[:3]],
    )

    return normalized[:top_k]
