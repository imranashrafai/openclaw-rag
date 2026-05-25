from __future__ import annotations

import logging
import os
import re
import unicodedata
import time
from typing import Any

from backend.config.qdrant_client import COLLECTION_NAME, get_qdrant_client, is_qdrant_alive
from backend.retrieval.local_store import load_local_docs, local_store_state, searchable_text

logger = logging.getLogger(__name__)

try:
    from rank_bm25 import BM25Okapi  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    BM25Okapi = None

bm25_instance = None
sources: list[dict[str, Any]] = []
corpus_tokens: list[list[str]] = []
bm25_state = None
bm25_last_built_at = 0.0
BM25_REFRESH_SECONDS = int(os.getenv("BM25_REFRESH_SECONDS", "60"))


class _EmptyBM25:
    def get_scores(self, tokens):
        return []


class _FallbackBM25:
    def __init__(self, corpus):
        self.corpus = corpus

    def get_scores(self, tokens):
        token_set = set(tokens)
        scores = []
        for doc in self.corpus:
            doc_set = set(doc)
            if not doc_set or not token_set:
                scores.append(0.0)
                continue
            overlap = len(token_set & doc_set)
            scores.append(overlap / max(len(token_set), 1))
        return scores


def tokenize(text):
    safe = unicodedata.normalize("NFKC", str(text or ""))
    safe = safe.encode("utf-8", "ignore").decode("utf-8", "ignore")
    return re.findall(r"\w+", safe.lower())


def _load_documents_from_qdrant():
    if not is_qdrant_alive():
        return []

    try:
        client = get_qdrant_client()
        points = []
        offset = None
        while True:
            batch, offset = client.scroll(
                collection_name=COLLECTION_NAME,
                limit=1000,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            if not batch:
                break
            points.extend(batch)
            if offset is None:
                break
    except Exception as exc:
        logger.warning("BM25 fallback: qdrant scroll failed for %s: %s", COLLECTION_NAME, exc)
        return []

    docs = []
    for p in points:
        payload = getattr(p, "payload", {}) or {}
        text = payload.get("text", "")
        if not text:
            continue
        docs.append(
            {
                "text": text,
                "source": payload.get("source", "unknown"),
                "title": payload.get("title", ""),
                "type": payload.get("type", "unknown"),
                "payload": payload,
            }
        )
    return docs


def _current_state() -> tuple[Any, ...]:
    return (
        is_qdrant_alive(recheck=False),
        local_store_state(),
    )


def build_bm25_index():
    global bm25_instance, sources, corpus_tokens, bm25_state, bm25_last_built_at

    sources.clear()
    corpus_tokens.clear()

    documents = _load_documents_from_qdrant()
    source_origin = "qdrant"
    if not documents:
        documents = [
            {
                "text": doc["text"],
                "source": doc["source"],
                "title": doc["title"],
                "type": doc["type"],
                "payload": doc,
            }
            for doc in load_local_docs()
        ]
        source_origin = "local jsonl"

    for doc in documents:
        text = searchable_text(doc)
        if not text:
            continue
        sources.append(doc)
        corpus_tokens.append(tokenize(text))

    if not corpus_tokens:
        bm25_instance = _EmptyBM25()
        return bm25_instance

    if BM25Okapi is not None:
        bm25_instance = BM25Okapi(corpus_tokens)
    else:
        bm25_instance = _FallbackBM25(corpus_tokens)

    logger.info(
        "BM25 index built with %s documents from %s",
        len(sources),
        source_origin,
    )
    bm25_state = _current_state()
    bm25_last_built_at = time.time()
    return bm25_instance


def get_bm25():
    global bm25_instance
    current_state = _current_state()
    if bm25_instance is None or bm25_state != current_state or (time.time() - bm25_last_built_at) >= BM25_REFRESH_SECONDS:
        build_bm25_index()
    return bm25_instance


def get_sources():
    return sources
