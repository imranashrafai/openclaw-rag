import hashlib
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

from backend.retrieval.search import search as vector_search
from backend.retrieval.bm25_index import get_bm25, sources as bm25_sources, tokenize


# -------------------------
# BM25 SEARCH
# -------------------------
def bm25_search(query: str, top_k: int = 10):
    bm25 = get_bm25()

    tokens = tokenize(query)
    scores = bm25.get_scores(tokens)

    ranked = sorted(
        enumerate(scores),
        key=lambda x: x[1],
        reverse=True
    )[:top_k]

    results = []

    if not bm25_sources:
        return results

    max_score = max((float(score) for _, score in ranked), default=0.0)
    if max_score <= 0.0:
        max_score = 1.0

    for idx, score in ranked:
        if idx >= len(bm25_sources):
            continue

        source_item = bm25_sources[idx]
        text = source_item.get("text", "")
        source = source_item.get("source", "unknown")
        payload = source_item.get("payload", {}) or {}

        results.append({
            "id": str(uuid4()),
            "text": text,
            "source": source,
            "score": min(max(float(score) / max_score, 0.0), 1.0),
            "payload": payload | {"text": text, "source": source}
        })

    return results


# -------------------------
# SAFE NORMALIZATION (VECTOR DB FIXED)
# -------------------------
def normalize_vector_results(vector_results):
    normalized = []

    for r in vector_results:

        if isinstance(r, dict):
            payload = r.get("payload", {}) or {}
            rid = r.get("id", str(uuid4()))
            score = float(r.get("score", 0.0))

        else:
            payload = getattr(r, "payload", {}) or {}
            rid = getattr(r, "id", str(uuid4()))
            score = float(getattr(r, "score", 0.0))

        normalized.append({
            "id": str(rid),
            "text": payload.get("text", ""),
            "source": payload.get("source", "unknown"),
            "score": score,
            "payload": payload
        })

    return normalized


def _canonical_doc_key(result):
    payload = result.get("payload") or {}
    candidate_id = payload.get("id") or payload.get("doc_id") or result.get("id")
    if candidate_id:
        return f"id:{candidate_id}"

    text = str(payload.get("text") or result.get("text") or "")
    title = str(payload.get("title") or result.get("title") or "")
    source = str(payload.get("source") or result.get("source") or "")
    fingerprint = hashlib.md5(f"{source}|{title}|{text[:1000]}".encode("utf-8")).hexdigest()
    return f"hash:{fingerprint}"


# -------------------------
# SIMPLE BOOST (NO HARD RULES)
# -------------------------
def compute_boost(text: str, query: str) -> float:
    q_tokens = query.lower().split()
    lower = text.lower()
    boost = 0.0

    for token in q_tokens:
        if token and token in lower:
            boost += 0.05

    if "stack trace" in lower or "traceback" in lower:
        boost += 0.15
    if "error" in lower or "exception" in lower or "crash" in lower:
        boost += 0.1
    if "/" in text and "." in text:
        boost += 0.05

    return boost


# -------------------------
# HYBRID SEARCH (FINAL ENGINE)
# -------------------------
def _normalize_score(score: float, max_score: float) -> float:
    if max_score <= 0:
        return 0.0
    return min(max(score / max_score, 0.0), 1.0)


def hybrid_search(query: str, sources=None, top_k: int = 5, rerank_k: int = 10):
    with ThreadPoolExecutor(max_workers=2) as executor:
        vector_future = executor.submit(vector_search, query, sources, rerank_k)
        bm25_future = executor.submit(bm25_search, query, rerank_k)

        try:
            vector_results = normalize_vector_results(vector_future.result())
        except Exception:
            vector_results = []

        try:
            bm25_results = bm25_future.result()
        except Exception:
            bm25_results = []

    max_vector = max((float(r.get("score", 0.0)) for r in vector_results), default=0.0)
    max_bm25 = max((float(r.get("score", 0.0)) for r in bm25_results), default=0.0)
    fused = {}

    def _upsert(result, modality: str, normalized_score: float):
        payload = result.get("payload") or {}
        key = _canonical_doc_key(result)
        source = payload.get("source") or result.get("source") or "unknown"
        if sources and not any(token in str(source).lower() for token in {str(s).lower() for s in sources}):
            return

        existing = fused.get(key)
        if not existing:
            existing = {
                "id": payload.get("id") or payload.get("doc_id") or result.get("id") or key,
                "text": result.get("text", payload.get("text", "")),
                "source": source,
                "payload": dict(payload) if payload else {},
                "_vector_score": 0.0,
                "_bm25_score": 0.0,
            }
            fused[key] = existing

        if payload:
            existing["payload"] = {**existing.get("payload", {}), **payload}
        existing["payload"]["text"] = existing.get("payload", {}).get("text") or result.get("text", "")
        existing["payload"]["source"] = source
        existing["text"] = existing["payload"].get("text", existing.get("text", ""))
        existing["source"] = source

        if modality == "vector":
            existing["_vector_score"] = max(existing.get("_vector_score", 0.0), normalized_score)
        else:
            existing["_bm25_score"] = max(existing.get("_bm25_score", 0.0), normalized_score)

    for result in vector_results:
        _upsert(result, "vector", _normalize_score(float(result.get("score", 0.0)), max_vector))
    for result in bm25_results:
        _upsert(result, "bm25", _normalize_score(float(result.get("score", 0.0)), max_bm25))

    final_results = []
    for result in fused.values():
        vector_score = float(result.pop("_vector_score", 0.0))
        bm25_score = float(result.pop("_bm25_score", 0.0))
        if vector_score > 0.0 and bm25_score > 0.0:
            final_score = (0.6 * vector_score) + (0.4 * bm25_score)
        else:
            final_score = vector_score if vector_score > 0.0 else bm25_score

        final_score = min(max(final_score, 0.0), 1.0)
        result["score"] = final_score

        if final_score >= 0.25:
            final_results.append(result)

    return sorted(
        final_results,
        key=lambda item: (
            -float(item.get("score", 0.0)),
            str(item.get("id", "")),
            str(item.get("source", "")),
        ),
    )[:top_k]
