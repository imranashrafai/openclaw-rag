import logging
import time
from typing import Any

from backend.core.redis_client import get_cache, set_cache
from backend.rag.confidence import compute_confidence
from backend.rag.context_builder import build_context
from backend.rag.prompt import build_prompt
from backend.rag.query_understanding import classify_query, is_greeting, is_technical_query, rewrite_query
from backend.rag.rerank import dedupe_results, rerank
from backend.rag.retrieve import retrieve
from backend.rag.sources import get_sources
from backend.rag.spec import retrieval_cache_key, rewrite_cache_key

logger = logging.getLogger(__name__)
VECTOR_TOP_K = 20
FINAL_TOP_K = 5
REWRITE_TTL = 60 * 60 * 24
RETRIEVAL_TTL = 60 * 60 * 24 * 7


def _estimate_tokens(text: str) -> int:
    return max(1, int(len(text.split()) * 1.3))


def prepare_rag(query: str, search_fn=None) -> dict[str, Any]:
    start = time.time()
    query_type = classify_query(query)
    technical_query = is_technical_query(query)
    rewrite_key = rewrite_cache_key(query)
    cached_rewrite = get_cache(rewrite_key)
    if isinstance(cached_rewrite, str) and cached_rewrite:
        rewritten_query = cached_rewrite
        rewrite_cache_hit = True
    else:
        rewritten_query = rewrite_query(query)
        rewrite_cache_hit = False
        set_cache(rewrite_key, rewritten_query, ttl=REWRITE_TTL)

    sources = get_sources(query_type)

    retrieval_query = rewritten_query or query
    retrieval_key = retrieval_cache_key(retrieval_query, sources)
    cached_results = get_cache(retrieval_key)
    if isinstance(cached_results, list) and cached_results:
        results = cached_results
        retrieval_cache_hit = True
    else:
        retrieval_start = time.time()
        if is_greeting(query):
            results = []
            retrieval_cache_hit = False
            retrieval_latency_ms = 0
        elif technical_query and len(query.split()) <= 5:
            retrieval_top_k = 2
            retrieval_rerank_k = 3
            results = retrieve(
                retrieval_query,
                sources=sources,
                search_fn=search_fn,
                top_k=retrieval_top_k,
                rerank_k=retrieval_rerank_k,
            )
            retrieval_cache_hit = False
            retrieval_latency_ms = int((time.time() - retrieval_start) * 1000)
            set_cache(retrieval_key, results, ttl=RETRIEVAL_TTL)
        elif not technical_query:
            retrieval_top_k = 1
            retrieval_rerank_k = 3
            results = retrieve(
                retrieval_query,
                sources=sources,
                search_fn=search_fn,
                top_k=retrieval_top_k,
                rerank_k=retrieval_rerank_k,
            )
            retrieval_cache_hit = False
            retrieval_latency_ms = int((time.time() - retrieval_start) * 1000)
            set_cache(retrieval_key, results, ttl=RETRIEVAL_TTL)
        else:
            retrieval_top_k = FINAL_TOP_K
            retrieval_rerank_k = VECTOR_TOP_K
            results = retrieve(
                retrieval_query,
                sources=sources,
                search_fn=search_fn,
                top_k=retrieval_top_k,
                rerank_k=retrieval_rerank_k,
            )
            retrieval_cache_hit = False
            retrieval_latency_ms = int((time.time() - retrieval_start) * 1000)
            set_cache(retrieval_key, results, ttl=RETRIEVAL_TTL)
    if retrieval_cache_hit:
        retrieval_latency_ms = 0

    deduped = dedupe_results(results)
    reranked = rerank(query, deduped, rerank_k=FINAL_TOP_K)
    scores = [float(result.get("rerank_score", result.get("score", 0.0))) for result in reranked]
    avg_score = sum(scores) / max(len(scores), 1)
    top_score = max(scores) if scores else 0.0
    context = build_context(reranked, query=query, confidence=0.0 if not scores else min(1.0, avg_score))
    messages = build_prompt(context, query, query_type)
    confidence = compute_confidence(query, reranked)
    final_token_estimate = _estimate_tokens(context)

    latency_ms = int((time.time() - start) * 1000)

    sources_seen = []
    for result in reranked:
        payload = result.get("payload") or {}
        source = payload.get("source") or result.get("source") or "unknown"
        if source not in sources_seen:
            sources_seen.append(source)

    meaningful_context = bool(context.strip())
    used_docs_count = context.count("[DOC]")
    low_confidence = (not meaningful_context) or (len(reranked) > 0 and (avg_score < 0.3 or top_score < 0.4))

    return {
        "query": query,
        "query_type": query_type,
        "rewritten_query": rewritten_query,
        "retrieval_query": retrieval_query,
        "results": reranked,
        "context": context,
        "messages": messages,
        "confidence": confidence,
        "latency_ms": latency_ms,
        "retrieval_latency_ms": retrieval_latency_ms,
        "retrieved_docs_count": len(results),
        "reranked_docs_count": len(reranked),
        "final_token_estimate": final_token_estimate,
        "retrieval_count": used_docs_count,
        "sources": sources_seen,
        "low_confidence": low_confidence,
        "rewrite_cache_hit": rewrite_cache_hit,
        "retrieval_cache_hit": retrieval_cache_hit,
    }


def run_rag(query: str, search_fn=None) -> dict[str, Any]:
    return prepare_rag(query, search_fn=search_fn)
