import logging
import time

from backend.core.redis_client import get_cache, set_cache
from backend.llm.qwen_client import llm_available, llm_status, stream_qwen
from backend.rag.fallback_answer import build_grounded_fallback_answer
from backend.rag.rag_core import prepare_rag
from backend.rag.spec import final_cache_key

logger = logging.getLogger(__name__)
LOW_CONFIDENCE_ANSWER = "low confidence answer"


def _safe_get_cache(key: str):
    try:
        return get_cache(key)
    except Exception as exc:
        logger.warning("cache get failed for %s: %s", key, exc)
        return None


def _safe_set_cache(key: str, value, ttl: int):
    try:
        set_cache(key, value, ttl=ttl)
    except Exception as exc:
        logger.warning("cache set failed for %s: %s", key, exc)


def _stream_cached_answer(answer: str):
    chunk_size = 64
    for index in range(0, len(answer), chunk_size):
        yield answer[index:index + chunk_size]


def stream_answer(query, search_fn=None):
    start = time.time()
    cache_key = final_cache_key(query)
    cached = _safe_get_cache(cache_key)

    if cached and cached.get("answer"):
        logger.info(
            "rag_stream latency_ms=%s cache_hit=%s retrieved_docs_count=%s reranked_docs_count=%s final_token_estimate=%s retrieval_latency_ms=%s llm_latency_ms=%s confidence=%s query_type=%s",
            int((time.time() - start) * 1000),
            True,
            cached.get("retrieved_docs_count"),
            cached.get("reranked_docs_count"),
            cached.get("final_token_estimate"),
            cached.get("retrieval_latency_ms"),
            cached.get("llm_latency_ms"),
            cached.get("confidence"),
            cached.get("query_type"),
        )
        for token in _stream_cached_answer(cached["answer"]):
            yield token, cached.get("sources", [])
        return

    prepared = prepare_rag(query, search_fn=search_fn)
    messages = prepared["messages"]

    if prepared["low_confidence"]:
        answer = LOW_CONFIDENCE_ANSWER
        logger.info(
            "rag_stream latency_ms=%s cache_hit=%s retrieved_docs_count=%s reranked_docs_count=%s final_token_estimate=%s retrieval_latency_ms=%s llm_latency_ms=%s confidence=%s query_type=%s generation_status=%s",
            int((time.time() - start) * 1000),
            False,
            prepared["retrieved_docs_count"],
            prepared["reranked_docs_count"],
            prepared["final_token_estimate"],
            prepared["retrieval_latency_ms"],
            0,
            prepared["confidence"],
            prepared["query_type"],
            "low_confidence_retrieval",
        )
        yield answer, prepared["sources"]
        return

    if not llm_available():
        answer = build_grounded_fallback_answer(prepared)
        _safe_set_cache(
            cache_key,
            {
                "answer": answer,
                "sources": prepared["sources"],
                "rewritten_query": prepared["rewritten_query"],
                "query_type": prepared["query_type"],
                "confidence": prepared["confidence"],
                "retrieval_count": prepared["retrieval_count"],
                "retrieved_docs_count": prepared["retrieved_docs_count"],
                "reranked_docs_count": prepared["reranked_docs_count"],
                "final_token_estimate": prepared["final_token_estimate"],
                "retrieval_latency_ms": prepared["retrieval_latency_ms"],
                "llm_latency_ms": 0,
                "cache_hit": False,
                "low_confidence": False,
                "generation_status": llm_status(),
            },
            ttl=60 * 60 * 24,
        )
        logger.info(
            "rag_stream latency_ms=%s cache_hit=%s retrieved_docs_count=%s reranked_docs_count=%s final_token_estimate=%s retrieval_latency_ms=%s llm_latency_ms=%s confidence=%s query_type=%s generation_status=%s",
            int((time.time() - start) * 1000),
            False,
            prepared["retrieved_docs_count"],
            prepared["reranked_docs_count"],
            prepared["final_token_estimate"],
            prepared["retrieval_latency_ms"],
            0,
            prepared["confidence"],
            prepared["query_type"],
            llm_status(),
        )
        yield answer, prepared["sources"]
        return

    chunks = []
    for token in stream_qwen(messages):
        chunks.append(token)
        yield token, prepared["results"]

    answer = "".join(chunks)
    generation_status = "llm"
    if not answer or answer.strip().lower() == LOW_CONFIDENCE_ANSWER:
        answer = build_grounded_fallback_answer(prepared)
        generation_status = "grounded_fallback"
        _safe_set_cache(
            cache_key,
            {
            "answer": answer,
            "sources": prepared["sources"],
            "rewritten_query": prepared["rewritten_query"],
            "query_type": prepared["query_type"],
            "confidence": prepared["confidence"],
            "retrieval_count": prepared["retrieval_count"],
            "retrieved_docs_count": prepared["retrieved_docs_count"],
            "reranked_docs_count": prepared["reranked_docs_count"],
            "final_token_estimate": prepared["final_token_estimate"],
            "retrieval_latency_ms": prepared["retrieval_latency_ms"],
            "llm_latency_ms": 0,
            "cache_hit": False,
            "low_confidence": False,
            "generation_status": generation_status,
        },
        ttl=60 * 60 * 24,
    )
    logger.info(
        "rag_stream latency_ms=%s cache_hit=%s retrieved_docs_count=%s reranked_docs_count=%s final_token_estimate=%s retrieval_latency_ms=%s llm_latency_ms=%s confidence=%s query_type=%s generation_status=%s",
        int((time.time() - start) * 1000),
        False,
        prepared["retrieved_docs_count"],
        prepared["reranked_docs_count"],
        prepared["final_token_estimate"],
        prepared["retrieval_latency_ms"],
        0,
        prepared["confidence"],
        prepared["query_type"],
        generation_status,
    )
