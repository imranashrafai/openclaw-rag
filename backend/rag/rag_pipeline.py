import logging
import time

from backend.core.redis_client import get_cache, set_cache
from backend.llm.qwen_client import ask_qwen, llm_available, llm_status
from backend.rag.fallback_answer import build_grounded_fallback_answer
from backend.rag.rag_core import prepare_rag
from backend.rag.spec import final_cache_key

logger = logging.getLogger(__name__)

FINAL_TTL = 60 * 60 * 24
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


def ask(question: str, search_fn=None):
    start = time.time()
    cache_key = final_cache_key(question)
    cached = _safe_get_cache(cache_key)

    if cached:
        cached["latency_ms"] = int((time.time() - start) * 1000)
        cached["cache_hit"] = True
        logger.info(
            "rag_request latency_ms=%s cache_hit=%s retrieved_docs_count=%s reranked_docs_count=%s final_token_estimate=%s retrieval_latency_ms=%s llm_latency_ms=%s confidence=%s query_type=%s",
            cached["latency_ms"],
            True,
            cached.get("retrieved_docs_count"),
            cached.get("reranked_docs_count"),
            cached.get("final_token_estimate"),
            cached.get("retrieval_latency_ms"),
            cached.get("llm_latency_ms"),
            cached.get("confidence"),
            cached.get("query_type"),
        )
        return cached

    prepared = prepare_rag(question, search_fn=search_fn)
    messages = prepared["messages"]

    llm_start = time.time()
    if prepared["low_confidence"]:
        answer = LOW_CONFIDENCE_ANSWER
        generation_status = "low_confidence_retrieval"
    elif not llm_available():
        answer = build_grounded_fallback_answer(prepared)
        generation_status = llm_status()
    else:
        answer = ask_qwen(messages)
        generation_status = "llm"
        if not answer or answer.strip().lower() == LOW_CONFIDENCE_ANSWER:
            answer = build_grounded_fallback_answer(prepared)
            generation_status = "grounded_fallback"
    llm_latency_ms = int((time.time() - llm_start) * 1000)

    response = {
        "answer": answer,
        "sources": prepared["sources"],
        "rewritten_query": prepared["rewritten_query"],
        "query_type": prepared["query_type"],
        "confidence": prepared["confidence"],
        "latency_ms": int((time.time() - start) * 1000),
        "retrieval_count": prepared["retrieval_count"],
        "retrieved_docs_count": prepared["retrieved_docs_count"],
        "reranked_docs_count": prepared["reranked_docs_count"],
        "final_token_estimate": prepared["final_token_estimate"],
        "retrieval_latency_ms": prepared["retrieval_latency_ms"],
        "llm_latency_ms": llm_latency_ms,
        "cache_hit": False,
        "low_confidence": prepared["low_confidence"],
        "generation_status": generation_status,
        "rewrite_cache_hit": prepared["rewrite_cache_hit"],
        "retrieval_cache_hit": prepared["retrieval_cache_hit"],
    }

    if answer != LOW_CONFIDENCE_ANSWER:
        _safe_set_cache(cache_key, response, ttl=FINAL_TTL)

    logger.info(
        "rag_request latency_ms=%s cache_hit=%s retrieved_docs_count=%s reranked_docs_count=%s final_token_estimate=%s retrieval_latency_ms=%s llm_latency_ms=%s confidence=%s query_type=%s generation_status=%s",
        response["latency_ms"],
        response["cache_hit"],
        prepared["retrieved_docs_count"],
        prepared["reranked_docs_count"],
        prepared["final_token_estimate"],
        prepared["retrieval_latency_ms"],
        llm_latency_ms,
        prepared["confidence"],
        prepared["query_type"],
        generation_status,
    )

    return response
