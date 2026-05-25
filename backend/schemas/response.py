from pydantic import BaseModel
from typing import List, Optional


class ChatResponse(BaseModel):
    answer: str
    sources: List[str]
    rewritten_query: Optional[str] = None
    latency_ms: Optional[int] = None
    retrieval_latency_ms: Optional[int] = None
    llm_latency_ms: Optional[int] = None
    retrieved_docs_count: Optional[int] = None
    reranked_docs_count: Optional[int] = None
    final_token_estimate: Optional[int] = None
    confidence: Optional[float] = None
    query_type: Optional[str] = None
    retrieval_count: Optional[int] = None
    cache_hit: Optional[bool] = None
    low_confidence: Optional[bool] = None
    generation_status: Optional[str] = None
