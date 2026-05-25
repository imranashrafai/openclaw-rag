from backend.retrieval.hybrid_search import hybrid_search


def retrieve(query, sources=None, search_fn=None, top_k: int = 5, rerank_k: int = 20):
    search = search_fn or hybrid_search
    top_k = max(1, int(top_k))
    rerank_k = max(1, int(rerank_k))

    return search(query=query, sources=sources, top_k=top_k, rerank_k=rerank_k)
