import hashlib
import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

MAX_CONTEXT_DOCS = 5
MAX_CONTEXT_TOKENS = 1200
TOP_K = 5
RERANK_K = 10
FINAL_CACHE_VERSION = "v2"
REWRITE_MAP = {
    "oauth": "authentication",
    "latency": "performance",
    "token": "context length",
}
QUERY_TYPES = {
    "debugging": [
        "error",
        "crash",
        "exception",
        "traceback",
        "failed",
        "failing",
        "failure",
        "not working",
        "bug",
        "timeout",
        "leak",
    ],
    "optimization": [
        "optimize",
        "optimization",
        "latency",
        "performance",
        "faster",
        "reduce tokens",
        "memory",
        "cost",
    ],
    "how-to": [
        "how to",
        "how do i",
        "setup",
        "configure",
        "install",
        "run",
    ],
    "architecture": [
        "architecture",
        "design",
        "workflow",
        "system",
        "how does",
    ],
}


def classify_query(query: str) -> str:
    text = query.lower()
    for query_type, keywords in QUERY_TYPES.items():
        if any(keyword in text for keyword in keywords):
            return query_type
    return "unknown"


def rewrite_query(query: str) -> str:
    text = query
    lower = query.lower()
    for needle, replacement in REWRITE_MAP.items():
        if needle in lower:
            text = re.sub(rf"\b{re.escape(needle)}\b", replacement, text, flags=re.IGNORECASE)
    return " ".join(text.split())


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def keyword_overlap(query: str, text: str) -> float:
    query_tokens = set(_tokenize(query))
    if not query_tokens:
        return 0.0
    text_tokens = set(_tokenize(text))
    return len(query_tokens & text_tokens) / len(query_tokens)


def _strip_log_noise(text: str) -> str:
    lines = []
    seen = set()

    for line in text.splitlines():
        clean = line.strip()
        if not clean:
            continue
        if re.match(r"^(INFO|DEBUG|WARN|ERROR)\b", clean):
            continue
        if re.match(r"^\d{4}-\d{2}-\d{2}[T\s]", clean):
            continue
        if clean in seen:
            continue
        seen.add(clean)
        lines.append(clean)

    return "\n".join(lines)


def normalize_source_label(result: dict[str, Any]) -> str:
    payload = result.get("payload") or {}
    source = payload.get("source") or result.get("source") or "unknown"
    if isinstance(source, str) and source.startswith("github"):
        return source
    if isinstance(source, str) and source.startswith("reddit"):
        return source
    if isinstance(source, str) and ("github" in source.lower() or "issue" in source.lower() or "pr" in source.lower()):
        return "github"
    if isinstance(source, str) and "reddit" in source.lower():
        return "reddit"
    return str(source)


def _word_count(text: str) -> int:
    return len(_tokenize(text))


def build_context(results: list[dict[str, Any]], max_docs: int = MAX_CONTEXT_DOCS, max_tokens: int = MAX_CONTEXT_TOKENS) -> str:
    seen_hashes: set[str] = set()
    chunks: list[str] = []
    used_tokens = 0

    for result in results[:max_docs]:
        payload = result.get("payload") or {}
        text = (payload.get("text") or result.get("text") or "").strip()
        title = (payload.get("title") or result.get("title") or "").strip()
        source = normalize_source_label(result)

        if not text:
            continue

        cleaned = _strip_log_noise(text)
        digest = hashlib.md5(cleaned.encode("utf-8")).hexdigest()
        if digest in seen_hashes:
            continue
        seen_hashes.add(digest)

        body = cleaned
        if title and not body.lower().startswith(title.lower()):
            body = f"{title}\n{body}"

        body_tokens = _word_count(body)
        if used_tokens + body_tokens > max_tokens:
            remaining = max_tokens - used_tokens
            if remaining <= 0:
                break
            words = body.split()
            body = " ".join(words[:remaining])
            body_tokens = _word_count(body)

        source_id = payload.get("id") or result.get("id") or source
        doc_title = title or payload.get("type") or source_id

        chunks.append(
            "[DOC]\n"
            f"SOURCE: {source_id}\n"
            f"TITLE: {doc_title}\n"
            f"CONTENT: {body}"
        )
        used_tokens += body_tokens

    return "\n\n".join(chunks)


def build_prompt(context: str, query: str, query_type: str) -> list[dict[str, str]]:
    system = (
        "You are OpenClaw production assistant.\n"
        "Use ONLY provided context.\n"
        'If not found, say: "Not available in indexed sources."\n'
        "Do not hallucinate."
    )
    user = (
        f"Context:\n{context}\n\n"
        f"Question:\n{query}\n\n"
        "Rules:\n"
        "- Prefer GitHub for bugs\n"
        "- Prefer Reddit for real-world fixes\n"
        "- Be concise\n"
        "- No assumptions\n"
        f"- Query type: {query_type}"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _rerank_boost(query: str, text: str) -> float:
    boost = 0.0
    lower = text.lower()
    if any(token in lower for token in _tokenize(query)):
        boost += 0.05
    if re.search(r"traceback|stack trace|exception|error", lower):
        boost += 0.15
    if re.search(r"\b[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+\b", text):
        boost += 0.1
    if re.search(r"\b[a-zA-Z_][a-zA-Z0-9_]*\(", text):
        boost += 0.1
    return boost


def rerank_results(query: str, results: list[dict[str, Any]], rerank_k: int = RERANK_K) -> list[dict[str, Any]]:
    ranked: list[dict[str, Any]] = []

    for result in results:
        payload = result.get("payload") or {}
        text = payload.get("text") or result.get("text") or ""
        score = float(result.get("score", 0.0))
        boosted = score + _rerank_boost(query, text)
        copied = dict(result)
        copied["rerank_score"] = round(boosted, 6)
        ranked.append(copied)

    ranked.sort(key=lambda item: item.get("rerank_score", 0.0), reverse=True)
    return ranked[:rerank_k]


def compute_confidence(query: str, results: list[dict[str, Any]]) -> float:
    if not results:
        return 0.0

    has_github = any("github" in normalize_source_label(result).lower() for result in results)
    has_reddit = any("reddit" in normalize_source_label(result).lower() for result in results)

    top_rerank = max(float(result.get("rerank_score", result.get("score", 0.0))) for result in results)
    rerank_score = min(max(top_rerank, 0.0), 1.0)

    overlap = max(
        keyword_overlap(query, (result.get("payload") or {}).get("text") or result.get("text") or "")
        for result in results
    )

    confidence = 0.0
    confidence += 0.4 if has_github else 0.0
    confidence += 0.3 if has_reddit else 0.0
    confidence += 0.2 * rerank_score
    confidence += 0.1 * overlap
    return round(min(confidence, 1.0), 4)


def final_cache_key(query: str) -> str:
    return f"final:{FINAL_CACHE_VERSION}:{query.strip().lower()}"


def rewrite_cache_key(query: str) -> str:
    return f"rewrite:{query}"


def retrieval_cache_key(query: str, sources: list[str] | None = None) -> str:
    basis = {"query": query, "sources": sources or []}
    digest = hashlib.md5(repr(basis).encode("utf-8")).hexdigest()
    return f"retrieval:{digest}"
