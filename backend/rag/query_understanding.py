from __future__ import annotations

import difflib
import re

QUERY_TYPES = {
    "debugging_error": (
        "error",
        "crash",
        "exception",
        "traceback",
        "fail",
        "failing",
        "failed",
        "bug",
        "not working",
        "timeout",
    ),
    "feature_explanation": (
        "what is",
        "how does",
        "explain",
        "architecture",
        "design",
        "feature",
        "how to",
    ),
    "performance_optimization": (
        "performance",
        "latency",
        "slow",
        "faster",
        "optimize",
        "optimization",
        "memory",
        "cost",
        "token",
    ),
}

NORMALIZATION_TERMS = (
    "openclaw",
    "github",
    "reddit",
    "oauth",
    "authentication",
    "performance",
    "latency",
    "debugging",
    "error",
    "issue",
    "timeout",
    "context",
    "token",
)

REWRITE_MAP = {
    "oauth": "authentication",
    "latency": "performance",
    "token": "context",
}

GREETING_TERMS = ("hello", "hi", "hey")


def token_count(query: str) -> int:
    return len(_tokenize(query))


def is_greeting(query: str) -> bool:
    text = query.strip().lower()
    return any(term == text or text.startswith(f"{term} ") for term in GREETING_TERMS)


def is_trivial_query(query: str) -> bool:
    tokens = _tokenize(query)
    if not tokens:
        return True
    if is_greeting(query):
        return True
    if len(tokens) < 4 and not any(token in normalize_query(query).lower() for token in ("error", "bug", "fix", "issue", "performance", "openclaw")):
        return True
    return False


def is_technical_query(query: str) -> bool:
    return not is_trivial_query(query)


def _tokenize(query: str) -> list[str]:
    return re.findall(r"[a-z0-9_./:-]+", query.lower())


def _normalize_token(token: str) -> str:
    if len(token) < 4:
        return token

    matches = difflib.get_close_matches(token, NORMALIZATION_TERMS, n=1, cutoff=0.84)
    return matches[0] if matches else token


def normalize_query(query: str) -> str:
    tokens = _tokenize(query)
    normalized = [_normalize_token(token) for token in tokens]
    text = " ".join(normalized)
    for needle, replacement in REWRITE_MAP.items():
        text = re.sub(rf"\b{re.escape(needle)}\b", replacement, text, flags=re.IGNORECASE)
    return " ".join(text.split())


def classify_query(query: str) -> str:
    text = normalize_query(query).lower()
    for query_type, keywords in QUERY_TYPES.items():
        if any(keyword in text for keyword in keywords):
            return query_type
    return "general_knowledge"


def rewrite_query(query: str) -> str:
    normalized = normalize_query(query)
    return normalized.strip()
