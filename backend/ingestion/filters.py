from __future__ import annotations

import re
from typing import Any

GITHUB_TITLE_KEEP = (
    "bug",
    "fix",
    "error",
    "crash",
    "exception",
    "failure",
    "leak",
    "timeout",
)
GITHUB_LABEL_KEEP = {"bug", "regression", "issue"}
GITHUB_PR_KEEP = ("fix", "error", "patch", "hotfix")
DROP_ONLY_TERMS = ("feature", "refactor", "polish", "docs", "documentation", "typo")
REDDIT_KEEP_TERMS = ("error", "not working", "how to fix", "issue", "performance", "optimization")


def _joined_text(item: dict[str, Any]) -> str:
    title = item.get("title", "") or ""
    body = item.get("body", "") or item.get("selftext", "") or ""
    return f"{title}\n{body}".lower()


def _labels(item: dict[str, Any]) -> set[str]:
    labels = item.get("labels") or []
    out = set()
    for label in labels:
        if isinstance(label, dict):
            out.add(str(label.get("name", "")).lower())
        else:
            out.add(str(label).lower())
    return out


def _stacktrace_detected(text: str) -> bool:
    return bool(
        re.search(r"Traceback \(most recent call last\)", text, re.IGNORECASE)
        or re.search(r"\bException\b", text)
        or re.search(r"\bStack trace\b", text, re.IGNORECASE)
        or re.search(r"\n\s+at\s+", text)
    )


def github_should_keep(item: dict[str, Any]) -> bool:
    text = _joined_text(item)
    labels = _labels(item)
    is_pr = "pull_request" in item

    positive = any(term in text for term in GITHUB_TITLE_KEEP)
    positive = positive or _stacktrace_detected(text)
    positive = positive or bool(labels & GITHUB_LABEL_KEEP)
    positive = positive or (is_pr and any(term in text for term in GITHUB_PR_KEEP))

    if not positive:
        return False

    if is_pr and any(term in text for term in DROP_ONLY_TERMS) and not any(term in text for term in GITHUB_PR_KEEP):
        return False

    if not is_pr and any(term in text for term in DROP_ONLY_TERMS) and not positive:
        return False

    return True


def github_severity_score(item: dict[str, Any]) -> float:
    score = 0.0
    labels = _labels(item)
    text = _joined_text(item)
    is_pr = "pull_request" in item

    if labels & {"bug"}:
        score += 0.4
    if _stacktrace_detected(text):
        score += 0.3
    if any(term in text for term in ("crash", "exception")):
        score += 0.2
    if is_pr and any(term in text for term in GITHUB_PR_KEEP):
        score += 0.4
    comments = item.get("comments") or 0
    try:
        if int(comments) > 5:
            score += 0.1
    except Exception:
        pass
    return round(score, 4)


def github_doc_type(item: dict[str, Any]) -> str:
    text = _joined_text(item)
    if "pull_request" in item:
        return "fix"
    if any(term in text for term in ("bug", "error", "crash", "exception", "failure", "timeout", "leak")):
        return "bug"
    return "discussion"


def github_tags(item: dict[str, Any]) -> list[str]:
    text = _joined_text(item)
    labels = sorted(_labels(item))
    tags = set(labels)
    for term in ("error", "oauth", "latency", "performance", "timeout", "crash", "exception", "fix", "bug", "regression"):
        if term in text:
            tags.add(term)
    return sorted(tags)


def reddit_should_keep(post: dict[str, Any]) -> bool:
    text = _joined_text(post)
    positive = any(term in text for term in REDDIT_KEEP_TERMS)
    technical = any(term in text for term in ("debug", "error", "issue", "performance", "optimization", "how to fix", "not working"))
    if not positive or not technical:
        return False
    if any(term in text for term in ("announcement", "opinion", "general discussion")):
        return False
    return True


def reddit_severity_score(post: dict[str, Any]) -> float:
    text = _joined_text(post)
    score = 0.0
    if "not working" in text:
        score += 0.4
    if "error" in text:
        score += 0.3
    if "fix" in text:
        score += 0.3
    return round(score, 4)


def reddit_tags(post: dict[str, Any]) -> list[str]:
    text = _joined_text(post)
    tags = set()
    for term in ("error", "fix", "performance", "optimization", "latency", "oauth", "authentication", "issue"):
        if term in text:
            tags.add(term)
    return sorted(tags)
