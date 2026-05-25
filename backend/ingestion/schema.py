from __future__ import annotations

from typing import Any

STRICT_FIELDS = (
    "id",
    "source",
    "type",
    "title",
    "body",
    "text",
    "labels",
    "state",
    "tags",
    "repo",
    "url",
    "severity_score",
    "created_at",
    "created_utc",
)


def build_document(
    *,
    doc_id: str,
    source: str,
    doc_type: str,
    title: str,
    body: str,
    text: str,
    labels: list[str] | None,
    state: str,
    tags: list[str],
    repo: str,
    url: str,
    severity_score: float,
    created_at: str | None = None,
    created_utc: int | None = None,
) -> dict[str, Any]:
    return {
        "id": doc_id,
        "source": source,
        "type": doc_type,
        "title": title,
        "body": body,
        "text": text,
        "labels": list(dict.fromkeys(labels or [])),
        "state": state,
        "tags": list(dict.fromkeys(tags)),
        "repo": repo,
        "url": url,
        "severity_score": round(float(severity_score), 4),
        "created_at": created_at,
        "created_utc": created_utc,
    }


def normalize_document(doc: dict[str, Any]) -> dict[str, Any]:
    normalized = {field: doc.get(field) for field in STRICT_FIELDS}
    normalized["tags"] = list(normalized.get("tags") or [])
    normalized["labels"] = list(normalized.get("labels") or [])
    normalized["severity_score"] = round(float(normalized.get("severity_score") or 0.0), 4)
    return normalized
