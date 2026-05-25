from __future__ import annotations

import re
from typing import Any

MAX_CONTEXT_DOCS = 5
MAX_CONTEXT_TOKENS = 1500


def _token_count(text: str) -> int:
    return len(re.findall(r"\w+", text))


def _normalize_lines(text: str) -> list[str]:
    lines = []
    seen = set()

    for raw in text.splitlines():
        line = raw.strip(" \t-•")
        if not line:
            continue
        if len(line) < 8:
            continue
        if line.lower() in seen:
            continue
        seen.add(line.lower())
        lines.append(line)
    return lines


def _extract_bullets(text: str, max_bullets: int = 5) -> list[str]:
    lines = _normalize_lines(text)
    bullets = []

    for line in lines:
        if re.match(r"^(title|body|problem|summary|steps|expected|actual|discussion|fix|bug)\b", line.lower()):
            continue
        if len(line) > 180:
            line = line[:177].rstrip() + "..."
        bullets.append(line)
        if len(bullets) >= max_bullets:
            break

    if not bullets:
        fragments = re.split(r"[.;]\s+|\n+", text)
        for fragment in fragments:
            frag = fragment.strip()
            if len(frag) < 10:
                continue
            if len(frag) > 180:
                frag = frag[:177].rstrip() + "..."
            bullets.append(frag)
            if len(bullets) >= max_bullets:
                break

    return bullets[:max_bullets]


def _compressed_doc(doc: dict[str, Any]) -> str:
    payload = doc.get("payload") or {}
    title = (payload.get("title") or doc.get("title") or "Untitled").strip()
    text = (payload.get("body") or payload.get("text") or doc.get("text") or "").strip()

    bullets = _extract_bullets(text, max_bullets=5)
    if not bullets and title:
        bullets = [title]

    compressed = [f"TITLE: {title}"]
    for bullet in bullets[:5]:
        compressed.append(f"- {bullet}")

    return "\n".join(compressed)


def build_context(results: list[dict[str, Any]], query: str = "", confidence: float = 1.0) -> str:
    docs = []
    used_tokens = 0
    seen_hashes = set()
    limit_docs = 3 if (confidence < 0.7 or len(query.split()) <= 5) else MAX_CONTEXT_DOCS

    for result in results[:limit_docs]:
        payload = result.get("payload") or {}
        text = (payload.get("body") or payload.get("text") or result.get("text") or "").strip()
        if float(result.get("score", 0.0)) < 0.25:
            continue
        if not text:
            continue

        fingerprint = text[:1000].lower()
        if fingerprint in seen_hashes:
            continue
        seen_hashes.add(fingerprint)

        compressed = _compressed_doc(result)
        doc_tokens = _token_count(compressed)
        if used_tokens + doc_tokens > MAX_CONTEXT_TOKENS:
            remaining = MAX_CONTEXT_TOKENS - used_tokens
            if remaining <= 0:
                break
            words = compressed.split()
            compressed = " ".join(words[:remaining])
            doc_tokens = _token_count(compressed)

        docs.append(
            "[DOC]\n"
            f"SOURCE: {payload.get('source') or result.get('source') or 'unknown'}\n"
            f"{compressed}"
        )
        used_tokens += doc_tokens

    return "\n\n".join(docs)
