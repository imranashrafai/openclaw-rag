from __future__ import annotations

from typing import Any


def _extract_doc_summary(context_block: str) -> tuple[str, list[str]]:
    title = ""
    bullets: list[str] = []

    for raw_line in context_block.splitlines():
        line = raw_line.strip()
        if line.startswith("TITLE: "):
            title = line[len("TITLE: "):].strip()
        elif line.startswith("- "):
            bullet = line[2:].strip()
            if bullet:
                bullets.append(bullet)

    return title, bullets


def build_grounded_fallback_answer(prepared: dict[str, Any]) -> str:
    context = str(prepared.get("context") or "").strip()
    if not context:
        return "Not available in indexed sources."

    for block in context.split("\n\n"):
        block = block.strip()
        if not block.startswith("[DOC]"):
            continue

        title, bullets = _extract_doc_summary(block)
        if not title and not bullets:
            continue

        lead = f"Based on indexed sources, the most relevant item is {title}." if title else "Based on indexed sources, the most relevant item is:"
        if bullets:
            bullet_text = " ".join(f"{bullet}" for bullet in bullets[:3])
            return f"{lead} {bullet_text}".strip()
        return lead

    return "Not available in indexed sources."
