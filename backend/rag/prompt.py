from __future__ import annotations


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

