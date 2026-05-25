def compress(results):
    compressed = []

    for r in results:
        p = r.get("payload", {})
        text = p.get("text", "")

        compressed.append({
            "source": p.get("source"),
            "title": p.get("title", ""),
            "text": text[:500]   # HARD TOKEN LIMIT
        })

    return compressed


def build_context(compressed):
    context = ""

    for c in compressed:
        context += f"\nSOURCE: {c['source']}\n"
        context += f"{c['text']}\n"

    return context