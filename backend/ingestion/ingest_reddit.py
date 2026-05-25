import requests
import json
from pathlib import Path
from datetime import datetime, timezone

from backend.ingestion.filters import reddit_severity_score, reddit_should_keep, reddit_tags
from backend.ingestion.qdrant_index import upsert_documents
from backend.ingestion.schema import build_document, normalize_document

URL = "https://www.reddit.com/search.json"

HEADERS = {
    "User-Agent": "OpenClaw-RAG-Bot/1.0"
}


def _created_at(created_utc):
    if created_utc in (None, ""):
        return None
    try:
        return datetime.fromtimestamp(float(created_utc), tz=timezone.utc).isoformat()
    except Exception:
        return None


def fetch_reddit():
    docs = []
    seen_ids = set()
    queries = [
        "openclaw",
        "error",
        "not working",
        "how to fix",
        "issue",
        "performance",
        "latency",
        "timeout",
    ]

    for query in queries:
        params = {
            "q": query,
            "limit": 50,
            "sort": "new",
            "t": "all",
        }

        try:
            res = requests.get(URL, headers=HEADERS, params=params, timeout=20)
            data = res.json()
        except Exception:
            continue

        for post in data.get("data", {}).get("children", []):
            p = post["data"]
            pid = p.get("id")
            if not pid or pid in seen_ids:
                continue
            seen_ids.add(pid)

            if not reddit_should_keep(p):
                continue

            title = p.get("title", "") or ""
            body = p.get("selftext", "") or ""
            created_utc = p.get("created_utc")
            if not title.strip() or len((title + " " + body).strip()) < 60:
                continue
            text = "\n\n".join(part for part in [title.strip(), body.strip()] if part)
            severity = reddit_severity_score(p)

            if severity <= 0.3:
                continue

            doc = build_document(
                doc_id=f"reddit_{pid}",
                source="reddit",
                doc_type="discussion",
                title=title,
                body=body,
                text=text,
                labels=[],
                state="published",
                tags=reddit_tags(p),
                repo="OpenClaw/OpenClaw",
                url="https://reddit.com" + p.get("permalink", ""),
                severity_score=severity,
                created_utc=int(created_utc) if created_utc is not None else None,
                created_at=_created_at(created_utc),
            )

            docs.append(normalize_document(doc))

    return docs


def save_docs(docs):
    Path("data/reddit").mkdir(parents=True, exist_ok=True)

    upserted = upsert_documents(docs)

    with open("data/reddit/openclaw_reddit.jsonl", "w") as f:
        for d in docs:
            f.write(json.dumps(d) + "\n")

    print(f"Saved {len(docs)} Reddit docs, upserted {upserted} to Qdrant")


if __name__ == "__main__":
    docs = fetch_reddit()
    save_docs(docs)
