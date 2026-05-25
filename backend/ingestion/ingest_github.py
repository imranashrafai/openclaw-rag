import json
import requests
from pathlib import Path
import os
import time
from datetime import datetime

from backend.ingestion.filters import github_doc_type, github_should_keep, github_severity_score, github_tags
from backend.ingestion.qdrant_index import upsert_documents
from backend.ingestion.schema import build_document, normalize_document

OWNER = "OpenClaw"
REPO = "OpenClaw"

OUTPUT_FILE = "data/github/openclaw_github.jsonl"
URL = f"https://api.github.com/repos/{OWNER}/{REPO}/issues"

HEADERS = {
    "Accept": "application/vnd.github+json",
    "Authorization": f"Bearer {os.getenv('GITHUB_TOKEN', '')}"
}


def safe_request(url):
    """Handles rate limits + transient errors safely"""
    for _ in range(3):  # retry 3 times
        res = requests.get(url, headers=HEADERS)

        # rate limit handling
        if res.status_code == 403 and "rate limit" in res.text.lower():
            print("Rate limit hit. Sleeping 60s...")
            time.sleep(60)
            continue

        if res.status_code != 200:
            print("GitHub error:", res.status_code, res.text)
            time.sleep(5)
            continue

        return res

    return None


def _created_utc(created_at: str | None):
    if not created_at:
        return None
    try:
        return int(datetime.fromisoformat(created_at.replace("Z", "+00:00")).timestamp())
    except Exception:
        return None


def fetch_issues():
    all_docs = []

    page_url = URL + "?state=all&per_page=100"

    while page_url:
        print(f"Fetching: {page_url}")

        res = safe_request(page_url)
        if not res:
            break

        data = res.json()

        if isinstance(data, dict):
            print("GitHub API error:", data)
            break

        for issue in data:
            if not github_should_keep(issue):
                continue

            title = issue.get("title", "") or ""
            body = issue.get("body", "") or ""
            labels = [label.get("name", "") for label in issue.get("labels", []) if isinstance(label, dict)]
            state = issue.get("state", "open") or "open"
            created_at = issue.get("created_at")
            if not title.strip() or len((title + " " + body).strip()) < 80:
                continue

            text = "\n\n".join(part for part in [title.strip(), body.strip()] if part)
            doc_type = github_doc_type(issue)
            severity = github_severity_score(issue)

            if severity <= 0.3:
                continue

            doc = build_document(
                doc_id=f"github_{'pr' if 'pull_request' in issue else 'issue'}_{issue['number']}",
                source="github",
                doc_type=doc_type,
                title=title,
                body=body,
                text=text,
                labels=labels,
                state=state,
                tags=github_tags(issue),
                repo="OpenClaw/OpenClaw",
                url=issue.get("html_url", ""),
                severity_score=severity,
                created_at=created_at,
                created_utc=_created_utc(created_at),
            )

            all_docs.append(normalize_document(doc))

        # pagination
        link = res.headers.get("Link", "")
        next_url = None

        if link and "rel=\"next\"" in link:
            parts = link.split(",")
            for p in parts:
                if "rel=\"next\"" in p:
                    next_url = p[p.find("<")+1:p.find(">")]
                    break

        page_url = next_url

    return all_docs


def save_docs(docs):
    Path("data/github").mkdir(parents=True, exist_ok=True)

    upserted = upsert_documents(docs)

    with open(OUTPUT_FILE, "w") as f:
        for d in docs:
            f.write(json.dumps(d) + "\n")

    print(f"Saved {len(docs)} GitHub docs, upserted {upserted} to Qdrant")


if __name__ == "__main__":
    docs = fetch_issues()
    save_docs(docs)
