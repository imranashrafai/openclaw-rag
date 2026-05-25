import os
import re
from uuid import uuid4

from backend.embeddings.embedder import embed
from backend.config.qdrant_client import client, COLLECTION_NAME
from backend.ingestion.qdrant_index import ensure_collection

REPO_PATH = "data/repos/OpenClaw"


# -----------------------------
# CLEAN + SMART CHUNKER
# -----------------------------
def chunk_text(text, max_chars=800, overlap=100):

    text = text.strip()

    # remove empty / noise files
    if len(text) < 20:
        return []

    # split by markdown sections + paragraphs
    sections = re.split(r'\n#{1,6}\s+|\n\n+', text)

    chunks = []

    for sec in sections:
        sec = sec.strip()

        if len(sec) < 30:
            continue

        start = 0

        while start < len(sec):
            end = start + max_chars
            chunk = sec[start:end].strip()

            if len(chunk) > 30:
                chunks.append(chunk)

            start = end - overlap

    return chunks


# -----------------------------
# FILE READER
# -----------------------------
def read_file(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


# -----------------------------
# INGEST SINGLE FILE
# -----------------------------
def ingest_file(file_path):
    text = read_file(file_path)

    chunks = chunk_text(text)

    if not chunks:
        return

    points = []

    for chunk in chunks:
        vector = embed(chunk)
        relative_path = os.path.relpath(file_path, REPO_PATH)
        title = os.path.basename(file_path)

        points.append({
            "id": str(uuid4()),
            "vector": vector,
            "payload": {
                "id": f"docs_{relative_path}",
                "source": "docs",
                "type": "documentation",
                "title": title,
                "text": chunk,
                "tags": [os.path.splitext(title)[1].lstrip(".") or "docs"],
                "repo": "OpenClaw/OpenClaw",
                "url": relative_path,
                "severity_score": 0.0,
            }
        })

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points
    )

    print(f"Ingested: {file_path} ({len(chunks)} chunks)")


# -----------------------------
# WALK REPO
# -----------------------------
def ingest_repo():
    ensure_collection()
    for root, dirs, files in os.walk(REPO_PATH):
        for file in files:
            if file.endswith((".md", ".txt", ".py", ".json")):
                file_path = os.path.join(root, file)
                ingest_file(file_path)


# -----------------------------
# ENTRY POINT
# -----------------------------
if __name__ == "__main__":
    ingest_repo()
